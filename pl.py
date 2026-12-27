"""Plackett–Luce ranking, exact list likelihoods and the SwR surrogate."""

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from base import BasePolicy
from env import RecEnv
from models import TwoTowerModel, gumbel_noise_like


@torch.no_grad()
def sample_ranking(logits: torch.Tensor, k: int, sampler: str) -> torch.Tensor:
    """Draw a PL ranking from fixed [batch, catalog] scores without replacement."""
    if not 1 <= k <= logits.size(1):
        raise ValueError("k must be between 1 and the catalog size")
    if sampler == "gumbel":
        return (logits + gumbel_noise_like(logits)).topk(k, dim=1).indices
    if sampler != "sequential":
        raise ValueError(f"Unknown sampler: {sampler}")

    remaining = logits.clone()
    ranking = []
    for _ in range(k):
        choice = (remaining + gumbel_noise_like(remaining)).argmax(dim=1, keepdim=True)
        remaining.scatter_(1, choice, -torch.inf)
        ranking.append(choice)
    return torch.cat(ranking, dim=1)


def exact_log_probs(logits: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
    """Conditional PL log probabilities for valid, distinct items in sampled order."""
    selected = logits.gather(1, items)
    k = items.size(1)
    # At each position, the remaining catalog is the selected suffix plus
    # the unselected items. Combine their mass in log space to avoid cancellation.
    terms = selected
    if k < logits.size(1):
        rest = logits.scatter(1, items, -torch.inf).logsumexp(1, keepdim=True)
        terms = torch.cat((selected, rest), dim=1)
    log_z = torch.logcumsumexp(terms.flip(1), dim=1).flip(1)
    return selected - log_z[:, :k]


def swr_log_probs(logits: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
    """Score each selected item using the full catalog denominator."""
    return logits.gather(1, items) - logits.logsumexp(1, keepdim=True)


@dataclass
class PlackettLucePolicy(BasePolicy):
    n_users: int = 1000
    n_items: int = 1000
    model_dim: int = 5
    reward_type: str = RecEnv.reward_type

    def __post_init__(self):
        self.base_model = TwoTowerModel(
            self.n_users, self.n_items, dim_emb=self.model_dim
        )

    def sample_action(
        self,
        user_ids: torch.Tensor,
        ranking_length: int = 1,
        is_deterministic: bool = False,
    ):
        if not 1 <= ranking_length <= self.n_items:
            raise ValueError("ranking_length must be between 1 and n_items")
        with torch.no_grad():
            logits = self.base_model(user_ids, requires_grad=False)
            if is_deterministic:
                return logits.topk(ranking_length, dim=1).indices
            return sample_ranking(logits, ranking_length, "gumbel")

    def calc_log_prob(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        is_joint_log_prob: bool = False,
    ):

        logits = self.base_model(user_ids)

        per_item_log_prob = swr_log_probs(logits, item_ids)
        return per_item_log_prob.sum(dim=1) if is_joint_log_prob else per_item_log_prob

    def predict_value(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
    ):
        logits = self.base_model(
            user_ids, item_ids
        )  # need to propagate the gradient here
        return (
            logits.sigmoid() if self.reward_type == "click" else logits
        )  # shape (batch_size, ranking_length)

    def sample_action_given_state(
        self,
        state: Tuple[torch.Tensor, Optional[torch.Tensor]],
        is_deterministic: bool = False,
    ):
        user_ids, memory = state

        if memory is None:  # just sample item from softmax without conditioning
            action = self.sample_action(
                user_ids, ranking_length=1, is_deterministic=is_deterministic
            ).squeeze(1)  # shape (batch_size, )

        else:
            with torch.no_grad():
                logits = self.base_model(user_ids, requires_grad=False)
                logits = logits.scatter(1, memory, float("-inf"))
                if not is_deterministic:
                    logits = logits + gumbel_noise_like(logits)
                action = logits.argmax(dim=1)

        return action

    def calc_log_prob_given_state(
        self,
        state: Tuple[torch.Tensor, Optional[torch.Tensor]],
        action: torch.Tensor,
    ):
        user_ids, memory = state

        if memory is None:  # just sample item from softmax without conditioning
            log_prob = self.calc_log_prob(
                user_ids, action.unsqueeze(1), is_joint_log_prob=True
            )  # shape (batch_size, )

        else:
            logits = self.base_model(user_ids, requires_grad=True)
            masked_logits = logits.scatter(1, memory, float("-inf"))
            selected = masked_logits.gather(1, action.unsqueeze(1)).squeeze(1)
            log_prob = selected - torch.logsumexp(masked_logits, dim=1)

        return log_prob


def train_PLPolicy_efficiently(
    env: RecEnv,
    policy: PlackettLucePolicy,
    loss_type: str = "Regression",  # or "PolicyGradient"
    n_steps: int = 10000,
    batch_size: int = 32,
    ranking_length: int = 1,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    eval_every: int = 1,
    eval_samples: int = 10000,
):
    if n_steps < 1 or eval_every < 1 or eval_samples < 1:
        raise ValueError("n_steps, eval_every, and eval_samples must be positive")
    optimizer = torch.optim.Adagrad(
        policy.base_model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    train_losses = torch.zeros((n_steps,))
    eval_values = torch.zeros(((n_steps + eval_every - 1) // eval_every,))

    training_start = time.time()

    for i in range(n_steps):
        user_ids, item_ids, reward = env.sample_batch(
            policy, batch_size=batch_size, ranking_length=ranking_length
        )
        agg_reward = reward.sum(
            dim=1
        )  # shape (batch_size,), ranking-wise reward r(c, σ)

        if loss_type == "Regression":
            prediction = policy.predict_value(user_ids, item_ids)
            loss = ((prediction - reward.detach()) ** 2).mean()

        elif loss_type == "PolicyGradient":
            log_prob = policy.calc_log_prob(user_ids, item_ids, is_joint_log_prob=True)
            loss = -(agg_reward.detach() * log_prob).mean()

        else:
            raise NotImplementedError()

        optimizer.zero_grad()

        with torch.autograd.set_detect_anomaly(True):
            loss.backward()

        optimizer.step()
        train_losses[i] = loss.item()

        if i % eval_every == 0:
            eval_values[i // eval_every] = env.evaluate(
                policy, n_samples=eval_samples, ranking_length=ranking_length
            )

    training_end = time.time()
    compute_time = training_end - training_start
    print(f"Training time: {compute_time} seconds")

    return policy, train_losses, eval_values, compute_time


def train_PLPolicy_autoregressively(
    env: RecEnv,
    policy: PlackettLucePolicy,
    loss_type: str = "AutoRegressive",
    n_steps: int = 10000,
    batch_size: int = 32,
    ranking_length: int = 1,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    eval_every: int = 1,
    eval_samples: int = 10000,
):
    if n_steps < 1 or eval_every < 1 or eval_samples < 1:
        raise ValueError("n_steps, eval_every, and eval_samples must be positive")
    optimizer = torch.optim.Adagrad(
        policy.base_model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    train_losses = torch.zeros((n_steps,))
    eval_values = torch.zeros(((n_steps + eval_every - 1) // eval_every,))

    training_start = time.time()

    for i in range(n_steps):
        state = env.reset(batch_size=batch_size, ranking_length=ranking_length)

        # The reference implementation recomputes scores at each position.
        for k in range(ranking_length):
            action = policy.sample_action_given_state(state)
            next_state, reward = env.step(action)

            if k == 0:
                joint_log_prob = torch.zeros_like(reward.squeeze(1))
                agg_reward = torch.zeros_like(reward.squeeze(1))
            joint_log_prob = joint_log_prob + policy.calc_log_prob_given_state(
                state, action
            )
            agg_reward = agg_reward + reward.squeeze(1).detach()

            # update the state (i.e., memory of previously sampled items)
            state = next_state

        # Every conditional choice contributes to the total list reward.
        loss = -(agg_reward * joint_log_prob).mean()

        optimizer.zero_grad()

        with torch.autograd.set_detect_anomaly(True):
            loss.backward()

        optimizer.step()
        train_losses[i] = loss.item()

        if i % eval_every == 0:
            eval_values[i // eval_every] = env.evaluate(
                policy, n_samples=eval_samples, ranking_length=ranking_length
            )

    training_end = time.time()
    compute_time = training_end - training_start
    print(f"Training time: {compute_time} seconds")

    return policy, train_losses, eval_values, compute_time
