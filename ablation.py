"""Compare samplers and losses independently, with matched user and noise streams."""

import argparse
import csv
import hashlib
import json
import platform
import random
import statistics
import time
from pathlib import Path

import torch

from env import RecEnv
from experiments import evaluate
from pl import PlackettLucePolicy, exact_log_probs, sample_ranking, swr_log_probs

USERS, ITEMS, BATCH = 128, 256, 64
RATES = (0.01, 0.1, 1.0)
RANKING = (("sequential", "exact"), ("gumbel", "exact"), ("gumbel", "swr"))


def configurations():
    return [(s, obj, 10, 0.01) for s, obj in RANKING] + [
        ("gumbel", obj, 1, rate)
        for obj in ("reinforce", "regression")
        for rate in RATES
    ]


def run(seed, steps, samples, sampler, objective, k, lr):
    torch.manual_seed(seed)
    env = RecEnv(n_users=USERS, n_items=ITEMS, n_dim=10, reward_type="rating")
    policy = PlackettLucePolicy(
        n_users=USERS, n_items=ITEMS, model_dim=14, reward_type="rating"
    )
    model = policy.base_model
    optimizer = torch.optim.Adagrad(model.parameters(), lr=lr, weight_decay=1e-5)
    # A different number of sampler draws must not change users or observation noise.
    data_rng = torch.Generator().manual_seed(20000 + seed)
    score = exact_log_probs if objective == "exact" else swr_log_probs
    start = time.perf_counter()
    for _ in range(steps):
        users = torch.randint(USERS, (BATCH,), generator=data_rng)
        logits = model(users)
        items = sample_ranking(logits, k, sampler)
        means = env.sample_reward_given_user_item(users, items, is_expected_reward=True)
        ratings = torch.normal(means, env.reward_noise, generator=data_rng)
        if objective == "regression":
            loss = (logits.gather(1, items) - ratings).square().mean()
        else:
            log_prob = score(logits, items).sum(1)
            loss = -(ratings.sum(1) * log_prob).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    seconds = time.perf_counter() - start
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("Non-finite policy")
    reward, se = evaluate(env, policy, k, seed, samples)
    return dict(
        seed=seed,
        sampler=sampler,
        objective=objective,
        k=k,
        lr=lr,
        updates=steps,
        reward=reward,
        eval_mc_se=se,
        seconds=seconds,
    )


def sampler_timings(seed, repeats):
    """Time only the draws on a common batch of fixed scores."""
    torch.manual_seed(seed)
    logits = torch.randn(BATCH, ITEMS)
    for k in (2, 5, 10, 20):
        for sampler in ("sequential", "gumbel"):
            for _ in range(5):
                sample_ranking(logits, k, sampler)
            times = []
            for _ in range(repeats):
                start = time.perf_counter_ns()
                sample_ranking(logits, k, sampler)
                times.append((time.perf_counter_ns() - start) / 1e6)
            yield dict(
                seed=seed, sampler=sampler, k=k, median_ms=statistics.median(times)
            )


def aggregate(rows):
    for s, obj, k, lr in configurations():
        group = [
            row
            for row in rows
            if (row["sampler"], row["objective"], row["k"], row["lr"])
            == (s, obj, k, lr)
        ]
        rewards = [row["reward"] for row in group]
        yield dict(
            sampler=s,
            objective=obj,
            k=k,
            lr=lr,
            seeds=len(group),
            mean_reward=statistics.mean(rewards),
            sd_reward=statistics.stdev(rewards) if len(group) > 1 else None,
            median_seconds=statistics.median(row["seconds"] for row in group),
        )


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/ablation"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    args = parser.parse_args()
    if args.steps < 1 or args.samples < 2 or args.repeats < 1:
        parser.error("Use positive counts and at least two evaluation samples.")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct nonnegative seeds.")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Choose an empty output directory.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sources = [
        "ablation.py",
        "env.py",
        "base.py",
        "pl.py",
        "models.py",
        "experiments.py",
        "pg.py",
    ]
    meta = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        platform=platform.platform(),
        device="cpu",
        threads=1,
        users=USERS,
        items=ITEMS,
        batch_size=BATCH,
        seeds=args.seeds,
        steps=args.steps,
        evaluation_samples=args.samples,
        timing_repeats=args.repeats,
        source_sha256={
            f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in sources
        },
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    # Warm up the three training paths before measuring. Each run resets all RNGs.
    for config in configurations():
        run(0, 2, 10, *config)
    rows, times = [], []
    for seed in args.seeds:
        configs = configurations()
        random.Random(seed).shuffle(configs)
        for config in configs:
            result = run(seed, args.steps, args.samples, *config)
            rows.append(result)
            print(seed, config, round(result["reward"], 3), flush=True)
            write_table(out / "runs.csv", rows)
        times.extend(sampler_timings(seed, args.repeats))
        write_table(out / "sampling.csv", times)
    write_table(out / "summary.csv", list(aggregate(rows)))


if __name__ == "__main__":
    main()
