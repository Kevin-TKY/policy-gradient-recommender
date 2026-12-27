# Policy Gradient Recommender

**Implementing single-item recommendation and ranking without replacement in PyTorch to explore the difference between predicting rewards and directly optimizing recommendation policies.**

A compact recommendation-policy research project built with PyTorch. In a synthetic recommendation environment, it uses two-tower embeddings to model user–item preference scores and implements REINFORCE, Plackett–Luce (PL) ranking, Gumbel sampling, and a Sampling-with-Replacement (SwR) gradient approximation.

The project focuses on three questions: **How does the learning rate affect policy learning? How does recommendation list length change the learning objective? What are the trade-offs between exact gradients and efficient approximations?**

> **Status:** Core policies implemented; 27 sanity checks pass under Python 3.12.14. The complete seed-0 matrix (15 runs, 2,000 updates each) is recorded below, with raw metrics and figures. Cross-seed validation is still pending.

## Measured Results

**15 configurations × 2,000 updates, seed 0.** These are preliminary, single-seed synthetic-rating results, not production metrics or evidence of cross-seed superiority. All training losses and evaluation curves were finite; final probability rows sum to one.

**Protocol:** Apple M5 Max CPU; macOS 26.6.2; Python 3.12.14; PyTorch 2.16.0; one intra-op and one inter-op thread. Each run uses 300 users, true/model dimensions 10/14, batch size 128, Adagrad, weight decay `1e-5`, and rating noise standard deviation 1. Catalog size is 800 for single-item/depth experiments and 1,000 for the efficiency comparison. Runs execute sequentially, in the order recorded in the CSV.

The benchmark runner evaluates 1,000 samples after updates `1, 101, …, 1901` and separately evaluates **10,000 samples after update 2,000**, in batches of 500 using evaluation seed 10000. Final evaluation does not change the training RNG state. Timing includes training-loop evaluation and the existing backward anomaly checks, but excludes initialization, initial/final evaluation, export, and plotting. This deliberately differs from the original PL CLI default of evaluating 10,000 samples every step. Evaluation frequency also affects random-number consumption; do not expect the CLI defaults to reproduce these exact numbers.

`± MC SE` is the Monte Carlo standard error of final evaluation for one trained policy, **not variation across training seeds**. Within a catalog size, configurations share the same seed, environment, and initial embeddings; their sampled trajectories differ.

### Single-item recommendation

| Method | lr | k | Final reward ± MC SE | Reward / item | Training seconds |
| --- | --- | --- | --- | --- | --- |
| pg | 0.01 | 1 | 2.335 ± 0.029 | 2.335 | 9.61 |
| pg | 0.1 | 1 | 4.041 ± 0.022 | 4.041 | 9.54 |
| pg | 1.0 | 1 | 2.935 ± 0.026 | 2.935 | 9.65 |
| regression | 0.01 | 1 | 0.174 ± 0.032 | 0.174 | 3.60 |

![Single-item learning curves](./docs/experiments/seed0/single_reward.png)

PG at `lr=0.1` achieves the highest measured final reward, **4.041**. `lr=0.01` improves more slowly; `lr=1.0` concentrates strongly but finishes lower, at **2.935**. The mean maximum selection probability over all 300 users is 0.641 / 0.989 / 1.000 for the three PG rates, consistent with increasingly concentrated policies. This supports a learning-rate/exploration trade-off in this run, not a universal optimal rate. Regression at `lr=0.01` reaches **0.174** and remains more diffuse (mean maximum probability 0.099); it is an untuned, on-policy, softmax regression baseline, not the best possible supervised recommender.

![Final selection probabilities for users 0–7](./docs/experiments/seed0/single_probabilities.png)

### Ranking depth

| Method | lr | k | Final reward ± MC SE | Reward / item | Training seconds |
| --- | --- | --- | --- | --- | --- |
| swr | 0.01 | 2 | 2.873 ± 0.045 | 1.436 | 9.71 |
| swr | 0.01 | 4 | 3.387 ± 0.065 | 0.847 | 9.79 |
| swr | 0.01 | 8 | 3.271 ± 0.091 | 0.409 | 9.95 |

![Ranking-depth learning curves](./docs/experiments/seed0/depth_reward.png)

A longer list does not produce a monotonic gain: total reward is 2.873 / 3.387 / 3.271 for `k=2/4/8`, while reward per item falls from **1.436 to 0.409**. The mean maximum top-1 probability is 0.407 / 0.351 / 0.382, so concentration is not monotonic either. A larger `k` changes the sum-reward objective and the effect of the SwR approximation; these runs do not isolate the contribution of either factor. In exact PL, each later softmax is renormalized over fewer remaining items; at `k=n`, all items are included and expected total reward is policy-independent in this position-unbiased environment.

![Final marginal top-1 probabilities for users 0–7](./docs/experiments/seed0/depth_probabilities.png)

Heatmaps show probabilities, not logits, using the full catalog and a shared 0–1 color scale. Complete 300-user probability matrices are saved as compressed NumPy arrays alongside the raw metrics.

### Exact PL vs. SwR: compute and reward

| Method | lr | k | Final reward ± MC SE | Reward / item | Training seconds |
| --- | --- | --- | --- | --- | --- |
| exact | 0.01 | 2 | 3.610 ± 0.045 | 1.805 | 23.96 |
| exact | 0.01 | 5 | 5.146 ± 0.071 | 1.029 | 59.58 |
| exact | 0.01 | 10 | 6.101 ± 0.102 | 0.610 | 120.29 |
| exact | 0.01 | 20 | 7.211 ± 0.143 | 0.361 | 240.78 |
| swr | 0.01 | 2 | 3.088 ± 0.046 | 1.544 | 12.38 |
| swr | 0.01 | 5 | 4.000 ± 0.073 | 0.800 | 12.48 |
| swr | 0.01 | 10 | 4.330 ± 0.103 | 0.433 | 12.66 |
| swr | 0.01 | 20 | 4.398 ± 0.145 | 0.220 | 13.91 |

![Training time, final reward, and per-item reward versus ranking depth](./docs/experiments/seed0/efficiency.png)

The exact/SwR training-time ratio grows from **1.94× at k=2** to **17.31× at k=20** in this run. These are end-to-end training-loop ratios, **not sampler-only speedups**: the methods change both sampling and the gradient estimator, and exact PL repeatedly scores and differentiates across positions. Both samplers target the same PL list distribution; Gumbel-top-k changes the sampling procedure, while SwR introduces the gradient approximation. A dedicated fixed-logit microbenchmark is still needed to quantify sampling alone. The table and curves should be read as a measured computation/reward trade-off, not a claim that either method dominates generally.

Exact PL has higher measured reward at all four depths in this seed. At `k=20`, it reaches **7.211** versus SwR's **4.398**, while taking **240.78 s** versus **13.91 s**. SwR is substantially cheaper here, but its approximation does not preserve the exact method's final policy value. This comparison holds the update budget fixed, not the wall-clock budget.

### Reproduce and inspect

```bash
# Run from the project root after installation; use a fresh output directory.
python experiments.py --steps 2000 --seeds 0 --threads 1 \
  --eval-every 100 --eval-samples 1000 --final-samples 10000 \
  --output results/reproduce_seed0

# Follow-up: repeat training across seeds (not included in the results above).
python experiments.py --seeds 0 1 2 3 4 --output results/multiseed
```

The runner refuses nonempty output directories to preserve existing evidence. Multi-seed runs export every run to CSV/JSON; plots show the first requested seed, not an aggregate confidence band. `recommender-experiments` is the installed entry point.

- [Raw comparison table](./docs/experiments/seed0/summary.csv)
- [Hardware, configuration, and source SHA-256 fingerprints](./docs/experiments/seed0/metadata.json)
- [Recorded environment](./docs/experiments/seed0/requirements-freeze.txt)
- [All curves, losses, probability arrays, and figures](./docs/experiments/seed0/)

Only this curated experiment snapshot is intended for version control; exploratory outputs under `results/` remain ignored. The recorded environment predates the package rename (legacy distribution `rl_pa1`); modules were imported from this checkout. Cross-seed means, standard deviations, repeated timings, and a tuned regression comparison remain future work.

## 1. Installation and Quick Start

### Environment Setup

**Python 3.12** is recommended; the assignment requires Python 3.10+. The package metadata in [setup.py](./setup.py) still declares `>=3.9`, which does not mean that all those versions have been validated. The current experiment workflow primarily uses the CPU and requires neither a GPU nor an external dataset download.

The following commands work in Bash or Zsh on macOS/Linux. This repository is currently private, so cloning requires access permission.

```bash
git clone https://github.com/Kevin-TKY/policy-gradient-recommender.git
cd policy-gradient-recommender
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip check
python test.py
python -m unittest test_experiments
```

The main dependencies are PyTorch, NumPy, Matplotlib, and Seaborn. A successful test run ends with `ALL SUITES PASSED`: 18 tests in the PL suite and 9 in the PG suite.

### Run Small Smoke Experiments First

```bash
python visualize.py --alg PG --steps 10 --n-users 20 --n-items 30 \
  --batch-size 8 --lr 0.01 --seed 0 --no-show \
  --save-dir figures/smoke_pg

python visualize.py --alg PL --sampler gumbel --k 4 --steps 10 \
  --n-users 20 --n-items 30 --batch-size 8 --lr 0.01 --seed 0 \
  --no-show --save-dir figures/smoke_pl
```

`--no-show` saves figures without opening a window; in a headless environment, you can also set `export MPLBACKEND=Agg`. Run `python visualize.py --help` for all options. After installation, `recommender-visualize` can replace `python visualize.py`.

### Interpreting the Outputs

Each CLI run prints the training time and generates three PNG files in the specified directory. The `pg_` and `pl_` prefixes identify the two algorithms.

| Filename suffix | Actual content | Interpretation notes |
| --- | --- | --- |
| `reward_curve.png` | Evaluation reward curve and training loss | PG records evaluations every 100 iterations; PL records them every iteration |
| `learned_policy.png` | User–item **logits** heatmap for up to the first 20 users | These are not normalized selection probabilities |
| `item_distribution.png` | The 30 most frequently sampled items across random users | PL pools all ranking positions; this is **not the top-1 marginal** |

Use a different `--save-dir` for each experiment to avoid overwriting figures with the same names. Output directories are excluded by [.gitignore](./.gitignore) by default. The CLI does not currently export model checkpoints, CSV files, or cross-experiment comparison tables automatically.

## 2. Reproducing the Three Core Experiments

The experiments below use **2,000 updates, seed 0, and rating rewards** as the baseline configuration. Unspecified CLI parameters default to 300 users, 800 items, ground-truth embedding dimension 10, model dimension 14, and batch size 128. The optimizer is Adagrad, with default weight decay `1e-5`.

### A. Single-Item Recommendation: Policy Gradient vs. Regression

Compare three PG learning rates and add an MSE regression baseline:

```bash
for lr in 0.01 0.1 1.0; do
  python visualize.py --alg PG --loss-type PolicyGradient \
    --steps 2000 --lr "$lr" --seed 0 --no-show \
    --save-dir "figures/pg_lr_${lr}"
done

python visualize.py --alg PG --loss-type Regression \
  --steps 2000 --lr 0.01 --seed 0 --no-show \
  --save-dir figures/pg_regression
```

The regression learning rate of `0.01` is a baseline setting chosen for this reproduction workflow, not an assignment-specified optimum. Comparisons of best tuned performance should give regression the same tuning budget.

**Results to compile:** A comparison plot of the three PG reward curves, user-conditional selection probabilities for each configuration, and a final policy value table for all four configurations. Examine convergence speed, variability, and final reward; do not directly compare the numerical magnitudes of MSE and REINFORCE losses.

### B. PL Ranking: The Effect of Recommendation Depth

```bash
for k in 2 4 8; do
  python visualize.py --alg PL --sampler gumbel --k "$k" \
    --steps 2000 --lr 0.01 --seed 0 --no-show \
    --save-dir "figures/pl_k_${k}"
done
```

**Results to compile:** Reward curves for different values of `k` and final top-1 probabilities for each user. Total ranking reward is the sum of individual item rewards. When comparing different values of `k`, also report `policy value / k` to avoid mistaking the scale increase from a longer list for improved policy quality.

### C. Computational Efficiency vs. Policy Value

Fix the catalog size at **1,000** and compare `k ∈ {2, 5, 10, 20}`:

```bash
for sampler in naive gumbel; do
  for k in 2 5 10 20; do
    python visualize.py --alg PL --sampler "$sampler" --k "$k" \
      --n-items 1000 --steps 2000 --lr 0.01 --seed 0 --no-show \
      --save-dir "figures/timing_${sampler}_k_${k}"
  done
done
```

| CLI option | Training sampling | Training loss |
| --- | --- | --- |
| `--sampler naive` | Add fresh Gumbel noise at each position and mask previously selected items | Exact autoregressive PL log probability |
| `--sampler gumbel` | One-shot Gumbel-top-k sampling without replacement | SwR approximation using the full-catalog denominator |

**This comparison changes both the sampler and the gradient estimator; it is not a sampler-only microbenchmark.** The `compute_time` returned by the training functions includes rollouts, backpropagation, and evaluations during training, but excludes subsequent plotting. PL evaluates 10,000 samples at every step, so the full experiment set may take substantial time. Both PL training paths use a batched Gumbel-top-k sampler for evaluation.

**Results to compile:** A runtime-versus-`k` line plot and a final-policy-value-versus-`k` line plot. To claim a sampling-only speedup, hold logits fixed and time the two samplers separately; the training times here are not a substitute.

### Obtaining Final Values at the Exact Update Count, Curve Data, and Top-1 Probabilities

The CLI is useful for inspecting individual runs. To compile tables, compare curves across configurations, and plot actual probability heatmaps, run the following example in a Python session from the project root. It retrains the model rather than loading a model from a previous CLI run.

```python
import json
from pathlib import Path

import torch
from env import RecEnv
from pg import SoftmaxPolicy, train_SoftmaxPolicy
from pl import (
    PlackettLucePolicy,
    train_PLPolicy_efficiently,
    train_PLPolicy_autoregressively,
)

# method: pg / regression / pl_gumbel / pl_naive
method, seed, lr, steps = "pl_gumbel", 0, 0.01, 2000
k = 4 if method.startswith("pl_") else 1
torch.manual_seed(seed)
env = RecEnv(n_users=300, n_items=1000, n_dim=10, reward_type="rating")
policy_class = PlackettLucePolicy if method.startswith("pl_") else SoftmaxPolicy
policy = policy_class(n_users=300, n_items=1000, model_dim=14, reward_type="rating")
trainer, loss_type = {
    "pg": (train_SoftmaxPolicy, "PolicyGradient"),
    "regression": (train_SoftmaxPolicy, "Regression"),
    "pl_gumbel": (train_PLPolicy_efficiently, "PolicyGradient"),
    "pl_naive": (train_PLPolicy_autoregressively, "AutoRegressive"),
}[method]
policy, losses, evals, seconds = trainer(
    env, policy, loss_type=loss_type, n_steps=steps,
    batch_size=128, ranking_length=k, learning_rate=lr,
)

# Explicitly evaluate AFTER the final update, using a separate evaluation seed.
torch.manual_seed(10000 + seed)
with torch.no_grad():
    value = env.evaluate(policy, n_samples=10000, ranking_length=k).item()
    users = torch.arange(min(20, policy.n_users))
    logits = policy.base_model(users, requires_grad=False)
    top1_probs = torch.exp(logits - torch.logsumexp(logits, dim=1, keepdim=True))

out = Path(f"results/{method}_k{k}_lr{lr}_seed{seed}")
out.mkdir(parents=True, exist_ok=True)
summary = dict(method=method, seed=seed, lr=lr, steps=steps, k=k,
               n_users=300, n_items=1000, n_dim=10, model_dim=14,
               batch_size=128, reward_type="rating", weight_decay=1e-5,
               final_value=value, value_per_item=value / k, seconds=seconds)
(out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
torch.save({"losses": losses, "eval_values": evals,
            "update_counts": torch.arange(1, steps + 1, 1 if method.startswith("pl_") else 100),
            "user_ids": users, "top1_probs": top1_probs}, out / "metrics.pt")
print(summary)
```

Each row of `top1_probs` sums to 1. For PG, these are single-item selection probabilities; for PL, they are marginal probabilities at the first position. Use a Seaborn heatmap to visualize this matrix instead of treating a logits plot as a probability plot.

PG evaluates after the updates at iteration indices `0, 100, …, 1900`, so `evals[-1]` in a 2,000-step run reflects the policy **after update 1,901** only. The additional evaluation call above measures the final value after update 2,000. PL evaluates after every update.

For formal comparisons, repeat seeds `0–4` and report means and standard deviations. The same seed reproduces the environment and initial weights, but different algorithms consume random numbers in different orders, so it does not ensure identical samples at each step. Also record the CPU, thread count, Python/PyTorch versions, and `python -m pip freeze`; package dependencies are not currently version-pinned.

## 3. Theory Behind the Experiments

### 3.1 Contextual Bandits and the Two-Tower Scorer

Each interaction observes a user context, recommends either one item or a list of length `k`, receives a reward, and then resamples the user. This is **contextual bandit / slate recommendation**, not a full sequential decision-making system modeling long-term user state transitions.

The implementation looks up trainable embeddings by user ID and item ID and scores them with an inner product:

$$
f_\theta(x,a)=\phi_\theta(x)^\top\psi_\theta(a).
$$

This is a minimal implementation of the two-tower concept, not a deep encoder that accepts text or images. The synthetic environment separately holds randomly generated ground-truth embeddings: `rating` uses their inner product plus Gaussian noise, while `click` uses a Bernoulli reward with a sigmoid-transformed mean. The CLI always uses `rating`; the Python API also supports `click`.

Training uses sampled rewards only. During evaluation, the environment can use known conditional expected rewards to reduce noise, but users and actions are still sampled randomly, so policy value remains a Monte Carlo estimate.

### 3.2 Softmax Policies and Numerical Stability

For single-item recommendation, scores for all items are converted into probabilities:

$$
\pi_\theta(a\mid x)=\frac{\exp f_\theta(x,a)}{\sum_{j\in\mathcal A}\exp f_\theta(x,j)}.
$$

Direct exponentiation of large values can overflow, so the implementation uses:

$$
\log\pi_\theta(a\mid x)=f_\theta(x,a)-\operatorname{logsumexp}_{j\in\mathcal A}f_\theta(x,j).
$$

PyTorch's `logsumexp` uses a numerically stable computation. When probabilities are needed, compute `exp(log_prob)`. Sampling does not build a gradient graph; gradients flow back to the embeddings through log probabilities only.

### 3.3 REINFORCE: Directly Optimizing Expected Reward

The objective is $J(\theta)=\mathbb E[r]$. Even though discrete sampling and environment rewards are not differentiable, the score-function estimator can still be used:

$$
\nabla_\theta J(\theta)=\mathbb E[r\nabla_\theta\log\pi_\theta(a\mid x)],\qquad
L_{\mathrm{PG}}=-\frac{1}{B}\sum_{i=1}^{B}r_i\log\pi_\theta(a_i\mid x_i).
$$

The negative sign turns reward maximization into loss minimization. Rewards use `detach()`; backpropagation does not pass through the environment. This estimator can have high variance. Small learning rates typically produce slower updates, while large learning rates may cause fluctuations or premature policy concentration; actual outcomes must be verified from the curves.

The **regression baseline** minimizes reward-prediction MSE:

$$
L_{\mathrm{reg}}=\frac{1}{B}\sum_i\bigl(\widehat r_\theta(x_i,a_i)-r_i\bigr)^2.
$$

For `rating`, predictions are the scorer's raw outputs; for `click`, they are passed through a sigmoid first. The distinction is between fitting rewards and directly improving a policy's expected reward. The current training loop collects data from the current policy at every step, rather than using an offline dataset from a fixed reference policy. After regression training, recommendations are still sampled through softmax, so this is not a purely greedy regression baseline.

### 3.4 Plackett–Luce: Probabilistic Ranking Without Replacement

For an ordered list of distinct items $a_{1:k}$, PL samples sequentially from the remaining items:

$$
\Pi_\theta(a_{1:k}\mid x)=\prod_{t=1}^{k}
\frac{\exp f_\theta(x,a_t)}{\sum_{j\in R_t}\exp f_\theta(x,j)},
\qquad R_t=\mathcal A\setminus\{a_1,\ldots,a_{t-1}\}.
$$

The implementation sets the logits of selected items to negative infinity, giving them zero probability. When `k=1`, this reduces to softmax. When only one item remains, its conditional probability is 1 and its log probability is 0.

The total list reward is $R=\sum_{t=1}^{k}r_t$. The exact autoregressive loss is:

$$
L_{\mathrm{PL}}=-\frac{1}{B}\sum_i R_i
\sum_{t=1}^{k}\log\pi_\theta(a_{i,t}\mid a_{i,<t},x_i).
$$

**Each step's log probability is multiplied by the total reward of the entire list.** Using only that step's reward would omit the effect of earlier selections on the items available later.

### 3.5 Gumbel-Max and Gumbel-Top-k

If each item's $g_j\sim\mathrm{Gumbel}(0,1)$ is independent, then:

$$
a=\arg\max_j\{f_\theta(x,j)+g_j\}
$$

follows the softmax distribution exactly. Taking the top-k perturbed scores in descending order in one pass produces exactly the **PL distribution over lists without replacement**. It requires no sequential resampling and is not an approximate sampler. Intuitively, Gumbel perturbations correspond to independent exponential races with rates $\exp(f_j)$; the first arrival and subsequent arrival order yield PL's sequential selection probabilities.

For `n` precomputed logits, sequential sampling requires approximately `O(nk)` work, while a full one-shot sort costs `O(n log n)`. This implementation uses `torch.topk`, whose actual selection cost depends on the backend. End-to-end runtime also includes embedding-based scoring, gradient computation, and evaluation, so sorting complexity alone cannot predict it.

### 3.6 SwR: Approximating the Gradient, Not the Sampling

Exact PL uses a different remaining-set denominator at each position. SwR instead uses the same full-catalog normalization term throughout:

$$
\widetilde\ell_\theta(a_{1:k}\mid x)=
\sum_{t=1}^{k}f_\theta(x,a_t)
-k\operatorname{logsumexp}_{j\in\mathcal A}f_\theta(x,j).
$$

Efficient training uses $-R\widetilde\ell_\theta$ as the loss. **Lists are still generated without replacement by Gumbel-top-k.** Only the log probability / gradient uses an approximation that treats positions as if they were independent draws with replacement. This surrogate is not a normalized PL log probability over lists of distinct items, and its gradient is generally biased.

The approximation is more reasonable when the total probability mass of removed items is small. A small `k/n` can still yield substantial error when probabilities are highly concentrated. Less computation does not guarantee a higher policy value; the trade-off should be evaluated experimentally.

## 4. Project Structure and Implementation Highlights

| File | Responsibility |
| --- | --- |
| [base.py](./base.py) | Abstract policy and environment interfaces |
| [env.py](./env.py) | Synthetic rewards, batched interactions, sequential rollouts, and evaluation |
| [models.py](./models.py) | Two-tower scorer and Gumbel utility used by PG |
| [pg.py](./pg.py) | Softmax sampling, stable log probabilities, and PG/regression losses |
| [pl.py](./pl.py) | PL sampling, masking, SwR, and exact autoregressive loss; also retains the template's scorer |
| [visualize.py](./visualize.py) | CLI, single-run training plots, and additional seed-sweep helpers |
| [experiments.py](./experiments.py) | Reproducible experiment matrix, JSON/CSV metrics, probability arrays, and comparison figures |
| [test.py](./test.py) | Sanity checks for shapes, uniqueness, gradients, and short training runs |
| [test_experiments.py](./test_experiments.py) | Regression tests for evaluation schedules, preserved defaults, and final-evaluation RNG isolation |
| [setup.py](./setup.py) | Installation dependencies and console entry point |

The environment, model scaffolding, and visualization/testing utilities come from the course-provided code. This project's main contributions are PG/PL sampling, log probabilities, and training losses. Modified sections retain their `TODO` / `END TODO` boundaries. Sampling does not use `torch.distributions.Categorical`.

## 5. Validation, Limitations, and Presentation

### Completed Validation

- All 27 existing sanity checks passed under Python 3.12.14, along with dependency checks.
- Two additional experiment-protocol tests passed, including custom evaluation intervals, legacy defaults, invalid intervals, and repeatable final evaluation that preserves training RNG state.
- Additional one-off numerical checks verified the SwR formula, PL probability normalization on small catalogs, empirical distributions of both samplers, the total-ranking-reward loss, extreme logits, and gradient stability. These additional checks are not yet part of the version-controlled test suite.
- The full seed-0 matrix is recorded above. Cross-seed comparisons remain pending; sanity checks and a single-seed run do not guarantee general convergence or performance.

### Limitations When Interpreting Results

- **No position bias:** Rewards depend only on user–item pairs. Reordering the same items does not change the total list reward. When `k=n`, every item is selected, so expected total reward is independent of the ranking policy. The exact objective has zero gradient, but individual REINFORCE estimates can still have variance, and SwR need not preserve this property.
- **Not an online product experiment:** There is no real-user data, cold-start feature modeling, long-term engagement measurement, or deployment result. Synthetic rewards should not be presented as real CTR improvements.
- **The CLI's `--baseline` is not implemented:** It currently prints a notice and trains with the original REINFORCE formulation. It cannot support a claim of using a variance-reduction baseline.
- **Execution constraints:** The implementation expects `steps > 0` and `1 ≤ k ≤ n_items`. Full GPU device management and checkpoint/resume workflows are not currently available.
- **Check stdout for training errors:** The original trainers catch backward-pass exceptions and print `Gradient over/underflow issues`. Runs displaying this message should not be treated as valid benchmarks.

### Provenance and Next Steps

Built on the environment, scaffolding, and visualization/testing utilities supplied in CS 4/5789 Programming Assignment 1. The implemented contributions are REINFORCE and regression losses, stable log probabilities, PL sampling and exact/SwR losses, plus a reproducible experiment runner with saved metrics and comparison plots. This is a synthetic research prototype, not a deployed recommendation service.

Next: repeat the matrix across seeds 0–4, tune regression with a comparable budget, add a fixed-logit sampler-only benchmark, and evaluate variance-reduction baselines. Report performance with its configuration and hardware, not as a general production speedup.
