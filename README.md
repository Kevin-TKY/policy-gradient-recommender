# Policy Gradient Recommender

**English** · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

Can a recommender learn faster while maintaining the quality of its recommendations? In this PyTorch experiment, each user receives a **ranked list of ten distinct items** from a catalog of 256. We sum the ten ratings for each list, then average those sums across evaluation lists to get the **mean list reward**.

**Changing the sampler saved the most time.** With the exact Plackett–Luce (PL) loss, switching from sequential sampling to Gumbel-top-k cut median training time from **5.08 s to 1.87 s**. Mean list reward stayed near 4.58. Keeping Gumbel-top-k and approximating the loss saved another 0.15 s, but mean list reward fell to 2.86.

![Median training time and mean reward over five seeds. Sequential PL earned 4.567, Gumbel-top-k with exact PL earned 4.585, and Gumbel-top-k with SwR earned 2.858.](docs/assets/controlled.svg)

[Five-seed comparison](docs/experiments/controlled/README.md) · [Original 15 runs](docs/experiments/README.md) · [Mathematical details](docs/methods.md) · [Quick start](#quick-start)

## Learning from a list of recommendations

In this simulated contextual bandit, a two-tower model scores each item for a user by taking the dot product of their embeddings. The policy learns from the ratings it receives for the items it recommends.

### 1. Sample a ranked list

We compare two ways to sample **without replacement**. For fixed scores, both produce the same Plackett–Luce distribution over ordered lists.

- **Sequential sampling** draws one item at a time, removing each selection before the next draw.
- **Gumbel-top-k** adds independent Gumbel noise to each score once, then takes the k highest perturbed scores in descending order.

### 2. Compute the loss for the sampled list

REINFORCE weights the log probability of the sampled list by its total reward. **With either sampler, we can compute this log probability exactly or approximate it.**

- **Exact PL** uses the conditional probability at each position, accounting for the items already selected.
- **Sampling with replacement (SwR)** approximates the loss by reusing the original probabilities at every position. The sampled list still contains distinct items.

![Either sampler can produce the ordered pair A, B. Exact PL uses B’s conditional probability of 75% after A. SwR uses B’s original 30% in the loss.](docs/assets/ranking.svg)

Suppose we recommend two items from A (60%), B (30%) and C (10%). Once A is selected, the chance of B rises to 30% ÷ (30% + 10%) = 75%. Both samplers therefore produce `[A, B]` with probability **0.45**. SwR uses **0.18** inside the logarithm, which generally biases the gradient estimate. The [batched exact calculation](pl.py) reuses a single set of model scores for all positions.

## What changed the results?

- **Sampling.** With 256 items and k = 10, sequential draws took 7.33× as long as Gumbel-top-k on fixed scores. Including scoring and learning reduced the ratio to **2.72×** for 1,000 updates with the same exact loss.
- **Gradient approximation.** Keeping Gumbel-top-k fixed, SwR lowered final reward in all five seeds. The paired drops ranged from 1.55 to 1.88 rating units.
- **Single-item recommendation.** Giving REINFORCE and rating regression the same three learning rates changed the comparison. REINFORCE led at 0.01. Regression achieved the highest mean reward in the sweep, **7.184** at 1.0, versus **3.772** for REINFORCE at 0.1.

These experiments use equal update budgets and synthetic ratings. Every position has equal weight, so reordering a fixed set of items leaves its expected reward unchanged. The [original study](docs/experiments/README.md) also varies list length and catalog size. Its timings come from a different CPU and training loop.

## Quick start

From the repository root, use Python 3.12 on macOS or Linux. The simulator runs on CPU and generates its own data.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python visualize.py --alg PL --sampler gumbel --k 4 --steps 10 \
  --n-users 20 --n-items 30 --batch-size 8 --lr 0.01 --seed 0 \
  --no-show --save-dir figures/quickstart
```

Open `figures/quickstart/` to inspect the reward and loss curves, user–item scores and item frequencies.

## Reproduce the experiments

Use a fresh output directory for each run. The first command runs the five-seed comparison. The second runs the original 15 configurations.

```bash
python ablation.py --output results/ablation
python experiments.py --output results/seed0
```

Compare the generated `summary.csv` files with the [five-seed results](docs/experiments/controlled/summary.csv) and the [original results](docs/experiments/seed0/summary.csv). Run the checks with `python test.py` and `python -m unittest discover -p 'test_*.py'`.

## Implementation and credits

This project grew out of Programming Assignment 1 in Cornell’s CS 4789/5789. The course provided the simulator, model scaffolding, and visualization and testing utilities. My work focused on [single-item policies and losses](pg.py), [ranking samplers and gradients](pl.py), and the original experiments. The [follow-up comparison](ablation.py) separates the effects of sampling, loss approximation and learning rate.
