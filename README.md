# Policy Gradient Recommender

**English** · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

Can a recommender learn to pick ten distinct items faster while keeping the same reward? This PyTorch project compares two ways to sample ranked lists and two ways to compute their policy gradients in a synthetic contextual bandit.

**The largest time saving came from changing the sampler.** With the exact Plackett–Luce (PL) loss, switching to Gumbel-top-k cut median training time from **5.08 s to 1.87 s**. Mean list reward stayed close to 4.58. Approximating the loss saved another 0.15 s and reduced mean reward to 2.86.

![Median training time and mean reward over five seeds. Sequential PL earned 4.567, Gumbel-top-k with exact PL earned 4.585, and Gumbel-top-k with SwR earned 2.858.](docs/assets/controlled.svg)

[Five-seed comparison](docs/experiments/controlled/README.md) · [Original 15 runs](docs/experiments/README.md) · [Mathematical details](docs/methods.md) · [Quick start](#quick-start)

## Learning from a list of recommendations

A two-tower model scores each user–item pair with the dot product of their learned embeddings. The simulator returns a noisy rating for each selected item. The ranking policy learns to maximize the expected **sum of ratings** for the list.

Two samplers produce the same distribution over lists for a fixed set of scores. **Sequential sampling** removes each chosen item before the next draw. **Gumbel-top-k** adds random noise to the scores once and selects the k largest perturbed scores. Both produce distinct items.

![After A is selected, B’s probability rises from 30% to 75%. Exact PL uses 75% in the loss. SwR reuses 30%.](docs/assets/ranking.svg)

In this example, both samplers draw A followed by B with probability **0.45**. The sampling-with-replacement (SwR) approximation reuses the original probabilities inside the loss, giving **0.18** inside the logarithm. That shortcut generally biases the gradient. The [batched exact implementation](pl.py) computes all the conditional probabilities from one set of scores.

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
