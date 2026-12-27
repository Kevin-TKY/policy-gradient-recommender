# Policy Gradient Recommender

A PyTorch study of how policy gradients learn to recommend one item or a ranked list of distinct items. The experiments compare REINFORCE with rating regression, then ask how training time and reward change as the list grows.

For lists of **20 items**, exact Plackett–Luce training took **240.78 seconds** and achieved an estimated mean reward of **7.211** per list. Gumbel-top-k sampling with an approximate loss took **13.91 seconds** and achieved **4.398**. Both runs used 2,000 updates on a CPU with synthetic ratings and a single training seed (0).

![Across four list lengths, exact Plackett–Luce training takes more time and earns higher total and per-item rewards than the approximation.](docs/experiments/seed0/efficiency.png)

[All 15 results](docs/experiments/README.md) · [Policy gradients and sampling](docs/methods.md) · [Run the benchmark](#run-the-benchmark)

## Learning from a list of recommendations

The simulator draws a user, the policy recommends a list, and the simulator returns a noisy rating for each item. A two-tower model scores each user–item pair with the dot product of two learned embeddings. The training objective is to maximize the expected **sum of ratings** for the list.

Suppose the model assigns items A, B and C first-choice probabilities of 60%, 30% and 10%. Once it selects A, only B and C remain. B now has a **75%** chance of being selected next.

| Training method | How the policy selects items | How the loss scores B after A |
| --- | --- | --- |
| Exact Plackett–Luce (PL) | Draw one item at a time, masking previous choices | Uses the conditional probability **0.30 / 0.40 = 0.75** |
| Gumbel-top-k + sampling-with-replacement approximation (SwR) | Perturb the scores once and take the top k | Reuses the original probability **0.30** |

For the same scores, **both samplers draw from the same PL distribution without replacement.** The approximation enters the loss when SwR reuses the full catalog at every position. This saves computation but generally biases the gradient.

## What the experiments show

- **Training cost and reward.** With 1,000 items, the ratio of exact to approximate training time grew from **1.94×** at k = 2 to **17.31×** at k = 20. Exact PL earned higher reward at all four lengths. The ratio covers the full training loop, including changes to both the sampler and the loss.
- **List length.** With 800 items, increasing k from 2 to 8 raised SwR's total reward from **2.873 to 3.271** while average reward per item fell from **1.436 to 0.409**. Total reward alone can hide this decline.
- **Single-item recommendation.** Among the three learning rates, REINFORCE achieved its highest final reward (**4.041**) at a learning rate of 0.1. At 1.0, it assigned nearly all probability to one item per user yet earned only **2.935**. A more concentrated policy can still pick worse items.

The simulator gives every position equal weight. Reordering the same items leaves expected reward unchanged, so the experiment measures which items the policy selects. Each run has the same update budget. The results leave open which method would perform better with equal training time or across different seeds.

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

Open `figures/quickstart/` to inspect the reward and loss curves, the learned user–item scores, and the frequency of each item across sampled lists. This short run checks the installation.

## Run the benchmark

```bash
python experiments.py --steps 2000 --seeds 0 --threads 1 \
  --eval-every 100 --eval-samples 1000 --final-samples 10000 \
  --output results/seed0
```

Use a fresh output directory for each run. Compare `results/seed0/summary.csv` with the [recorded results](docs/experiments/seed0/summary.csv). The [experiment guide](docs/experiments/README.md) explains the evaluation schedule, timing boundaries, and uncertainty estimates.

To run the policy and experiment checks, use `python test.py` and `python -m unittest test_experiments`.

## Implementation and credits

This project builds on Programming Assignment 1 from Cornell University’s CS 4789/5789 (Introduction to Reinforcement Learning). The course provided the simulator, model scaffolding, and visualization and testing utilities. My work focused on the [single-item policy and losses](pg.py), [ranking samplers and gradient estimators](pl.py), and the experiments above. The [benchmark runner](experiments.py) records the configurations, evaluation curves, and final policy probabilities.
