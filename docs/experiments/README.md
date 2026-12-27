# Original experiments · seed 0

[Project overview](../../README.md) · [Methods](../methods.md) · [CSV](seed0/summary.csv) · [Run metadata](seed0/metadata.json)

For the five-seed comparison that separates sampling from the loss and tunes both single-item objectives, see the [controlled experiments](controlled/README.md).

Each of the 15 configurations ran for 2,000 updates with training seed 0. The simulator samples users uniformly. **Reward** estimates the expected sum of ratings across a sampled list. **Reward per item** divides that sum by the list length k.

The ± values give one Monte Carlo standard error for the final evaluation of a fixed policy. They measure uncertainty from sampling users and recommendations. Each policy was trained once, so these estimates exclude variation across training runs.

## How does training cost grow with list length?

Both methods use 1,000 items and a learning rate of 0.01. Exact PL draws and scores each position sequentially. The alternative draws a list with Gumbel-top-k and uses the sampling-with-replacement (SwR) approximation in the loss.

| k | Exact PL reward | SwR reward | Exact PL time | SwR time | Time ratio (PL / SwR) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3.610 ± 0.045 | 3.088 ± 0.046 | 23.96 s | 12.38 s | 1.94× |
| 5 | 5.146 ± 0.071 | 4.000 ± 0.073 | 59.58 s | 12.48 s | 4.78× |
| 10 | 6.101 ± 0.102 | 4.330 ± 0.103 | 120.29 s | 12.66 s | 9.50× |
| 20 | 7.211 ± 0.143 | 4.398 ± 0.145 | 240.78 s | 13.91 s | 17.31× |

![Training time, total rating and rating per item at four list lengths](seed0/efficiency.png)

At k = 20, SwR used **5.8% of the training time** and achieved **61.0% of the final reward** of exact PL. Ratios use the unrounded CSV values. The comparison changes both sampling and gradient computation. Measuring the cost of sampling alone would require timing both samplers on the same fixed scores.

## Does a longer list earn more reward?

These runs use **800 items**, Gumbel-top-k with SwR, and a learning rate of 0.01. Compare list lengths within this group because the 1,000-item experiment uses a different catalog.

| k | Total reward | Reward per item | Training time |
| ---: | ---: | ---: | ---: |
| 2 | 2.873 ± 0.045 | 1.436 | 9.71 s |
| 4 | 3.387 ± 0.065 | 0.847 | 9.79 s |
| 8 | 3.271 ± 0.091 | 0.409 | 9.95 s |

![SwR reward curves for lists of two, four and eight items](seed0/depth_reward.png)

Doubling the list length from four to eight roughly halved the average reward per item. The total rewards were close relative to their evaluation uncertainty. Each length has its own trained policy, so these rows cannot tell us what happens when we append four items to a fixed list.

[First-position probabilities for users 0–7](seed0/depth_probabilities.png)

## How does the learning rate affect single-item recommendations?

For each user, take the largest item probability, then average across all 300 users. This **mean top probability** measures how consistently a policy favors one item. The catalog contains 800 items.

| Objective | Learning rate | Reward | Mean top probability | Training time |
| --- | ---: | ---: | ---: | ---: |
| REINFORCE | 0.01 | 2.335 ± 0.029 | 64.09% | 9.61 s |
| REINFORCE | 0.1 | 4.041 ± 0.022 | 98.91% | 9.54 s |
| REINFORCE | 1.0 | 2.935 ± 0.026 | 99.97% | 9.65 s |
| Rating regression | 0.01 | 0.174 ± 0.032 | 9.92% | 3.60 s |

![Single-item reward curves for three REINFORCE learning rates and rating regression](seed0/single_reward.png)

By update 101, the policies trained at 0.1 and 1.0 had both reached a reward above 2. The policy trained at 0.1 continued to improve and finished ahead. The regression baseline fits ratings on its own sampled actions and uses softmax to choose items. Only one learning rate was tested for regression, so this comparison leaves its best achievable reward open.

[Selection probabilities for users 0–7](seed0/single_probabilities.png)

## Reproduce the measurements

The [original revision](https://github.com/Kevin-TKY/policy-gradient-recommender/tree/4f184546f335b87e792d79386c136e1495389195) matches the source hashes in the recorded metadata. The current implementation shares the scorer and propagates training errors. After [installation](../../README.md#quick-start), run the same protocol from the project root.

```bash
python experiments.py --steps 2000 --seeds 0 --threads 1 \
  --eval-every 100 --eval-samples 1000 --final-samples 10000 \
  --output results/seed0
```

The command runs all 15 configurations sequentially. The recorded training loops took about nine minutes in total on the reference CPU.

| Setting | Recorded value |
| --- | --- |
| Hardware | Apple M5 Max CPU, one intra-op thread and one inter-op thread |
| Software | macOS 26.6.2, Python 3.12.14, PyTorch 2.16.0 |
| Environment | 300 users, 10-dimensional latent vectors, Gaussian rating noise with standard deviation 1 |
| Policy | 14-dimensional user and item embeddings |
| Optimization | Adagrad, batch size 128, weight decay 1e-5 |

**Evaluation.** Each run starts from seed 0. Within a catalog size, the initial environment and embeddings match. The algorithms draw different training samples. The runner evaluates 1,000 samples after updates 1, 101, …, 1,901. It separately evaluates the initial and final policies on 10,000 samples each, in batches of 500, using seed 10,000 and restoring the training random state afterward. Both ranking methods use Gumbel-top-k at evaluation. The curves end with the separate measurement after update 2,000.

**Timing.** The timer includes rollouts, gradient computation with anomaly detection, optimizer steps, and periodic evaluation. It excludes initialization, the separate initial and final evaluations, file export, and plotting. Each time is a single observation.

**Choosing the runner.** Use [experiments.py](../../experiments.py) to reproduce these tables. [visualize.py](../../visualize.py) explores individual runs and uses a different evaluation schedule for PL. Periodic evaluation consumes random numbers from the training stream, so changing its frequency can change the learned policy.

## Inspect the saved runs

- [summary.csv](seed0/summary.csv) contains one row per configuration. The [per-run JSON files](seed0/) contain the corresponding summary, update counts, evaluation values and losses.
- Each `*_probabilities.npz` stores a `probabilities` array with one row per user and one column per item. For lists, each entry is the probability of selecting that item **first**. The heatmaps show the first eight users on a shared 0–1 scale.
- [metadata.json](seed0/metadata.json) records the arguments, hardware and source hashes. The [environment snapshot](seed0/requirements-freeze.txt) includes an editable installation under an earlier package name. Install the current checkout with `python -m pip install -e .`.

To repeat the comparison across training seeds, choose an empty directory and run the following command. Only seed 0 is included here.

```bash
python experiments.py --seeds 0 1 2 3 4 --output results/multiseed
```

The CSV includes every seed. The plots use the first requested seed. For a comparison across seeds, group rows by experiment, method, learning rate and list length before calculating the mean and standard deviation of the final reward.
