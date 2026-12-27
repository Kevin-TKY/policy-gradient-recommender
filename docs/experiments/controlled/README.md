# Separating the sampler from the loss

[Overview](../../../README.md) · [Implementation](../../../ablation.py) · [Per-seed results](runs.csv) · [Summary](summary.csv) · [Environment and source hashes](metadata.json)

The [original benchmark](../README.md) compared two complete training loops. To find out which change mattered, this experiment holds the model and training loop fixed and adds a third configuration, Gumbel-top-k with the exact Plackett–Luce (PL) likelihood.

## Ranking ten items

All three configurations score the catalog **once per batch**. They use the same learning rate (0.01), optimizer, and update budget. Rewards are the mean ± sample standard deviation across five training seeds. Time is the median of five training loops.

| Sampling | Loss | Final list reward | Training time |
| --- | --- | ---: | ---: |
| Sequential | Exact PL | 4.567 ± 0.781 | 5.083 s |
| Gumbel-top-k | Exact PL | 4.585 ± 0.752 | 1.868 s |
| Gumbel-top-k | SwR | 2.858 ± 0.770 | 1.722 s |

**Change the sampler.** With exact PL, Gumbel-top-k took 63.2% less time by the ratio of medians. The two methods had close mean rewards. For each seed, the absolute difference was below 0.084. The small sample gives limited evidence about how closely the learned policies agree.

**Change the loss.** With Gumbel-top-k, replacing the exact likelihood with SwR reduced median time by another 7.8%. Reward fell in all five paired comparisons, by 1.55 to 1.88 rating units. The time advantage varied by seed and reversed once.

The comparison uses equal update counts. A wall-clock budget would let faster methods take more steps. The simulator assigns no position weights, so it rewards selecting good items regardless of order.

## Timing just the sampler

The [timing records](sampling.csv) use a fixed 64 × 256 matrix of standard normal logits per seed. Each method gets five warm-up calls and 100 timed calls per list length. Each cell is the median of the five per-seed medians, in milliseconds per batch. The ratio uses unrounded values.

| List length | Sequential | Gumbel-top-k | Sequential / Gumbel |
| ---: | ---: | ---: | ---: |
| 2 | 0.720 ms | 0.357 ms | 2.01× |
| 5 | 1.838 ms | 0.513 ms | 3.58× |
| 10 | 3.686 ms | 0.503 ms | 7.33× |
| 20 | 7.780 ms | 0.546 ms | 14.26× |

This timer includes generating the Gumbel noise and selecting item IDs. It excludes model scoring, simulated feedback, gradients, optimizer updates and evaluation. At k = 10, the ratio falls from 7.33× for draws alone to 2.72× for the whole training loop because both methods also perform the same scoring and learning work.

## Single-item recommendations

Each objective gets the same three learning rates. Every interaction follows the current softmax policy, including evaluation of the regression model.

| Learning rate | REINFORCE | Rating regression |
| ---: | ---: | ---: |
| 0.01 | 2.281 ± 0.134 | 0.320 ± 0.104 |
| 0.1 | 3.772 ± 0.231 | 3.226 ± 0.184 |
| 1.0 | 2.247 ± 0.274 | 7.184 ± 0.317 |

At 0.01, REINFORCE leads by 1.96. At 1.0, regression leads by 4.94. The best settings in this sweep were selected and reported on the same five seeds. An independent set of seeds would be needed to estimate performance after tuning.

## Reproduce the comparison

Follow the [installation instructions](../../../README.md#quick-start), then run the following command from the repository root with a fresh output directory.

```bash
python ablation.py --steps 1000 --samples 10000 --seeds 0 1 2 3 4 \
  --repeats 100 --output results/ablation
```

- **Environment.** Single-threaded CPU, AMD EPYC 9V74, Linux x86-64, Python 3.12.16 and PyTorch 2.16.0+cpu. Timings depend on machine load and hardware.
- **Training.** Each seed generates 128 users and 256 items with 10-dimensional latent vectors. The two towers learn 14-dimensional embeddings. Adagrad uses weight decay 1e-5, batch size 64 and 1,000 updates. Ratings include Gaussian noise with standard deviation 1.
- **Pairing.** Within a seed, the simulator and model start identically. A separate generator seeded with 20,000 + seed supplies users and rating noise. Methods with the same list length share these draws. Sampled lists can differ. Changing the seed changes the environment as well as the model and feedback.
- **Evaluation.** Each trained policy draws 10,000 recommendations in batches of 500 with seed 10,000 + training seed. The simulator uses conditional mean ratings for the sampled items. The column `eval_mc_se` describes Monte Carlo uncertainty for that policy. The column `sd_reward` describes variation across seeds.
- **Timing.** The runner warms up each configuration, shuffles training order within each seed and times the update loop only. Unlike the original runs, this loop has no periodic evaluation or backward anomaly detection. Compare times within each study.

The [tests](../../../test_ranking.py) compare batched PL values and gradients with a sequential masked softmax, check both sampling distributions on a small catalog, and verify the worked example and repeatability.
