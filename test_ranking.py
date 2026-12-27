"""Checks for the ranking example, sampling distribution and ablation protocol."""

import itertools
import unittest

import torch

from ablation import aggregate, configurations, run
from pl import exact_log_probs, sample_ranking, swr_log_probs


class RankingTests(unittest.TestCase):
    def test_worked_example(self):
        scores = torch.tensor([[0.6, 0.3, 0.1]]).log()
        pair = torch.tensor([[0, 1]])
        exact = exact_log_probs(scores, pair).exp()
        swr = swr_log_probs(scores, pair).exp()
        torch.testing.assert_close(exact, torch.tensor([[0.6, 0.75]]))
        torch.testing.assert_close(swr, torch.tensor([[0.6, 0.3]]))

    def test_all_ordered_pairs(self):
        scores = torch.tensor([0.6, 0.3, 0.1]).log()
        pairs = torch.tensor(list(itertools.permutations(range(3), 2)))
        expected = exact_log_probs(scores.expand(6, -1), pairs).sum(1).exp()
        torch.testing.assert_close(expected.sum(), torch.tensor(1.0))
        for sampler in ("sequential", "gumbel"):
            with self.subTest(sampler=sampler):
                torch.manual_seed(42)
                draws = sample_ranking(scores.expand(30000, -1), 2, sampler)
                self.assertTrue((draws[:, 0] != draws[:, 1]).all())
                rates = (draws[:, None, :] == pairs).all(2).float().mean(0)
                torch.testing.assert_close(rates, expected, atol=0.015, rtol=0)

    def test_exact_value_and_gradient_against_masked_softmax(self):
        for k in (1, 3, 4):
            with self.subTest(k=k):
                x = torch.tensor(
                    [[0.4, 1.3, -0.7, 0.1], [1000.0, -1000.0, 20.0, 17.0]],
                    dtype=torch.float64,
                    requires_grad=True,
                )
                ids = torch.tensor([[3, 0, 2, 1], [0, 2, 3, 1]])[:, :k]
                actual = exact_log_probs(x, ids)
                remaining = x
                terms = []
                for item in ids.split(1, dim=1):
                    terms.append(remaining.log_softmax(1).gather(1, item))
                    remaining = remaining.scatter(1, item, -torch.inf)
                expected = torch.cat(terms, dim=1)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(
                    torch.autograd.grad(actual.sum(), x)[0],
                    torch.autograd.grad(expected.sum(), x)[0],
                )
                if k == 1:
                    torch.testing.assert_close(actual, swr_log_probs(x, ids))
                if k == 4:
                    torch.testing.assert_close(
                        actual[:, -1], torch.zeros_like(actual[:, -1])
                    )

    def test_invalid_sampler_or_depth(self):
        for k, method in [(0, "gumbel"), (4, "sequential"), (1, "unknown")]:
            with self.assertRaises(ValueError):
                sample_ranking(torch.zeros(2, 3), k, method)


class AblationTests(unittest.TestCase):
    def test_runs_repeat_and_summary_uses_seed_variation(self):
        rows = []
        for cfg in configurations():
            a = run(0, 2, 50, *cfg)
            self.assertEqual(a["reward"], run(0, 2, 50, *cfg)["reward"])
            rows.extend([a, dict(a, seed=1, reward=a["reward"] + 2)])
        summaries = list(aggregate(rows))
        self.assertEqual(len(summaries), 9)
        for row in summaries:
            self.assertEqual(row["seeds"], 2)
            self.assertAlmostEqual(row["sd_reward"], 2**0.5)


if __name__ == "__main__":
    unittest.main()
