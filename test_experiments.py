"""Regression checks for benchmark evaluation scheduling and RNG isolation."""
import unittest
from unittest.mock import patch

import torch

from env import RecEnv
from experiments import evaluate
from pg import SoftmaxPolicy, train_SoftmaxPolicy
from pl import PlackettLucePolicy, train_PLPolicy_autoregressively, train_PLPolicy_efficiently


class ExperimentProtocolTests(unittest.TestCase):
    def test_evaluation_schedule_and_defaults(self):
        cases = [
            (SoftmaxPolicy, train_SoftmaxPolicy, 'PolicyGradient', 1, 1, 1000),
            (PlackettLucePolicy, train_PLPolicy_efficiently, 'PolicyGradient', 2, 5, 10000),
            (PlackettLucePolicy, train_PLPolicy_autoregressively, 'AutoRegressive', 2, 5, 10000),
        ]
        for cls, trainer, loss, k, default_calls, default_samples in cases:
            for custom in (False, True):
                with self.subTest(trainer=trainer.__name__, custom=custom):
                    torch.manual_seed(7)
                    env = RecEnv(n_users=4, n_items=9, n_dim=3, reward_type='rating')
                    policy = cls(n_users=4, n_items=9, model_dim=3, reward_type='rating')
                    options = dict(eval_every=2, eval_samples=17) if custom else {}
                    with patch.object(env, 'evaluate', return_value=torch.tensor(1.0)) as evaluator:
                        _, losses, values, _ = trainer(env, policy, loss_type=loss, n_steps=5,
                                                      batch_size=4, ranking_length=k, **options)
                    self.assertEqual(evaluator.call_count, 3 if custom else default_calls)
                    self.assertEqual(len(values), evaluator.call_count)
                    self.assertTrue(torch.isfinite(losses).all())
                    for call in evaluator.call_args_list:
                        self.assertEqual(call.kwargs['n_samples'], 17 if custom else default_samples)
                        self.assertEqual(call.kwargs['ranking_length'], k)
                    with self.assertRaises(ValueError):
                        trainer(env, policy, n_steps=5, eval_every=0)

    def test_final_evaluation_is_repeatable_and_preserves_rng(self):
        torch.manual_seed(19)
        env = RecEnv(n_users=4, n_items=9, n_dim=3, reward_type='rating')
        policy = PlackettLucePolicy(n_users=4, n_items=9, model_dim=3, reward_type='rating')
        before = torch.get_rng_state().clone()
        first = evaluate(env, policy, 2, seed=3, samples=503)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(first, evaluate(env, policy, 2, seed=3, samples=503))
        self.assertTrue(all(torch.isfinite(torch.tensor(first))))
        self.assertGreater(first[1], 0)


if __name__ == '__main__':
    unittest.main()
