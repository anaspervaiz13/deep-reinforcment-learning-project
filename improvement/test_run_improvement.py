import os
import unittest


import run_improvement
import ddqn
import torch


class ImprovementTests(unittest.TestCase):
    def test_default_args_use_ddqn_and_50_episodes(self):
        args = run_improvement.parse_args([])
        self.assertEqual(args.agent, "ddqn")
        self.assertEqual(args.episodes, 50)

    def test_default_results_dir_is_inside_improvement(self):
        result_dir = run_improvement.default_results_dir()
        self.assertTrue(result_dir.endswith(os.path.join("improvement", "results")))

    def test_double_q_target_uses_eval_argmax_and_target_value(self):
        q_eval_next = torch.tensor([[1.0, 3.0, 2.0]], dtype=torch.float32)
        q_target_next = torch.tensor([[10.0, 20.0, 30.0]], dtype=torch.float32)
        target = ddqn.double_q_bootstrap(q_eval_next, q_target_next)
        self.assertAlmostEqual(float(target.item()), 20.0)


if __name__ == "__main__":
    unittest.main()
