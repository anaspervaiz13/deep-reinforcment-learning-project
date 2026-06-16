import unittest


import dqn
import run_original_code


class RunOriginalCodeTests(unittest.TestCase):
    def test_default_args_use_pretrained_mode(self):
        args = run_original_code.parse_args([])
        self.assertEqual(args.mode, "pretrained")
        self.assertEqual(args.episodes, 200)

    def test_train_mode_accepts_custom_episode_count(self):
        args = run_original_code.parse_args(["--mode", "train", "--episodes", "50"])
        self.assertEqual(args.mode, "train")
        self.assertEqual(args.episodes, 50)

    def test_default_pretrained_path_points_to_saved_model(self):
        path = run_original_code.default_pretrained_path()
        self.assertTrue(path.endswith("saved_nets\\rtp_20_10_90_2_2"))

    def test_checkpoint_load_kwargs_disable_weights_only(self):
        kwargs = dqn.checkpoint_load_kwargs()
        self.assertIn("weights_only", kwargs)
        self.assertFalse(kwargs["weights_only"])


if __name__ == "__main__":
    unittest.main()
