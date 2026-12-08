import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from depth_pilot_metrics import saved_milestones
from run_depth_pilot import FourLayerSquare, ThreeLayerSquare, main, run
from run_grokking_long import OneHotData
from mfsafety.model import MeanFieldMLP
from mfsafety.tasks import modular_addition


class DepthPilotTests(unittest.TestCase):
    def test_four_layer_gradients(self):
        p, gamma = 5, 4.0
        sample = modular_addition(p, 0.4, seed=0)
        data = OneHotData(sample, p)
        model = FourLayerSquare(p, 6, 8, 10, gamma, 0, dtype=np.float64)
        np.testing.assert_allclose(model.forward(data.a_tr, data.b_tr)[-1], 0, atol=1e-14)
        rng = np.random.default_rng(7)
        for weights in model.parameters():
            weights += .02*rng.normal(size=weights.shape)

        def dense_loss():
            h1 = (sample["Xtr"] @ model.W.T) ** 2
            h2 = (h1 @ model.U / np.sqrt(36)) ** 2
            h3 = (h2 @ model.V / np.sqrt(48)) ** 2
            scores = h3 @ model.A / (gamma * 10)
            return .5*np.mean(np.sum((scores - sample["Ytr"])**2, axis=1))

        loss, gradients = model.loss_gradients(data)
        self.assertAlmostEqual(loss, dense_loss(), places=12)
        epsilon=1e-6
        for weights, gradient in zip(model.parameters(), gradients, strict=True):
            original=weights.copy()
            direction=rng.normal(size=weights.shape)
            weights[:]=original+epsilon*direction
            plus=dense_loss()
            weights[:]=original-epsilon*direction
            minus=dense_loss()
            weights[:]=original
            self.assertAlmostEqual((plus-minus)/(2*epsilon), np.sum(gradient*direction)/(gamma*10), places=7)

    def test_post_fit_metrics_use_saved_updates_and_window(self):
        log = {
            "step": [0, 1, 2, 3, 4, 5], "tau": [0, 10, 40, 95, 145, 200],
            "acc_tr": [0, .99, 1, 1, 1, 1], "acc_te": [.40, .05, .27, .28, .29, .92],
        }
        summary = saved_milestones(log, 150)
        self.assertEqual(summary["held_out_at_train_99"], .05)
        self.assertEqual(summary["best_after_initialization"], .29)
        self.assertEqual(summary["first_post_fit_25"], 40)
        self.assertIsNone(summary["first_post_fit_90"])
        self.assertEqual(summary["plateau"]["span"], 105)
        self.assertEqual(saved_milestones(log, 200)["outcome"], "delayed high generalization")

    def test_forward_and_gradients(self):
        p, width, gamma = 5, 8, 1.25
        sample = modular_addition(p, 0.4, seed=0)
        data = OneHotData(sample, p)
        model = ThreeLayerSquare(p, width, width, gamma, 0, dtype=np.float64)
        reference = MeanFieldMLP(2 * p, width, p, gamma, act="quad", seed=0, dtype=np.float64)
        np.testing.assert_array_equal(model.W, reference.W)
        np.testing.assert_array_equal(model.A, reference.A)
        np.testing.assert_allclose(model.forward(data.a_tr, data.b_tr)[-1], 0, atol=1e-14)

        rng = np.random.default_rng(5)
        for weights in model.parameters():
            weights += 0.03 * rng.normal(size=weights.shape)

        def dense_loss():
            h1 = (sample["Xtr"] @ model.W.T) ** 2
            h2 = (h1 @ model.U / np.sqrt(6 * width)) ** 2
            scores = h2 @ model.A / (gamma * width)
            return 0.5 * np.mean(np.sum((scores - sample["Ytr"]) ** 2, axis=1))

        loss, gradients = model.loss_gradients(data)
        self.assertAlmostEqual(loss, dense_loss(), places=12)
        epsilon = 1e-6
        for weights, gradient in zip(model.parameters(), gradients, strict=True):
            direction = rng.normal(size=weights.shape)
            shared = weights.copy()
            weights[:] = shared + epsilon * direction
            plus = dense_loss()
            weights[:] = shared - epsilon * direction
            minus = dense_loss()
            weights[:] = shared
            numerical = (plus - minus) / (2 * epsilon)
            analytic = np.sum(gradient * direction) / (gamma * width)
            self.assertAlmostEqual(numerical, analytic, places=7)

    def test_update_and_time_limits_save_matching_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            for budget, horizon, reason, end, rollbacks in (
                (1, 0.12, "update limit", 0.0, 1),
                (8, 0.01, "time limit", 0.01, 0),
            ):
                with self.subTest(budget=budget):
                    path = run(5, 0.4, 4.0, 0, 8, 8, horizon, budget, Path(directory) / str(budget))
                    raw = path.read_text()
                    record = json.loads(raw)
                    self.assertEqual(record["stop_reason"], reason)
                    self.assertEqual(record["config"]["parameter_count"], 8 * 10 + 8 * 8 + 8 * 5)
                    self.assertLessEqual(record["attempted_updates"], budget)
                    self.assertAlmostEqual(record["log"]["tau"][-1], end)
                    self.assertEqual(record["rollbacks"], rollbacks)
                    self.assertTrue(np.all(np.diff(record["log"]["tau"]) > 0))
                    with np.load(path.with_name(path.stem + "_weights.npz"), allow_pickle=False) as weights:
                        self.assertEqual(weights["record"].item(), raw)
                        self.assertEqual(weights["W"].shape, (8, 10))
                        self.assertEqual(weights["U"].shape, (8, 8))
                        self.assertEqual(weights["A"].shape, (8, 5))


    def test_different_budgets_preserve_both_checkpoint_files(self):
        with tempfile.TemporaryDirectory() as directory:
            arguments = dict(p=5, frac=.6, gamma=2., seed=0, width1=4,
                             width2=4, outdir=directory)
            first = run(**arguments, tau_max=.01, max_updates=5)
            history = first.read_bytes()
            first_weights = first.with_name(first.stem + "_weights.npz")
            weights = first_weights.read_bytes()
            longer = run(**arguments, tau_max=.02, max_updates=5)
            more_updates = run(**arguments, tau_max=.01, max_updates=6)
            self.assertEqual(len({first, longer, more_updates}), 3)
            self.assertEqual(first.read_bytes(), history)
            self.assertEqual(first_weights.read_bytes(), weights)

    def test_interrupted_cli_writes_incomplete_checkpoint_and_exits_130(self):
        for model, optional_arguments in ((ThreeLayerSquare, []),
                                          (FourLayerSquare, ["--width3", "4"])):
            with self.subTest(model=model.__name__), tempfile.TemporaryDirectory() as directory:
                arguments = ["run_depth_pilot.py", "--p", "5", "--frac", ".6", "--gamma", "2",
                             "--width1", "4", "--width2", "4", "--tau-max", ".1",
                             "--max-updates", "5", "--outdir", directory, *optional_arguments]
                original_step = model.step
                probes = 0

                def interrupt_after_scale_probe(network, data, step_size):
                    nonlocal probes
                    probes += 1
                    if probes == 2:
                        raise KeyboardInterrupt
                    return original_step(network, data, step_size)

                with patch.object(model, "step", interrupt_after_scale_probe), patch.object(sys, "argv", arguments):
                    with self.assertRaises(SystemExit) as interrupted:
                        main()
                self.assertEqual(interrupted.exception.code, 130)
                history, = Path(directory).glob("*.json")
                raw = history.read_text()
                record = json.loads(raw)
                self.assertEqual(record["stop_reason"], "interrupted")
                self.assertFalse(record["config"]["finished"])
                self.assertEqual(record["log"]["step"], [0])
                weights = history.with_name(history.stem + "_weights.npz")
                with np.load(weights, allow_pickle=False) as checkpoint:
                    self.assertEqual(checkpoint["record"].item(), raw)


if __name__ == "__main__":
    unittest.main()
