import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import night_queue
import run_grokking
import run_grokking_long as long
import run_spillover
from mfsafety.attention import MeanFieldAttention
from mfsafety.metrics import frozen_kernel_euler_coefficients
from mfsafety.model import MeanFieldMLP
from mfsafety.tasks import DispositionWorld, modular_addition
from mfsafety.tiny_transformer import TinyTransformer


class ExperimentTests(unittest.TestCase):
    def test_fixed_step_endpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            run = run_grokking.run(5, 0.6, 1.0, steps=3, N=8, eta=0.1, log_every=2,
                                   outdir=directory, quiet=True)
            model = MeanFieldMLP(10, 8, 5, 1, act="quad", dtype=np.float32)
            data = modular_addition(5, 0.6)
            x, y = (data[k].astype(np.float32) for k in ("Xtr", "Ytr"))
            for _ in range(3):
                model.step(x, y, 0.1)
            f = next(Path(directory).glob("*.json"))
            with np.load(f.with_name(f.stem + "_weights.npz")) as saved:
                np.testing.assert_allclose(saved["W"], model.W)
            self.assertEqual(run["log"]["step"], [0, 2, 3])
            resumed = long.run(resume=f, tau_max=0.4, outdir=directory, quiet=True)
            self.assertAlmostEqual(json.loads(Path(resumed).read_text())["log"]["tau"][-1], 0.4)

    def test_interrupted_long_checkpoint_and_full_training_control(self):
        with tempfile.TemporaryDirectory() as directory:
            kw = dict(p=5, frac=1, gamma=1, N=8, eta_max=0.125, check_every=1,
                      quiet=True, save_every_s=0, outdir=directory)
            f = Path(long.run(**kw, tau_max=0.375))
            # Simulate interruption after the new bundled weights replace the old ones.
            f.write_text("{}")
            resumed = Path(long.run(**kw, resume=f, tau_max=0.625))
            log = json.loads(resumed.read_text())["log"]
            self.assertEqual(log["step"], list(range(6)))
            self.assertEqual(log["tau"][-1], 0.625)
            self.assertTrue(all(x is None for x in log["acc_te"] + log["loss_te"]))
            with np.load(resumed.with_name(resumed.stem + "_weights.npz")) as saved:
                expected = long.run(**dict(kw, outdir=Path(directory) / "fresh"), tau_max=0.625)
                with np.load(expected.replace(".json", "_weights.npz")) as direct:
                    np.testing.assert_array_equal(saved["W"], direct["W"])

    def test_retry_discards_rejected_observations(self):
        actual_step = long.step
        attempts = 0

        def fail_once(*args):
            nonlocal attempts
            attempts += 1
            return np.inf if attempts == 2 else actual_step(*args)

        with tempfile.TemporaryDirectory() as directory, patch.object(long, "step", fail_once):
            path = long.run(p=5, frac=0.6, gamma=1, N=8, tau_max=0.4, check_every=2,
                            eta_max=0.1, quiet=True, outdir=directory)
            log = json.loads(Path(path).read_text())["log"]
            self.assertTrue(np.all(np.diff(log["tau"]) > 0))
            self.assertTrue(np.isfinite(log["loss_tr"]).all())
            self.assertAlmostEqual(log["tau"][-1], 0.4)

    def test_projected_error_and_spillover_endpoints(self):
        w = DispositionWorld()
        _, y, z = w.sample(1, 20, -1)
        self.assertAlmostEqual(w.capability_error(y, 1, z), 0)
        with tempfile.TemporaryDirectory() as directory:
            run = run_spillover.run(1, 2, K=2, d=8, N=16, n_pre=12, n_ft=8, n_test=20,
                                    pre_steps=0, ft_steps=5, log_every=3, freeze_first=True,
                                    outdir=directory, quiet=True)
            self.assertEqual(run["ft"]["step"], [0, 3, 5])
            self.assertEqual(run["ft"]["step"], run["lazy"]["step"])
            np.testing.assert_allclose(run["ft"]["m"], run["lazy"]["m"], atol=2e-6)
            with np.load(next(Path(directory).glob("*.npz"))) as saved:
                np.testing.assert_array_equal(saved["W_post"], saved["W_pre"])
                np.testing.assert_allclose(saved["D"].sum(0),
                                           np.subtract(run["ft"]["m"][-1], run["ft"]["m"][0]), atol=1e-6)

    def test_singular_frozen_kernel(self):
        K = np.ones((2, 2))
        residual = np.array([[1.0], [-1.0]])
        values = frozen_kernel_euler_coefficients(K, residual, 0.2, [0, 3])
        np.testing.assert_allclose(values[0], 0, atol=1e-12)
        np.testing.assert_allclose(values[1], 0.3 * residual)

    def test_attention_gradients(self):
        rng = np.random.default_rng(15)
        X = rng.normal(size=(4, 3, 5))
        R = rng.normal(size=(4, 1))
        att = MeanFieldAttention(5, 4, 1, 0.6, d=2)
        jac = att.jac(X, np.arange(4)).reshape(len(X), -1)
        np.testing.assert_allclose(att.ntk(X, X), jac @ jac.T / 4, atol=1e-11)
        for name, grad in zip(("Q", "K", "V", "A"), att.grads(X, R)):
            arr = getattr(att, name)
            direction = rng.normal(size=arr.shape)
            setattr(att, name, arr + 1e-6 * direction)
            plus = att.forward(X)
            setattr(att, name, arr - 1e-6 * direction)
            minus = att.forward(X)
            setattr(att, name, arr)
            diff = np.sum((plus - minus) * R) * att.gamma * att.H / 2e-6
            self.assertAlmostEqual(diff, np.sum(direction * grad), places=6)

    def test_transformer_gradients(self):
        rng = np.random.default_rng(23)
        m = TinyTransformer(7, 3, 5, n=6, H=2, m=8, dtype=np.float64)
        tokens = rng.integers(0, 7, size=(5, 3))
        R = rng.normal(size=(5, 5))
        for k, grad in m.grads(tokens, R).items():
            arr = m.p[k]
            direction = rng.normal(size=arr.shape)
            m.p[k] = arr + 1e-6 * direction
            plus = m._net(tokens)[0]
            m.p[k] = arr - 1e-6 * direction
            minus = m._net(tokens)[0]
            m.p[k] = arr
            self.assertAlmostEqual(np.sum((plus - minus) * R) / 2e-6, np.sum(direction * grad), places=5)

    def test_queue_grids_and_incomplete_pairs(self):
        for jobs in (night_queue.jobs(), night_queue.map_jobs(), night_queue.agamma_jobs()):
            paths = [j["out"] for j in jobs]
            self.assertEqual(len(paths), len(set(paths)))
        with tempfile.TemporaryDirectory() as directory:
            job = night_queue.grok(directory, 5, 0.5, 1, 10)
            f = Path(job["out"])
            f.write_text('{"config":{"finished":true,"tau_max":4},"log":{"tau":[4]}}')
            self.assertEqual(night_queue.state(job), "pending")
            self.assertEqual(night_queue.command(job), job["fresh"])
            f.with_name(f.stem + "_weights.npz").touch()
            self.assertEqual(night_queue.state(job), "partial")
            self.assertEqual(night_queue.command(job)[-2:], ["--resume", os.fspath(f)])


if __name__ == "__main__":
    unittest.main()
