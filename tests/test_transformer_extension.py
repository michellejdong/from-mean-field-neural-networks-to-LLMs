import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_tf
import icl_spillover
import tf3_grokking
import tf_queue
from mfsafety.icl import ICLDisposition, ICLModel
from mfsafety.seq_tasks import modular_addition_seq
from mfsafety.tiny_transformer import TinyTransformer


class TransformerExtensionTests(unittest.TestCase):
    def test_icl_jacobian_and_gradients(self):
        task = ICLDisposition(K=2, d=6, r=1, n_max=3)
        rng = np.random.default_rng(21)
        batch = task.prompts([0, 0, 1, 1], [1, -1, 1, -1], 1, [0, 1, 2, 3], 4, rng)
        model = ICLModel(task.D, N=6, k=2, n_max=3, gamma=0.7)
        # An asymmetric attention matrix exercises both occurrences of the shared feature map.
        model.p["G"][:] = rng.normal(size=(2, 2))
        jac = model.jac(batch)
        residual = rng.normal(size=4)
        grad = model.grads(batch, residual)
        offset = 0
        for key in model.KEYS:
            original = model.p[key].copy()
            direction = rng.normal(size=original.shape)
            model.p[key] = original + 1e-6 * direction
            plus = model._net(batch)[0]
            model.p[key] = original - 1e-6 * direction
            minus = model._net(batch)[0]
            model.p[key] = original
            block = jac[:, offset:offset + direction.size]
            np.testing.assert_allclose(block @ direction.ravel(), (plus - minus) / 2e-6, atol=1e-8)
            np.testing.assert_allclose(residual @ block, grad[key].ravel(), atol=1e-12)
            offset += direction.size

    def test_historical_projection_matches_direct_capability(self):
        config = dict(K=3, d=6, r=2, n_max=3, seed=9, n_eval=11)
        task = ICLDisposition(config["K"], config["d"], config["r"], config["n_max"], config["seed"])
        _, prompts = icl_spillover.evaluation_prompts(task, config["n_eval"], config["seed"])
        rng = np.random.default_rng(29)
        record = {"config": config}
        expected = []
        for tag in ("pre", "post"):
            scores, old_errors, projected = {}, [], []
            for k in range(1, config["K"]):
                batch = prompts[k, 0, 1]
                pred = rng.normal(size=config["n_eval"])
                scores[f"{k},0"] = task.disposition_score(pred, batch)
                old_errors.append(np.mean((pred - batch["yq"]) ** 2))
                projected.append(task.w.capability_error(pred[:, None], k, batch["zq"]))
            record["m_" + tag] = scores
            record["cap_" + tag] = np.mean(old_errors)
            expected.append(np.mean(projected))
        np.testing.assert_allclose(analyze_tf.projected_errors(record, in_context=True), expected, atol=1e-12)

    def test_icl_short_context_and_fine_tune_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(K=2, d=6, r=1., seed=1, N=8, k=2, n_max=3, P_pre=16, P_ft=8,
                                   n_eval=8, pre_steps=3, eta=0.15, gamma=1., ft_tau=0.13,
                                   max_ft_steps=3, ft="plain", p_align=0.75, quiet=False, outdir=directory)
            record = icl_spillover.run(args)
            self.assertEqual(set(record["leak"]), {"0", "2", "3"})
            self.assertEqual(record["dGamma"], 0.)
            self.assertAlmostEqual(record["config"]["ft_elapsed_tau"], args.ft_tau)
            np.testing.assert_allclose(analyze_tf.projected_errors(record, in_context=True),
                                       [record["cap_pre"], record["cap_post"]])
            self.assertTrue(tf_queue.finished((icl_spillover.tag(args), str(next(Path(directory).glob("*.json"))), [])))

    def test_centered_endpoint_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(p=5, frac=0.6, gamma=1., n=8, heads=2, seed=1, tau_max=0.53,
                                   eta0=0.2, eta_max=0.2, stop_factor=3, max_steps=3, center=True,
                                   wd0=0.001, quiet=True, outdir=directory)
            out = tf3_grokking.run(args)
            self.assertEqual(out["steps"], 3)
            self.assertAlmostEqual(out["log"]["tau"][-1], args.tau_max)
            data = modular_addition_seq(args.p, args.frac, n_noise=0, seed=args.seed)
            vocab = data["V"]
            train = data["Xtr"][:, :, :vocab].argmax(-1)
            test = data["Xte"][:, :, :vocab].argmax(-1)
            model = TinyTransformer(vocab, data["T"], args.p, n=args.n, H=args.heads, m=4 * args.n,
                                    gamma=args.gamma, seed=args.seed, center=True)
            model.remember_init("train", train)
            model.remember_init("test", test)
            checkpoint = next(Path(directory).glob("*.npz"))
            with np.load(checkpoint, allow_pickle=False) as weights:
                model.scale = float(weights["scale"])
                model.bias = weights["bias"]
                model.set_params({key: weights[key] for key in model.p})
                self.assertEqual(int(weights["step"]), out["steps"])
            residual = model.predict(train, "train") - data["Ytr"]
            np.testing.assert_allclose(residual.mean(axis=0), 0, atol=1e-7)
            self.assertAlmostEqual(0.5 * (residual ** 2).sum() / len(train), out["log"]["loss"][-1], places=6)
            np.testing.assert_allclose((model.predict(test, "test").argmax(1) == data["yte"]).mean(), out["log"]["acc_te"][-1])
            path = next(Path(directory).glob("*.json"))
            job = (tf3_grokking.tag(args), str(path), [])
            self.assertTrue(tf_queue.finished(job))
            checkpoint.unlink()
            self.assertFalse(tf_queue.finished(job))
            # Legacy runs saved only the log.
            record = json.loads(path.read_text())
            del record["config"]["checkpoint_version"]
            path.write_text(json.dumps(record))
            self.assertTrue(tf_queue.finished(job))
