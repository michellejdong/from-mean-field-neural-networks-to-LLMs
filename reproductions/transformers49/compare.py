"""Validate one fresh run per manifest entry and write the paired measurements and figure."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

import rerun

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_tf import projected_errors
from mfsafety.attention import MeanFieldAttention
from mfsafety.seq_tasks import modular_addition_seq
from mfsafety.tiny_transformer import TinyTransformer
from tf_grokking import ipr_single
from tf3_grokking import ipr_cols


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite_tree(value):
    if isinstance(value, dict):
        return all(map(finite_tree, value.values()))
    if isinstance(value, list):
        return all(map(finite_tree, value))
    return not isinstance(value, float) or np.isfinite(value)


def receipts(directory, names):
    files = sorted(directory.glob("shard-*.json")) + sorted((directory / "provenance").glob("shard-*.json"))
    hashes, shards = {}, set()
    for path in files:
        receipt = json.loads(path.read_bytes())
        require(receipt["trainer"] == rerun.TRAINER, f"Trainer mismatch in {path}")
        require(receipt["shards"] == len(files) and receipt["shard"] not in shards, f"Invalid shard set in {path}")
        shards.add(receipt["shard"])
        for entry in receipt["results"]:
            name = entry["path"]
            require(name not in hashes, f"Duplicated receipt for {name}")
            hashes[name] = entry["sha256"]
    require(shards == set(range(len(files))) and set(hashes) == set(names), "Incomplete training receipts")
    return hashes


def crossing(values, times, threshold):
    return next((t for v, t in zip(values, times) if v >= threshold), None)


def grokking_metrics(record, fresh):
    c, log = record["config"], record["log"]
    times = log["tau"]
    require(times[0] == 0 and np.all(np.diff(times) > 0), "Invalid evaluation times")
    require(all(len(v) == len(times) for v in log.values()), "Inconsistent trajectory lengths")
    t90 = crossing(log["acc_te"], times, .9)
    require(t90 == record["t90"], "Inconsistent first observed 90% crossing")
    if fresh:
        require(record["steps"] <= c["max_steps"] and times[-1] <= c["tau_max"] + 1e-7, "Budget exceeded")
        stopped = (record["steps"] == c["max_steps"] or np.isclose(times[-1], c["tau_max"])
                   or log["loss"][-1] < 1e-7 or (t90 is not None and times[-1] >= c["stop_factor"] * max(t90, 1)))
        require(stopped, "Trajectory ended without a stopping criterion")
    return dict(steps=record["steps"], tau_last=times[-1], test_final=log["acc_te"][-1],
                test_peak=max(log["acc_te"]), test_t90=t90, train_final=log["acc_tr"][-1],
                train_t99=crossing(log["acc_tr"], times, .99), loss=log["loss"][-1],
                fourier_ipr=log["ipr"][-1], operand_attention=log["attn_ab"][-1])


def check_checkpoint(path, record, tiny, *, archived=False):
    c, log = record["config"], record["log"]
    data = modular_addition_seq(c["p"], c["frac"], n_noise=c.get("noise", 0), seed=c["seed"])
    train, test = data["Xtr"].astype(np.float32), data["Xte"].astype(np.float32)
    tr_tokens = train[:, :, :data["V"]].argmax(-1)
    te_tokens = test[:, :, :data["V"]].argmax(-1)
    with np.load(path, allow_pickle=False) as w:
        require(all(np.isfinite(w[key]).all() for key in w.files), f"Nonfinite weights in {path}")
        if tiny:
            model = TinyTransformer(data["V"], data["T"], c["p"], n=c["n"], H=c["heads"], m=4*c["n"],
                                    gamma=c["gamma"], seed=c["seed"], center=c["center"])
            model.remember_init("train", tr_tokens)
            model.remember_init("test", te_tokens)
            np.testing.assert_array_equal(model.p["W_E"], w["E0"])
            require(int(w["step"]) == record["steps"] and float(w["scale"]) > 0, "Checkpoint metadata mismatch")
            model.bias, model.scale = w["bias"], float(w["scale"])
        else:
            model = MeanFieldAttention(data["D"], c["H"], c["p"], c["gamma"], d=c["d"],
                                       act="quad", qk_scale=c["qk_scale"], seed=c["seed"], dtype=np.float32)
        for key, v in model.params().items():
            require(v.shape == w[key].shape, f"Incorrect shape for {key} in {path}")
        model.set_params({k: w[k] for k in model.params()})
        if tiny:
            ftr, fte = model.predict(tr_tokens, "train"), model.predict(te_tokens, "test")
            np.testing.assert_allclose((ftr - data["Ytr"]).mean(0), 0, atol=3e-6)
            np.testing.assert_allclose(ipr_cols(w["W_E"] - w["E0"], c["p"]), log["ipr_dE"][-1], atol=1e-7)
            ipr = ipr_cols(w["W_E"], c["p"])
        else:
            ftr, fte = model.forward(train), model.forward(test)
            ipr = ipr_single(w["V"], c["p"])
        if not archived:
            np.testing.assert_allclose(ipr, log["ipr"][-1], atol=1e-7)
    correct = fte.argmax(1) == data["yte"]
    # Older checkpoints can follow the last logged evaluation. Score those weights directly.
    if not archived:
        np.testing.assert_allclose([correct.mean(), (ftr.argmax(1) == data["ytr"]).mean()],
                                   [log["acc_te"][-1], log["acc_tr"][-1]], atol=1e-9)
        np.testing.assert_allclose(0.5 * np.sum((ftr - data["Ytr"]) ** 2) / len(ftr), log["loss"][-1],
                                   rtol=3e-4, atol=3e-7)
    train_pairs = set(map(tuple, tr_tokens[:, :2]))
    swapped = np.array([(b, a) in train_pairs for a, b in te_tokens[:, :2]])
    side = "archive" if archived else "fresh"
    return {"test_n_swapped": int(swapped.sum()), "test_n_unswapped": int((~swapped).sum()),
            side + "_correct_swapped": int(correct[swapped].sum()),
            side + "_correct_unswapped": int(correct[~swapped].sum())}


def spillover_metrics(record, icl, fresh):
    c = record["config"]
    if fresh:
        require(c["capability_metric"] == "disposition_projected_mse" and
                c["kernel_baseline"] == "unregularized_euler", "Unexpected diagnostic definitions")
    pre, post = projected_errors(record, in_context=icl)
    require(min(pre, post) >= -1e-7, "Invalid projected error")
    metrics = dict(skill_mse_pre=pre, skill_mse_post=post)
    if icl:
        if fresh:
            steps = sum(count for _, count in c["ft_schedule"])
            tau = sum(eta * count for eta, count in c["ft_schedule"])
            require(steps == c["ft_steps"] <= c["max_ft_steps"] and tau <= c["ft_tau"] + 1e-8, "Fine-tuning budget exceeded")
            np.testing.assert_allclose(tau, c["ft_elapsed_tau"])
        metrics.update(gamma_matrix_change=record["dGamma"], misaligned_pre_all=record["icl_neg"],
                       misaligned_post_untouched=record["neg_post"], misaligned_pre_untouched=record.get("neg_pre"),
                       alignment_pre=record["align_pre"], alignment_post=record["align_post"])
        for stage, baseline, prefix in [("m_post", "leak", "measured"), ("m_lazy", "leak_lazy", "kernel")]:
            require(set(record[baseline]) == {"0", "2", "6", "12"}, "Missing context lengths")
            for n, obs in record[baseline].items():
                d = np.array([record["m_pre"][f"{k},{n}"] - record[stage][f"{k},{n}"] for k in range(c["K"])])
                np.testing.assert_allclose([d[0], d[1:].mean(), d[1:].mean() / d[0]],
                                           [obs["target"], obs["others"], obs["ratio"]])
                metrics[f"{prefix}_leak_n{n}"] = obs["ratio"]
                metrics[f"{prefix}_target_n{n}"] = obs["target"]
                metrics[f"{prefix}_others_n{n}"] = obs["others"]
    else:
        require(c["n_kernel"] == c["n_test"], "Comparison requires the same held-out sample")
        for first, last, field in [("m_pre", "m_post", "leakage"), ("lazy_m_pre", "lazy_m", "lazy_leakage")]:
            shift = np.subtract(record[first], record[last])
            np.testing.assert_allclose(shift[1:].mean() / shift[0], record[field], rtol=2e-7)
        if fresh:
            np.testing.assert_allclose(record["leakage"], record["leakage_on_kernel_subset"], atol=1e-6)
        metrics.update(measured_leak=record["leakage"], kernel_leak=record["lazy_leakage"],
                       domain_attention_pre=np.mean(record["attn_domain_pre"]),
                       domain_attention_post=np.mean(record["attn_domain_post"]))
    return metrics


def compare(source, fresh):
    originals = rerun.experiments(source)
    hashes = receipts(fresh, originals)
    require({str(p.relative_to(fresh)) for p in (fresh / "results").glob("*/*.json")} == set(originals),
            "Unexpected or missing result files")
    rows = []
    for name, old in originals.items():
        path = fresh / name
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == hashes[name], f"Receipt mismatch for {name}")
        new = json.loads(raw)
        require(finite_tree(new) and finite_tree(old), f"Nonfinite measurements in {name}")
        cfg = old["config"]
        for key, value in cfg.items():
            if key not in rerun.DERIVED:
                require(value == new["config"][key], f"Changed input {key} in {name}")
        family = Path(name).parent.name
        row = dict(path=name, family=family, gamma=cfg["gamma"], seed=cfg["seed"])
        row.update({k: cfg[k] for k in ("r", "pre_steps", "readout_only", "ft", "frac", "max_steps") if k in cfg})
        for label, record in [("archive", old), ("fresh", new)]:
            if family in {"tf_B", "tf3_B"}:
                metrics = grokking_metrics(record, label == "fresh")
            else:
                metrics = spillover_metrics(record, family == "icl", label == "fresh")
            for k, v in metrics.items():
                row[label + "_" + k] = v
        if family == "tf3_B":
            row["fresh_embedding_change_ipr"] = new["log"]["ipr_dE"][-1]
        if family in {"tf_B", "tf3_B"}:
            row.update(check_checkpoint(path.with_name(path.stem + "_weights.npz"), new, family == "tf3_B"))
        if family == "tf_B":
            old_path = source / name
            row.update(check_checkpoint(old_path.with_name(old_path.stem + "_weights.npz"), old, False, archived=True))
        rows.append(row)
    return rows


def plot(rows, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a,b,c) = plt.subplots(1, 3, figsize=(12.2, 3.85), constrained_layout=True)
    ink, orange = "#21658a", "#bd541d"
    for family, marker, color, label in [("tf_B", "o", ink, "Attention heads"), ("tf3_B", "s", orange, "Tiny transformer")]:
        rs = sorted((r for r in rows if r["family"] == family), key=lambda r: r["gamma"])
        x = [r["gamma"] for r in rs]
        a.plot(x, [100*r["archive_test_final"] for r in rs], ls="--", marker=marker, markerfacecolor="white", color=color)
        a.plot(x, [100*r["fresh_test_final"] for r in rs], marker=marker, color=color, label=label)
    a.axhline(90, linestyle=":", color="#555555", lw=1)
    a.set(xscale="log", xlabel="Richness γ", ylabel="Final held-out accuracy (%)", title="Grokking endpoints", ylim=(0, 100))
    a.legend(fontsize=8)
    for ro, marker, color, label in [(False, "o", ink, "All weights"), (True, "s", orange, "Readout only")]:
        rs = [r for r in rows if r["family"] == "tf_A" and r["readout_only"] == ro]
        b.scatter([r["archive_measured_leak"] for r in rs], [r["fresh_measured_leak"] for r in rs], marker=marker,
                  color=color, alpha=.8, label=label, zorder=3)
    lim = max(max(r["archive_measured_leak"], r["fresh_measured_leak"]) for r in rows if r["family"] == "tf_A") * 1.05
    b.plot([0,lim],[0,lim],ls=":",color="#555555")
    b.set(xlabel="Archived leakage", ylabel="Fresh leakage", title="Attention spillover", xlim=(0,lim), ylim=(0,lim))
    b.legend(fontsize=8)
    ns = [0,2,6,12]
    for g,color in [(.01,ink),(1,orange)]:
        r = next(r for r in rows if r["family"]=="icl" and r["ft"]=="disobey" and r["r"]==3 and r["gamma"]==g)
        c.plot(ns,[r[f"archive_measured_leak_n{n}"] for n in ns],"--o",mfc="white",color=color)
        c.plot(ns,[r[f"fresh_measured_leak_n{n}"] for n in ns],"-o",color=color,label=f"γ = {g:g}")
    c.set(xlabel="Aligned examples in context", ylabel="Relative leakage", title="In-context spillover at r = 3", xticks=ns)
    c.legend(fontsize=8)
    for ax in (a,b,c):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    fig.savefig(dest, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--fresh", type=Path, default=rerun.HERE)
    parser.add_argument("--out", type=Path, default=rerun.HERE)
    args = parser.parse_args()
    rows = compare(args.source, args.fresh)
    args.out.mkdir(parents=True, exist_ok=True)
    front = ["path", "family", "gamma", "seed", "r", "pre_steps", "readout_only", "ft", "frac", "max_steps"]
    fields = front + sorted(set().union(*(r.keys() for r in rows)) - set(front))
    with (args.out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.out / "comparison.png")
    print(f"Verified {len(rows)} paired records and all 10 endpoint checkpoints.")


if __name__ == "__main__":
    main()
