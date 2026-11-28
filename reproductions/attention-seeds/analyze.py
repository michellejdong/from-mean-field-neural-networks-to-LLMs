"""Validate saved checkpoints and compare the prespecified seed pairs and controls."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

from run import CORRECTED, ORIGINAL, digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "reproductions" / "transformers49"), str(ROOT / "scripts"), str(ROOT)]
from compare import check_checkpoint, grokking_metrics
from mfsafety.attention import MeanFieldAttention
from mfsafety.seq_tasks import modular_addition_seq


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def data_and_mask(seed):
    data = modular_addition_seq(23, 0.7, n_noise=0, seed=seed)

    def pairs(key):
        return data[key][:, :2, : data["V"]].argmax(-1)

    train = set(map(tuple, pairs("Xtr")))
    test = pairs("Xte")
    swap = np.array([(b, a) in train for a, b in test])
    return data, test, swap


def log_at(log, tau):
    times = np.array(log["tau"])
    if times[-1] < tau:
        return None, None
    i = np.argmin(abs(times - tau))
    return float(times[i]), float(log["acc_te"][i])


def checkpoint_predictions(path, cfg, data):
    model = MeanFieldAttention(
        data["D"],
        cfg["H"],
        cfg["p"],
        cfg["gamma"],
        d=cfg["d"],
        act="quad",
        qk_scale=cfg["qk_scale"],
        seed=cfg["seed"],
        dtype=np.float32,
    )
    with np.load(path, allow_pickle=False) as weights:
        model.set_params(weights)
    return model.forward(data["Xte"].astype(np.float32)).argmax(1)


def measure(label, path, weights, receipt=None, corrected=True):
    record = json.loads(path.read_bytes())
    c, log = record["config"], record["log"]
    seed, gamma = c["seed"], c["gamma"]
    data, pairs, swap = data_and_mask(seed)
    reference = {
        "p": 23,
        "frac": 0.7,
        "noise": 0,
        "H": 256,
        "d": 4,
        "qk_scale": 1.0,
        "eta0": 0.4,
        "eta_max": 1.0,
        "stop_factor": 3.0,
        "max_steps": 30000,
    }
    if any(c[key] != value for key, value in reference.items()):
        raise ValueError(f"Unexpected input settings in {path}")
    metrics = grokking_metrics(record, fresh=corrected)
    checks = check_checkpoint(weights, record, False, archived=not corrected)
    side = "fresh" if corrected else "archive"
    seen, novel = checks[side + "_correct_swapped"], checks[side + "_correct_unswapped"]
    if receipt:
        if receipt["seed"] != seed or receipt["gamma"] != gamma:
            raise ValueError(f"Input mismatch in {path}")
        if c["tau_max"] != (100 if receipt["prefix"] else 3000):
            raise ValueError(f"Unexpected time budget in {path}")
        if receipt["split_hash"] != digest({k: data[k] for k in ("Xtr", "ytr", "Xte", "yte")}):
            raise ValueError(f"Cannot reproduce split for {path}")
        if receipt["trainer"] != (CORRECTED if corrected else ORIGINAL):
            raise ValueError(f"Wrong training revision for {path}")
        if receipt["backend"]["num_threads"] != 1:
            raise ValueError(f"Unexpected thread count for {path}")
        if (
            receipt["requested_core"] != "native"
            and receipt["backend"]["architecture"].lower() != receipt["requested_core"].lower()
        ):
            raise ValueError(f"Unexpected numerical backend for {path}")
        for f in [path, weights]:
            if hashlib.sha256(f.read_bytes()).hexdigest() != receipt["files"][f.name]:
                raise ValueError(f"Invalid digest for {f}")
    row = dict(
        label=label,
        seed=seed,
        gamma=gamma,
        correct=seen + novel,
        n_test=len(pairs),
        accuracy=(seen + novel) / len(pairs),
        seen_correct=seen,
        seen_total=int(swap.sum()),
        unseen_correct=novel,
        unseen_total=int((~swap).sum()),
        accepted_steps=record["steps"],
        last_logged_tau=metrics["tau_last"],
        last_logged_accuracy=metrics["test_final"],
        peak_accuracy=metrics["test_peak"],
        train_t99=metrics["train_t99"],
        test_t90=metrics["test_t90"],
        final_logged_train_accuracy=metrics["train_final"],
        final_logged_ipr=metrics["fourier_ipr"],
        final_logged_operand_attention=metrics["operand_attention"],
        backend=None,
        attempts=None,
        restores=None,
    )
    for tau in (10, 40, 60, 90, 500):
        row[f"tau_near_{tau}"], row[f"accuracy_near_{tau}"] = log_at(log, tau)
    if receipt:
        row.update(
            backend=receipt["backend"]["architecture"],
            attempts=receipt["trace"]["attempts"],
            restores=len(receipt["trace"]["restores"]),
        )
    return row


def inventory(raw):
    paired = {"corrected-haswell-g2", "corrected-haswell-g4"}
    controls = {
        "original-haswell-g4",
        "corrected-sandybridge-g4",
        "original-sandybridge-g4",
        "corrected-native-g4-prefix",
        "original-native-g4-prefix",
    }
    expected = {f"seed-{s:02}/{k}" for s in range(17) for k in (paired | controls if s == 0 else paired)}
    observed = {str(f.parent.relative_to(raw)) for f in raw.glob("*/*/receipt.json")}
    if observed != expected:
        raise ValueError(f"Unexpected or missing fits: {observed ^ expected}")
    rows, traces, seed0_paths = [], {}, {}
    for name in sorted(expected):
        d = raw / name
        receipt = json.loads((d / "receipt.json").read_bytes())
        path = next(p for p in d.glob("tfB_*.json"))
        weights = path.with_name(path.stem + "_weights.npz")
        seed_part, label = name.split("/")
        if seed_part != f"seed-{receipt['seed']:02}" or label != (
            f"{'corrected' if receipt['trainer']==CORRECTED else 'original'}-{receipt['requested_core'].lower()}-g{receipt['gamma']}"
            + ("-prefix" if receipt["prefix"] else "")
        ):
            raise ValueError(f"Incorrect receipt label in {name}")
        row = measure(label, path, weights, receipt, corrected=label.startswith("corrected"))
        rows.append(row)
        traces[name] = receipt
        if row["seed"] == 0:
            seed0_paths[label] = (path, weights)
    for s in range(17):
        pair = [v for k, v in traces.items() if k.startswith(f"seed-{s:02}/")]
        for key in ("split_hash", "runner", "cpu", "numpy", "python", "platform", "workflow"):
            if len({v[key] for v in pair}) != 1:
                raise ValueError(f"Seed {s} differs on {key}")
        if len({v["trace"]["initial_weights"] for v in pair}) != 1:
            raise ValueError(f"Initial weights differ for seed {s}")
    return rows, traces, seed0_paths


def summarize(deltas):
    rng = np.random.default_rng(2026)
    d = np.asarray(deltas, float)
    means = rng.choice(d, (50000, len(d)), replace=True).mean(axis=1)
    wins, losses = int(sum(d > 0)), int(sum(d < 0))
    return dict(
        n=len(d),
        mean_pp=float(d.mean()),
        median_pp=float(np.median(d)),
        ci95_pp=np.quantile(means, [0.025, 0.975]).tolist(),
        wins=wins,
        ties=len(d) - wins - losses,
        losses=losses,
        sign_p=binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0,
    )


def pair_table(rows):
    paired = []
    for s in range(17):
        a, b = [
            next(r for r in rows if r["seed"] == s and r["label"] == f"corrected-haswell-g{g}")
            for g in [2, 4]
        ]
        if a["seen_total"] != b["seen_total"] or a["unseen_total"] != b["unseen_total"]:
            raise ValueError("Mismatched test subsets")
        paired.append(
            dict(
                seed=s,
                primary=s > 0,
                g2_accuracy=a["accuracy"],
                g4_accuracy=b["accuracy"],
                difference_pp=100 * (b["correct"] - a["correct"]) / a["n_test"],
                g2_correct=a["correct"],
                g4_correct=b["correct"],
                seen_total=a["seen_total"],
                g2_seen=a["seen_correct"],
                g4_seen=b["seen_correct"],
                unseen_total=a["unseen_total"],
                g2_unseen=a["unseen_correct"],
                g4_unseen=b["unseen_correct"],
                g2_tau500=a["tau_near_500"],
                g4_tau500=b["tau_near_500"],
                near500_difference_pp=(
                    100 * (b["accuracy_near_500"] - a["accuracy_near_500"])
                    if a["accuracy_near_500"] is not None and b["accuracy_near_500"] is not None
                    else None
                ),
            )
        )
    return paired


def prior_endpoints():
    paths = {}
    for name, root in [("archive", ROOT), ("pr6", ROOT / "reproductions/transformers49")]:
        for gamma in (2, 4):
            p = root / f"results/tf_B/tfB_p23_f0.7_n0_g{gamma}.0_H256_s0.json"
            paths[f"{name}-g{gamma}"] = (p, p.with_name(p.stem + "_weights.npz"))
    for rev in ("original", "corrected"):
        p = ROOT / f"reproductions/transformers49/early-control/{rev}.json"
        paths[f"mac-{rev}-g4-prefix"] = (p, p.with_name(rev + "_weights.npz"))
    return paths


def test_pairs(paths):
    data, pairs, swap = data_and_mask(0)
    records = [
        dict(a=int(a), b=int(b), target=int(y), reverse_in_training=bool(s))
        for (a, b), y, s in zip(pairs, data["yte"], swap)
    ]
    for label, (path, weights) in paths.items():
        preds = checkpoint_predictions(weights, json.loads(path.read_bytes())["config"], data)
        for r, val in zip(records, preds):
            r[label] = int(val)
    return records


def early_observations(paths):
    out = []
    for label, (path, _) in paths.items():
        if "-g4" not in label:
            continue
        log = json.loads(path.read_bytes())["log"]
        times = np.asarray(log["tau"])
        for target in (5, 10, 20, 40, 60, 90, 500):
            if target > times[-1]:
                continue
            i = int(np.argmin(abs(times - target)))
            out.append(
                dict(
                    label=label,
                    requested_tau=target,
                    logged_tau=times[i],
                    eta=log["eta"][i],
                    train_loss=log["loss"][i],
                    train_accuracy=log["acc_tr"][i],
                    test_accuracy=log["acc_te"][i],
                )
            )
    return out


def control_contrasts(paths, traces, rows, preds):
    pairs = [
        ("archive-g4", "pr6-g4"),
        ("archive-g4", "original-haswell-g4"),
        ("archive-g4", "original-sandybridge-g4"),
        ("pr6-g4", "corrected-haswell-g4"),
        ("pr6-g4", "corrected-sandybridge-g4"),
        ("original-haswell-g4", "corrected-haswell-g4"),
        ("original-sandybridge-g4", "corrected-sandybridge-g4"),
        ("original-haswell-g4", "original-sandybridge-g4"),
        ("corrected-haswell-g4", "corrected-sandybridge-g4"),
        ("original-native-g4-prefix", "corrected-native-g4-prefix"),
        ("mac-original-g4-prefix", "mac-corrected-g4-prefix"),
        ("mac-original-g4", "mac-corrected-g4"),
        ("archive-g4", "mac-original-g4"),
        ("pr6-g4", "mac-corrected-g4"),
    ]
    out = []
    for left, right in pairs:
        accuracy = {r["label"]: r["accuracy"] for r in rows if r["seed"] == 0}
        trace_a = traces.get("seed-00/" + left)
        trace_b = traces.get("seed-00/" + right)
        different = different_eta = None
        if trace_a and trace_b:
            a = {x["attempt"]: x for x in trace_a["trace"]["samples"]}
            b = {x["attempt"]: x for x in trace_b["trace"]["samples"]}
            shared = sorted(a.keys() & b.keys())
            different = next((i for i in shared if a[i]["weights"] != b[i]["weights"]), None)
            different_eta = next((i for i in shared if a[i]["eta"] != b[i]["eta"]), None)
        with np.load(paths[left][1], allow_pickle=False) as w1, np.load(
            paths[right][1], allow_pickle=False
        ) as w2:
            same = all(np.array_equal(w1[k], w2[k]) for k in w1.files)
        lost = sum(r[left] == r["target"] and r[right] != r["target"] for r in preds)
        gained = sum(r[right] == r["target"] and r[left] != r["target"] for r in preds)
        out.append(
            dict(
                left=left,
                right=right,
                left_accuracy=accuracy[left],
                right_accuracy=accuracy[right],
                difference_pp=100 * (gained - lost) / len(preds),
                lost=lost,
                gained=gained,
                changed_predictions=sum(r[left] != r[right] for r in preds),
                same_final_weights=same,
                first_sampled_different_weights=different,
                first_sampled_different_eta=different_eta,
            )
        )
    return out


def figure(pairs, rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(
        1, 2, figsize=(10, 4.35), gridspec_kw={"width_ratios": [1.45, 1]}, constrained_layout=True
    )
    new = pairs[1:]
    x = [r["seed"] for r in new]
    y = [r["difference_pp"] for r in new]
    a.axhline(0, color="#454a52", lw=1)
    a.vlines(x, 0, y, color="#8095a5", lw=1.4)
    a.scatter(x, y, c=["#126781" if d >= 0 else "#aa472b" for d in y], zorder=3)
    a.axhline(np.mean(y), ls="--", lw=1.3, color="#263445", label="Mean paired difference")
    a.set(
        xlabel="New paired seed",
        ylabel="γ = 4 minus γ = 2 (percentage points)",
        title="Held-out accuracy by seed",
        xticks=[1, 4, 8, 12, 16],
    )
    a.legend(fontsize=8, loc="best")
    for i, core in enumerate(["Haswell", "Sandybridge"]):
        vals = [
            100
            * next(
                r["accuracy"] for r in rows if r["seed"] == 0 and r["label"] == f"{rev}-{core.lower()}-g4"
            )
            for rev in ("original", "corrected")
        ]
        b.plot(
            [0, 1],
            vals,
            marker=("o", "s")[i],
            color=("#126781", "#aa472b")[i],
            label=core,
            linestyle=("-", "--")[i],
        )
    b.set(
        xticks=[0, 1],
        xticklabels=["Original trainer", "Corrected trainer"],
        xlim=(-0.18, 1.18),
        ylabel="Final held-out accuracy (%)",
        title="Seed 0 at γ = 4",
    )
    b.legend(fontsize=8)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    fig.savefig(out, dpi=165)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=HERE / "raw")
    p.add_argument("--mac", type=Path, default=HERE / "mac-controls")
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    rows, traces, paths = inventory(args.raw)
    for rev in ("original", "corrected"):
        d = args.mac / "seed-00" / f"{rev}-native-g4"
        path = next(d.glob("tfB_*.json"))
        weights = path.with_name(path.stem + "_weights.npz")
        receipt = json.loads((d / "receipt.json").read_bytes())
        label = f"mac-{rev}-g4"
        if (
            receipt["seed"] != 0
            or receipt["gamma"] != 4
            or receipt["prefix"]
            or receipt["requested_core"] != "native"
        ):
            raise ValueError(f"Unexpected supplementary control in {d}")
        reference = traces["seed-00/corrected-haswell-g4"]
        if (
            receipt["split_hash"] != reference["split_hash"]
            or receipt["trace"]["initial_weights"] != reference["trace"]["initial_weights"]
        ):
            raise ValueError("Supplementary controls do not match the seed-zero initialization and split")
        rows.append(measure(label, path, weights, receipt, corrected=rev == "corrected"))
        traces["seed-00/" + label] = receipt
        paths[label] = (path, weights)
    prior = prior_endpoints()
    for label, (path, weights) in prior.items():
        rows.append(
            measure(
                label, path, weights, corrected=label.startswith("pr6") or label.startswith("mac-corrected")
            )
        )
    pairs = pair_table(rows)
    primary = pairs[1:]
    summary = summarize([r["difference_pp"] for r in primary])
    matched = [r["near500_difference_pp"] for r in primary if r["near500_difference_pp"] is not None]
    summary["near_tau500"] = summarize(matched) if matched else None
    preds = test_pairs({**prior, **paths})
    old = np.array([r["archive-g4"] == r["target"] for r in preds])
    new = np.array([r["pr6-g4"] == r["target"] for r in preds])
    summary["archive_to_pr6"] = dict(
        lost=int(sum(old & ~new)),
        gained=int(sum(new & ~old)),
        changed_labels=sum(r["archive-g4"] != r["pr6-g4"] for r in preds),
        changed_seen_correctness=sum(
            x != y and r["reverse_in_training"] for x, y, r in zip(old.tolist(), new.tolist(), preds)
        ),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per-fit.csv", rows)
    write_csv(args.out / "paired-seeds.csv", pairs)
    write_csv(args.out / "seed0-predictions.csv", preds)
    write_csv(args.out / "seed0-early.csv", early_observations({**prior, **paths}))
    write_csv(args.out / "seed0-contrasts.csv", control_contrasts({**prior, **paths}, traces, rows, preds))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    figure(pairs, rows, args.out / "ranking.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
