"""Rebuild the held-out prediction table and figure for the clock-43 worked example.

Run in any directory with NumPy and Matplotlib. The manifest and native checkpoints
next to this script select the finished comparisons on their common seed-0 split.
"""
import csv
import hashlib
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT = Path(__file__).resolve().parent
LEVELS = (20, 50, 100, 1000)
OUTCOMES = ("Both correct", "Only higher γ correct", "Only γ = 20 correct", "Both incorrect")


def build():
    with (ROOT / "manifest.csv").open() as stream:
        sources = {int(float(row["gamma"])): row for row in csv.DictReader(stream)
                   if row["p"] == "43" and float(row["gamma"]) in LEVELS}
    if not {20, 50, 1000}.issubset(sources):
        return None
    p = 43
    order = np.random.default_rng(0).permutation(p * p)
    train_count = round(.4 * len(order))
    held = order[train_count:]
    display_order = np.argsort(held)
    native_a, native_b = divmod(held, p)
    a, b = native_a[display_order], native_b[display_order]
    correct = (a + b) % p
    digest = hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()
    levels = [g for g in LEVELS if g in sources]
    models, predictions = [], {}
    for g in levels:
        row = sources[g]
        assert row["split_sha256"] == digest and int(row["held_pairs"]) == len(held)
        weights = ROOT / "runs" / Path(row["weights_path"]).name
        assert hashlib.sha256(weights.read_bytes()).hexdigest() == row["weights_sha256"]
        with np.load(weights, allow_pickle=False) as checkpoint:
            w = np.ascontiguousarray(checkpoint["W"].T)
            x = w[native_a] + w[p + native_b]
            scores = ((x * x) @ checkpoint["A"]) / (g * w.shape[1])
            pred = scores.argmax(axis=1)[display_order]
        count = int(np.count_nonzero(pred == correct))
        assert count == int(row["final_held_correct"]), (g, count, row["final_held_correct"])
        predictions[g] = pred
        models.append(dict(gamma=g, end=float(row["end_tau"]), steps=int(row["accepted_updates"]),
                           correct=count, path=row["path"], weights=row["weights_path"]))
    columns = ["held_order", "a", "b", "sum_mod_43", *[f"prediction_g{g}" for g in levels]]
    examples = np.column_stack([a, b, correct, *[predictions[g] for g in levels]])
    with (ROOT / "clock43-heldout.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(np.column_stack([display_order, examples]).tolist())

    baseline = predictions[20] == correct
    changes = []
    for g in levels[1:]:
        other = predictions[g] == correct
        counts = [int(np.count_nonzero(mask)) for mask in
                  (baseline & other, ~baseline & other, baseline & ~other, ~baseline & ~other)]
        assert sum(counts) == len(held) and counts[1] - counts[2] == int(other.sum() - baseline.sum())
        changes.append(dict(gamma=g, counts=counts))

    fig, (bars, residues) = plt.subplots(2, 1, figsize=(10, 6),
        gridspec_kw={"height_ratios": [1, 1.25]}, layout="constrained")
    left = np.zeros(len(changes), dtype=int)
    colors = ["#23665f", "#93c9b9", "#dc9b69", "#685d6e"]
    for index, (label, color) in enumerate(zip(OUTCOMES, colors)):
        values = np.array([item["counts"][index] for item in changes])
        bars.barh(np.arange(len(changes)), values, left=left, color=color, height=.6, label=label)
        for i, width in enumerate(values):
            if width >= 75:
                bars.text(left[i] + width/2, i, str(width), ha="center", va="center",
                          color="white" if index in (0, 3) else "#182d2e", fontsize=9)
        left += values
    bars.set_yticks(np.arange(len(changes)), [f"20 vs. {item['gamma']:,}" for item in changes])
    bars.invert_yaxis()
    bars.set_xlim(0, len(held))
    bars.set_xlabel("Same 1,109 held-out ordered pairs")
    bars.set_title("A. Which model predicts a pair correctly?", loc="left", fontsize=11, fontweight="bold")
    bars.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, -.28), fontsize=9)
    bars.spines[["top", "right"]].set_visible(False)
    denominators = np.bincount(correct, minlength=p)
    assert np.all(denominators > 0)
    by_class = np.stack([np.bincount(correct[predictions[g] == correct], minlength=p) / denominators for g in levels])
    cmap = LinearSegmentedColormap.from_list("clock-accuracy", ["#f5e8c9", "#94c8b8", "#1b655f"])
    im = residues.imshow(by_class, cmap=cmap, interpolation="nearest", aspect="auto", vmin=0, vmax=1)
    residues.set_yticks(range(len(levels)), [f"γ = {g:,}" for g in levels])
    residues.set_xticks([0, 5, 10, 15, 20, 25, 30, 35, 40, 42])
    residues.set_xlabel("Correct sum (a + b) mod 43")
    residues.set_title("B. Accuracy among held-out pairs with each correct sum", loc="left", fontsize=11, fontweight="bold")
    bar = fig.colorbar(im, ax=residues, pad=.012, shrink=.95, ticks=[0,.5,1])
    bar.ax.set_yticklabels(["0%", "50%", "100%"])
    for spine in residues.spines.values():
        spine.set_visible(False)
    fig.suptitle("What changes on the same held-out additions at clock 43?", fontsize=15, fontweight="bold")
    fig.savefig(ROOT / "clock43-examples.png", dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    summary = dict(p=p, train=train_count, held=len(held), split_sha256=digest, models=models, changes=changes)
    if 100 in predictions:
        at50 = predictions[50] == correct
        at100 = predictions[100] == correct
        summary["comparison_50_100"] = dict(only50=int((at50 & ~at100).sum()),
                                            only100=int((~at50 & at100).sum()),
                                            both=int((at50 & at100).sum()),
                                            neither=int((~at50 & ~at100).sum()))
    (ROOT / "clock43-summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    return {**summary, "examples": examples.tolist()}


if __name__ == "__main__":
    result = build()
    if result:
        print(f"Rebuilt {result['held']:,} held-out predictions on each of {len(result['models'])} clock-43 models.")
