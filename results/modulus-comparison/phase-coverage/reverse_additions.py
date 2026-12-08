"""Rebuild the operand-order comparison from three final γ = 50 checkpoints.

Run this file with Python, NumPy, and Matplotlib from any working directory.
"""
import csv
import hashlib
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
CLOCKS = (41, 42, 43)
GROUPS = ("training", "held out", "same pair")


def score_clock(p, source):
    order = np.random.default_rng(0).permutation(p * p)
    split_hash = hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()
    if split_hash != source["split_sha256"]:
        raise ValueError(f"Clock {p} uses a different split")
    weights = ROOT / "runs" / Path(source["weights_path"]).name
    if hashlib.sha256(weights.read_bytes()).hexdigest() != source["weights_sha256"]:
        raise ValueError(f"Clock {p} has a different weight file")
    n = int(source["train_pairs"])
    train, held = order[:n], order[n:]
    assert n == round(.4 * p * p) and len(held) == int(source["held_pairs"])
    in_train = np.zeros(p*p, dtype=bool)
    in_train[train] = True
    predictions = np.empty(p*p, dtype=int)
    with np.load(weights, allow_pickle=False) as model:
        w = np.ascontiguousarray(model["W"].T)
        for split, expected in [(train, "final_train_correct"), (held, "final_held_correct")]:
            a, b = divmod(split, p)
            h = w[a] + w[p+b]
            scores = ((h*h) @ model["A"]) / (50 * w.shape[1])
            predictions[split] = scores.argmax(axis=1)
            assert np.count_nonzero(predictions[split] == (a+b) % p) == int(source[expected])

    counts = {label: [0, 0] for label in GROUPS}  # correct, total ordered pairs
    unordered = [0, 0, 0]  # neither, one, or both directions correct
    data = []
    for index in sorted(held.tolist()):
        a, b = divmod(index, p)
        reverse = b*p+a
        group = "same pair" if a == b else "training" if in_train[reverse] else "held out"
        target = (a+b) % p
        pred, swapped = int(predictions[index]), int(predictions[reverse])
        counts[group][0] += int(pred == target)
        counts[group][1] += 1
        if group == "held out" and a < b:
            unordered[int(pred == target) + int(swapped == target)] += 1
        data.append([p, a, b, target, pred, group, swapped])
    assert sum(v[1] for v in counts.values()) == len(held)
    assert 2*sum(unordered) == counts["held out"][1]
    assert 2*unordered[2]+unordered[1] == counts["held out"][0]
    summary = dict(p=p, train=n, held=len(held), groups=counts, unordered=unordered,
                   tau=float(source["end_tau"]), updates=int(source["accepted_updates"]),
                   weights=source["weights_path"], weights_sha256=source["weights_sha256"], split_sha256=split_hash)
    return summary, data


def plot(models):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.16, 1]})
    positions = np.arange(len(models))
    labels = ("Reversed order in training", "Both orders held out", "Equal operands held out")
    for i, (group, label, color, marker) in enumerate(zip(GROUPS, labels, ("#225c70", "#a24d26", "#706080"), ("o", "s", "^"))):
        percent = [100 * m["groups"][group][0] / m["groups"][group][1] for m in models]
        left.scatter(positions + (i-1)*.16, percent, label=label, color=color, marker=marker, s=57, zorder=3)
    left.set(xticks=positions, xticklabels=[f"Clock {m['p']}" for m in models], xlim=(-.42, 2.42),
             ylim=(0, 105), ylabel="Correct held-out ordered sums (%)")
    left.set_title("A. Where did the reversed order appear?", loc="left", fontsize=11, fontweight="bold")
    left.legend(loc="lower left", frameon=False, fontsize=9)
    left.grid(axis="y", alpha=.2)

    baseline = np.zeros(len(models))
    totals = np.array([sum(m["unordered"]) for m in models])
    for index, label, color in [(2, "Both correct", "#23665f"), (1, "One correct", "#d99e62"), (0, "Neither correct", "#685d6e")]:
        values = np.array([m["unordered"][index] for m in models])
        widths = 100 * values / totals
        right.barh(positions, widths, left=baseline, height=.52, color=color, label=label)
        for y, width in enumerate(widths):
            if width >= 4:
                right.text(baseline[y]+width/2, y, str(values[y]), ha="center", va="center",
                           color="#262118" if index == 1 else "white", fontsize=9)
        baseline += widths
    right.invert_yaxis()
    right.set(yticks=positions, yticklabels=[f"Clock {m['p']}\n{total} pairs" for m, total in zip(models, totals)],
              xlim=(0,100), xlabel="Share of unordered pairs (%)")
    right.set_title("B. When both orders were held out", loc="left", fontsize=11, fontweight="bold")
    right.legend(loc="upper center", bbox_to_anchor=(.5,-.18), frameon=False, ncols=3, fontsize=8)
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("Does reversing an addition change the prediction at γ = 50?", fontsize=15, fontweight="bold")
    fig.savefig(ROOT / "clock-reversed-additions.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    with (ROOT / "manifest.csv").open() as stream:
        sources = {int(r["p"]): r for r in csv.DictReader(stream) if float(r["gamma"]) == 50 and int(r["p"]) in CLOCKS}
    models, records = [], []
    for p in CLOCKS:
        summary, rows = score_clock(p, sources[p])
        models.append(summary)
        records.extend(rows)
    filename = ROOT / "clock-reversed-additions.csv"
    with filename.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["p", "a", "b", "target", "prediction", "reversed_order_split", "reversed_order_prediction"])
        writer.writerows(records)
    result = dict(gamma=50, seed=0, models=models, csv_sha256=hashlib.sha256(filename.read_bytes()).hexdigest())
    (ROOT / "clock-reversed-additions.json").write_text(json.dumps(result, indent=2)+"\n")
    plot(models)
    print(f"Rebuilt {len(records):,} held-out predictions at richness 50 on clocks 41, 42, and 43.")


if __name__ == "__main__":
    main()
