"""Rebuild the modulo-59 pair comparison from the four matched archived endpoints."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np


ARCHIVE = Path(__file__).resolve().parent
REPOSITORY = ARCHIVE.parents[1]
MODULUS = 59
TIMES = (10_000, 50_000)
RICHNESSES = (10, 20)
COLORS = ("#f5f2ea", "#d5dee2", "#28648f", "#b65227", "#57376e")
LABELS = ("Training pair", "Neither correct", "Only γ = 10", "Only γ = 20", "Both correct")


def endpoint_predictions(row, train, held):
    """Verify the seeded split, weights, and exact endpoint accuracy for both sets."""
    weights = REPOSITORY / row["checkpoint"]
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == row["checkpoint_sha256"]
    with np.load(weights, allow_pickle=False) as saved:
        raw = saved["record"].item().encode()
        assert hashlib.sha256(raw).hexdigest() == row["history_sha256"]
        data = json.loads(raw)
        config, log = data["config"], data["log"]
        assert config["finished"] and config["stop_reason"] == "time cutoff"
        assert (config["p"], config["frac"], config["seed"]) == (MODULUS, 0.3, 0)
        assert log["tau"][-1] == float(row["tau_end"])
        embedding = np.ascontiguousarray(saved["W"].T)
        readout = saved["A"]
        for pairs, split, field in ((train, "train", "tr"), (held, "held_out", "te")):
            digest = hashlib.sha256(pairs.astype("<u4").tobytes()).hexdigest()
            assert digest == row[split + "_indices_sha256"]
            a, b = divmod(pairs, MODULUS)
            hidden = embedding[a] + embedding[MODULUS + b]
            scores = (hidden * hidden) @ readout / (config["gamma"] * config["N"])
            predictions = scores.argmax(axis=1)
            assert ((a + b) % MODULUS == predictions).mean() == log["acc_" + field][-1]
            if field == "te":
                return predictions


def draw(held, target, predictions):
    outcome = 1 + (predictions[50_000, 10] == target).astype(int) + 2 * (predictions[50_000, 20] == target)
    grid = np.zeros(MODULUS ** 2, dtype=int)
    grid[held] = outcome
    counts = np.bincount(grid, minlength=5)
    fig = plt.figure(figsize=(10.7, 6.4), facecolor="white")
    fig.suptitle("Which addition problems did each model solve?", x=.07, y=.96,
                 ha="left", fontsize=20, fontweight="bold", color="#152e3b")
    fig.text(.07, .885, f"Modulo 59  ·  seed 0  ·  30% training  ·  τ = 50,000  ·  {len(held):,} held-out pairs",
             fontsize=11, color="#39525e")
    ax, bars = fig.subplots(1, 2, gridspec_kw={"width_ratios": (1.28, 1)})
    fig.subplots_adjust(left=.07, right=.96, top=.80, bottom=.21, wspace=.38)
    ax.imshow(grid.reshape(MODULUS, MODULUS), cmap=ListedColormap(COLORS), origin="lower",
              interpolation="nearest", vmin=-.5, vmax=4.5)
    ax.set(xlabel="Second addend b", ylabel="First addend a", xticks=(0,10,20,30,40,50,58),
           yticks=(0,10,20,30,40,50,58))
    ax.set_title("One square per ordered pair", loc="left", fontsize=12, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_color("#92a0a7")
    bars.set_title("Held-out pairs solved", loc="left", fontsize=12, fontweight="bold")
    for index, category in enumerate((4, 2, 3)):
        bars.barh(index, counts[category], color=COLORS[category], height=.48)
        bars.text(counts[category]+1.5, index, f"{counts[category]:,}", va="center", fontweight="bold")
    bars.set(yticks=(0,1,2), yticklabels=("Both", "Only γ = 10", "Only γ = 20"),
             xlim=(0,max(counts[2:])*1.20), ylim=(2.75,-.75), xlabel="Number of ordered pairs")
    bars.spines[["top", "left", "right"]].set_visible(False)
    bars.spines["bottom"].set_color("#92a0a7")
    bars.grid(axis="x", color="#e1e6e8")
    bars.tick_params(axis="y", length=0)
    bars.set_axisbelow(True)
    legend = [Patch(facecolor=color, edgecolor="#809097" if i < 2 else "none", label=label)
              for i, (color, label) in enumerate(zip(COLORS, LABELS, strict=True))]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5,.067), ncol=5, frameon=False, fontsize=10)
    fig.text(.07,.043,f"Both models missed {counts[1]:,} held-out pairs at this cutoff.",color="#39525e",fontsize=10)
    fig.savefig(ARCHIVE/"pair-overlap.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    order = np.random.default_rng(0).permutation(MODULUS ** 2)
    split = round(.30 * len(order))
    train, held = order[:split], order[split:]
    a, b = divmod(held, MODULUS)
    target = (a + b) % MODULUS
    predictions = {}
    with (ARCHIVE / "manifest.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            gamma = float(row["gamma"])
            time = float(row["tau_end"])
            if float(row["train_fraction"]) == .3 and gamma in RICHNESSES and time in TIMES:
                assert (time, gamma) not in predictions
                predictions[time, gamma] = endpoint_predictions(row, train, held)
    assert set(predictions) == {(time, gamma) for time in TIMES for gamma in RICHNESSES}
    columns = [(time, gamma) for time in TIMES for gamma in RICHNESSES]
    with (ARCHIVE / "pair-predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["a", "b", "target"] + [f"prediction_gamma{gamma}_tau{time}" for time, gamma in columns])
        for i in np.argsort(held):
            writer.writerow([a[i], b[i], target[i], *(predictions[key][i] for key in columns)])
    for time in TIMES:
        first = predictions[time, 10] == target
        second = predictions[time, 20] == target
        print(f"τ = {time:,}: neither, γ10 only, γ20 only, both =",
              np.bincount(first.astype(int) + 2 * second, minlength=4).tolist())
    for gamma in RICHNESSES:
        before, after = (predictions[time, gamma] for time in TIMES)
        print(f"γ = {gamma}: changed predicted class", np.sum(before != after),
              "gained a correct answer", np.sum((before != target) & (after == target)),
              "lost a correct answer", np.sum((before == target) & (after != target)))
    draw(held, target, predictions)


if __name__ == "__main__":
    main()
