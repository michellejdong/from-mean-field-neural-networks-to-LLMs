"""Replay the matched modulo-59 weights and compare held-out predictions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np


ARCHIVE = Path(__file__).resolve().parent
REPOSITORY = ARCHIVE.parents[1]
MODULUS = 59
TIMES = (10_000, 50_000)
LONG_RICHNESSES = (10, 20)
ORIGINAL_RICHNESSES = (10, 20, 50, 100)
COLORS = ("#f5f2ea", "#d5dee2", "#28648f", "#b65227", "#57376e")
LABELS = ("Training pair", "Neither correct", "Only γ = 10", "Only γ = 20", "Both correct")


def endpoint_predictions(row, train, held):
    """Verify the seeded split, weights, and exact endpoint accuracy for both sets."""
    weights = REPOSITORY / row["checkpoint"]
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == row["checkpoint_sha256"]
    with np.load(weights, allow_pickle=False) as saved:
        raw = saved["record"].item().encode()
        assert raw == (REPOSITORY / row["history"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row["history_sha256"]
        data = json.loads(raw)
        config, log = data["config"], data["log"]
        if row["release_status"] == "interim":
            assert not config["finished"] and row["stop_reason"] == "running checkpoint"
        else:
            assert config["finished"] and config["stop_reason"] == row["stop_reason"]
        assert (config["p"], config["frac"], config["seed"]) == (MODULUS, float(row["train_fraction"]), 0)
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


def draw_original_overlap(target, predictions):
    correct = np.stack([predictions[10_000, gamma] == target for gamma in ORIGINAL_RICHNESSES]).astype(int)
    shared = correct @ correct.T
    totals = np.diag(shared)
    assert np.all(totals > 0)
    fractions = shared / totals[:, None]
    fig, ax = plt.subplots(figsize=(7.25, 6.5), facecolor="white")
    fig.subplots_adjust(left=.22, bottom=.18, right=.91, top=.76)
    fig.suptitle("Do the models solve the same additions?", x=.07, y=.97,
                 ha="left", fontsize=18, fontweight="bold", color="#152e3b")
    fig.text(.07,.891, "Shared correct answers among 2,437 held-out pairs at τ = 10,000",
             fontsize=10.5, color="#39525e")
    fig.text(.07,.846, "Each cell gives the count, followed by its share of the row model’s correct answers.",
             fontsize=9.6, color="#39525e")
    ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    labels = [f"γ = {g}" for g in ORIGINAL_RICHNESSES]
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels,
           xlabel="Compared with this model", ylabel="Start with this model’s correct answers")
    ax.xaxis.labelpad = 10
    ax.yaxis.labelpad = 10
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=7)
    for i, j in np.ndindex(shared.shape):
        ink = "white" if fractions[i,j] >= .65 else "#102d40"
        ax.text(j,i-.105,f"{shared[i,j]:,}",ha="center",va="center",color=ink,fontsize=15,weight="bold")
        ax.text(j,i+.18,f"{fractions[i,j]:.1%}",ha="center",va="center",color=ink,fontsize=10)
    fig.text(.07,.048, "Modulo 59  ·  30% training  ·  seed 0  ·  all four models fit every training pair",
             fontsize=9.4,color="#39525e")
    fig.savefig(ARCHIVE / "original-pair-overlap.png",dpi=160,facecolor="white")
    plt.close(fig)
    return shared


def compare_continuation(original, observed):
    """Compare predictions at the two exact saved times on one seeded split."""
    assert observed["baseline_checkpoint_sha256"] == original["checkpoint_sha256"]
    assert observed["baseline_history_sha256"] == original["history_sha256"]
    assert (observed["train_fraction"], observed["gamma"]) == (original["train_fraction"], original["gamma"])
    order = np.random.default_rng(0).permutation(MODULUS**2)
    split = round(len(order) * float(observed["train_fraction"]))
    train, held = order[:split], order[split:]
    a, b = divmod(held, MODULUS)
    target = (a + b) % MODULUS
    before = endpoint_predictions(original, train, held)
    after = endpoint_predictions(observed, train, held)
    right_before, right_after = before == target, after == target
    gained = np.count_nonzero(~right_before & right_after)
    lost = np.count_nonzero(right_before & ~right_after)
    assert right_after.sum() - right_before.sum() == gained - lost
    return dict(train_fraction=observed["train_fraction"], gamma=observed["gamma"],
                held_out_pairs=len(held), original_tau=original["tau_end"], longer_tau=observed["tau_end"],
                longer_stop=observed["stop_reason"], original_correct=int(right_before.sum()),
                longer_correct=int(right_after.sum()), correct_at_both=np.count_nonzero(right_before & right_after),
                gained=gained, lost=lost, wrong_at_both=np.count_nonzero(~right_before & ~right_after),
                changed_between_wrong_labels=np.count_nonzero(~right_before & ~right_after & (before != after)),
                original_weights=original["checkpoint"], longer_weights=observed["checkpoint"])


def continuation_changes(rows):
    """Write only finished endpoint pairs to the full-study comparison table."""
    originals = {(r["train_fraction"], r["gamma"]): r for r in rows if r["stage"] == "original window"}
    changes = []
    for final in sorted(rows, key=lambda r: (float(r["train_fraction"]), float(r["gamma"]))):
        if final["stage"] == "continuation" and final["release_status"] == "finished":
            changes.append(compare_continuation(originals[final["train_fraction"], final["gamma"]], final))
    with (ARCHIVE / "longer-pair-changes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=changes[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(changes)
    for change in changes:
        print("Longer endpoint:", change["train_fraction"], change["gamma"], "gained", change["gained"], "lost", change["lost"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", nargs=2, type=float, metavar=("TRAIN_FRACTION", "GAMMA"),
                        help="Print one CSV row comparing the original and latest archived continuation weights.")
    args = parser.parse_args()
    with (ARCHIVE / "manifest.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    if args.compare:
        fraction, gamma = args.compare
        match = {r["stage"]: r for r in rows if float(r["train_fraction"]) == fraction and float(r["gamma"]) == gamma}
        if "continuation" not in match:
            parser.error("The archive has no continuation for that training fraction and richness.")
        observed = match["continuation"]
        comparison = compare_continuation(match["original window"], observed)
        row = {"release_status": observed["release_status"], **comparison}
        writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
        return
    order = np.random.default_rng(0).permutation(MODULUS ** 2)
    split = round(.30 * len(order))
    train, held = order[:split], order[split:]
    a, b = divmod(held, MODULUS)
    target = (a + b) % MODULUS
    # Preserve the column order used by the published tutorial lookup.
    columns = [(time, gamma) for time in TIMES for gamma in LONG_RICHNESSES]
    columns += [(10_000, gamma) for gamma in ORIGINAL_RICHNESSES if gamma not in LONG_RICHNESSES]
    predictions = {}
    for row in rows:
        gamma = float(row["gamma"])
        time = float(row["tau_end"])
        if float(row["train_fraction"]) == .3 and (time, gamma) in columns:
            assert (time, gamma) not in predictions and float(row["final_train_accuracy"]) == 1.0
            assert row["stop_reason"] == "time cutoff"
            predictions[time, gamma] = endpoint_predictions(row, train, held)
    assert set(predictions) == set(columns)
    endpoint_rows = {int(float(row["gamma"])): row for row in rows
                     if row["stage"] == "continuation" and float(row["train_fraction"]) == .3
                     and float(row["gamma"]) in (50, 100) and row["release_status"] == "finished"}
    assert set(endpoint_rows) == {50, 100}
    longer_predictions = {gamma: endpoint_predictions(endpoint_rows[gamma], train, held) for gamma in (50, 100)}
    with (ARCHIVE / "pair-predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["a", "b", "target"] + [f"prediction_gamma{gamma}_tau{time}" for time, gamma in columns]
                        + [f"prediction_gamma{gamma}_longer_endpoint" for gamma in longer_predictions])
        for i in np.argsort(held):
            writer.writerow([a[i], b[i], target[i], *(predictions[key][i] for key in columns),
                             *(result[i] for result in longer_predictions.values())])
    for time in TIMES:
        first = predictions[time, 10] == target
        second = predictions[time, 20] == target
        print(f"τ = {time:,}: neither, γ10 only, γ20 only, both =",
              np.bincount(first.astype(int) + 2 * second, minlength=4).tolist())
    for gamma in LONG_RICHNESSES:
        before, after = (predictions[time, gamma] for time in TIMES)
        print(f"γ = {gamma}: changed predicted class", np.sum(before != after),
              "gained a correct answer", np.sum((before != target) & (after == target)),
              "lost a correct answer", np.sum((before == target) & (after != target)))
    draw(held, target, predictions)
    continuation_changes(rows)
    shared = draw_original_overlap(target, predictions)
    print("Correct on both at τ = 10,000 by richness", ORIGINAL_RICHNESSES, shared.tolist())


if __name__ == "__main__":
    main()
