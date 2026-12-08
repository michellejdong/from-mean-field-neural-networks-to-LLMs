"""Rebuild the held-out predictions and clock-error counts from the published weights."""

import csv
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from typing import NamedTuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np


ARCHIVE = Path(__file__).resolve().parent
REPOSITORY = ARCHIVE.parents[3]
MODULUS = 10


class Prediction(NamedTuple):
    seed: int
    stage: str
    a: int
    b: int
    true_sum: int
    predicted_sum: int
    error_offset: int


def replay_endpoint(repository, row):
    seed = int(row["seed"])
    history = (repository / row["history"]).read_bytes()
    weights = repository / row["checkpoint"]
    assert sha256(history).hexdigest() == row["history_sha256"]
    assert sha256(weights.read_bytes()).hexdigest() == row["checkpoint_sha256"]
    record = json.loads(history)
    config, log = record["config"], record["log"]
    assert (config["p"], config["frac"], config["gamma"], config["seed"]) == (MODULUS, .4, 20, seed)
    assert config["finished"] and log["tau"][-1] == float(row["tau_end"])

    order = np.random.default_rng(seed).permutation(MODULUS**2)
    train, held = np.split(order, [round(config["frac"] * len(order))])
    for indices, field in ((train, "train_indices_sha256"), (held, "held_indices_sha256")):
        assert sha256(indices.astype("<u4").tobytes()).hexdigest() == row[field]
    with np.load(weights, allow_pickle=False) as saved:
        assert saved["record"].item().encode() == history
        embedding = np.ascontiguousarray(saved["W"].T)
        readout = saved["A"]
    def predict(indices, field):
        a, b = divmod(indices, MODULUS)
        target = (a + b) % MODULUS
        hidden = embedding[a] + embedding[MODULUS + b]
        scores = (hidden * hidden) @ readout / (config["gamma"] * config["N"])
        predictions = scores.argmax(axis=1)
        assert (predictions == target).mean() == log["acc_" + field][-1]
        residual = scores.copy()
        residual[np.arange(len(indices)), target] -= 1
        loss = .5 * float(np.mean(np.sum(residual ** 2, axis=1)))
        assert np.isclose(loss, log["loss_" + field][-1], rtol=2e-6, atol=1e-10)
        return a, b, target, predictions

    predict(train, "tr")
    a, b, target, predictions = predict(held, "te")
    offsets = (predictions - target) % MODULUS
    counts = np.bincount(offsets, minlength=MODULUS)
    assert counts[0] == int(row["final_held_correct"]) and counts.sum() == len(held) == 60
    order = np.argsort(held)
    pairs = [Prediction(seed, row["stage"], a[i], b[i], target[i], predictions[i], offsets[i]) for i in order]
    # The score differences can be smaller than the rounding error of a float32 matrix product.
    inputs = embedding.astype(np.float64)
    output = readout.astype(np.float64)
    hidden = (inputs[a[order]] + inputs[MODULUS + b[order]]) ** 2
    precise = np.array([[fsum(neurons * column) for column in output.T] for neurons in hidden])
    precise /= config["gamma"] * config["N"]
    return pairs, counts, log, precise


def draw_offsets(archive, endpoints, counts):
    rows = len(endpoints)
    fig, ax = plt.subplots(figsize=(9.2, 2.4 + .47 * rows), layout="constrained")
    fig.suptitle("How far around the clock did each prediction land?", x=.02, ha="left",
                 fontsize=17, fontweight="bold", color="#1b3441")
    ax.set_title("Each row counts all 60 held-out sums. Offset 0 is a correct prediction.",
                 loc="left", fontsize=10.5, pad=15)
    image = ax.imshow(counts, cmap="Blues", aspect="auto", interpolation="nearest", vmin=0)
    ax.set(xticks=range(MODULUS), yticks=range(rows),
           yticklabels=[f"Seed {r['seed']} · {r['stage']}" for r in endpoints],
           xlabel="Clock offset  (predicted sum − true sum) mod 10")
    ax.tick_params(length=0, pad=6)
    ax.axvline(.5, color="#4e6572", linewidth=1.3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, j in np.ndindex(counts.shape):
        value = counts[i, j]
        ax.text(j, i, str(value), ha="center", va="center", fontsize=11,
                color="white" if image.norm(value) > .62 else "#152e3b")
    fig.savefig(archive / "error-offsets.png", facecolor="white", dpi=160)
    plt.close(fig)


def draw_trajectories(archive, histories):
    seeds = sorted({seed for seed, stage in histories})
    fig, axes = plt.subplots(2, len(seeds), figsize=(max(5, 3.95 * len(seeds)), 6.3),
                             sharex=True, sharey="row", squeeze=False)
    fig.subplots_adjust(left=.09, right=.975, top=.785, bottom=.20, hspace=.19, wspace=.12)
    fig.suptitle("Does more training help on a 10-position clock?", x=.09, y=.97,
                 ha="left", weight="bold", fontsize=17, color="#193746")
    fig.text(.09, .888, "40 training pairs and 60 held-out pairs per seed  ·  γ = 20  ·  width 512",
             fontsize=10.5, color="#395461")
    held_color, train_color, guide = "#1c6687", "#a94e22", "#687780"
    for column, seed in enumerate(seeds):
        accuracy, loss = axes[:, column]
        log = histories.get((seed, "long"), histories[seed, "original"])
        time = log["tau"]
        accuracy.set_title(f"Seed {seed}", loc="left", fontsize=12, weight="bold")
        accuracy.plot(time, log["acc_tr"], color=train_color, linestyle=":", linewidth=1.6)
        accuracy.plot(time, log["acc_te"], color=held_color, linewidth=1.8)
        loss.plot(time, log["loss_te"], color=held_color, linewidth=1.8)
        for ax, field in ((accuracy, "acc_te"), (loss, "loss_te")):
            ax.set_xscale("symlog", linthresh=10)
            ax.set_xlim(0, 57_000)
            ax.plot(time[-1], log[field][-1], "o", ms=4, color=held_color)
            ax.axvline(10_000, color=guide, linestyle="--", linewidth=.9, zorder=0)
            ax.grid(axis="y", color="#e1e8eb")
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        accuracy.set_ylim(-.04, 1.05)
        accuracy.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        loss.set_xticks([0, 10, 100, 1_000, 10_000, 50_000])
        loss.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:g}k" if x >= 1000 else f"{x:g}"))
        loss.set_xlabel("Function time τ")
    axes[0, 0].set_ylabel("Accuracy")
    axes[1, 0].set_ylabel("Held-out score loss")
    legend = [Line2D([], [], c=held_color, label="Held-out pairs"),
              Line2D([], [], c=train_color, ls=":", label="Training pairs"),
              Line2D([], [], c=guide, ls="--", label="Original cutoff at τ = 10,000")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .042), ncol=3,
               frameon=False, fontsize=9)
    fig.savefig(archive / "longer-seeds.png", dpi=160, facecolor="white")
    plt.close(fig)


def endpoint_changes(archive, repository, endpoints, pairs, scores):
    names = ["seed", "held_out_pairs", "original_correct", "longer_correct", "gained", "lost",
             "changed_wrong", "original_tau", "longer_tau", "stored_parameters", "changed_parameters",
             "held_scores", "changed_held_scores_fsum", "max_abs_held_score_change_fsum",
             "original_winners_matching_fsum", "longer_winners_matching_fsum"]
    with (archive / "pair-changes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        by_stage = {(int(row["seed"]),row["stage"]): row for row in endpoints}
        for (seed, stage), longer in by_stage.items():
            if stage != "long":
                continue
            original = by_stage[seed, "original"]
            assert original["held_indices_sha256"] == longer["held_indices_sha256"]
            before = [p for p in pairs if (p.seed, p.stage) == (seed, "original")]
            after = [p for p in pairs if (p.seed, p.stage) == (seed, "long")]
            assert len(before) == len(after) == 60
            assert [(p.a,p.b,p.true_sum) for p in before] == [(p.a,p.b,p.true_sum) for p in after]
            target = np.array([p.true_sum for p in before])
            first_labels = np.array([p.predicted_sum for p in before])
            last_labels = np.array([p.predicted_sum for p in after])
            correct_before, correct_after = first_labels == target, last_labels == target
            gained = np.count_nonzero(~correct_before & correct_after)
            lost = np.count_nonzero(correct_before & ~correct_after)
            assert int(longer["final_held_correct"]) - int(original["final_held_correct"]) == gained - lost
            first_scores, last_scores = scores[seed, "original"], scores[seed, "long"]
            difference = last_scores - first_scores
            assert difference.shape == (len(before), MODULUS)
            with np.load(repository / original["checkpoint"], allow_pickle=False) as left, np.load(repository / longer["checkpoint"], allow_pickle=False) as right:
                total_weights = sum(left[name].size for name in ("W", "A"))
                changed_weights = sum(np.count_nonzero(left[name] != right[name]) for name in ("W", "A"))
            writer.writerow(dict(seed=seed, held_out_pairs=len(before), original_correct=original["final_held_correct"],
                                 longer_correct=longer["final_held_correct"], gained=gained, lost=lost,
                                 changed_wrong=np.count_nonzero(~correct_before & ~correct_after & (first_labels != last_labels)),
                                 original_tau=original["tau_end"], longer_tau=longer["tau_end"],
                                 stored_parameters=total_weights, changed_parameters=changed_weights,
                                 held_scores=difference.size, changed_held_scores_fsum=np.count_nonzero(difference),
                                 max_abs_held_score_change_fsum=float(np.max(np.abs(difference))),
                                 original_winners_matching_fsum=np.count_nonzero(first_scores.argmax(axis=1)==first_labels),
                                 longer_winners_matching_fsum=np.count_nonzero(last_scores.argmax(axis=1)==last_labels)))


def rebuild(archive=ARCHIVE, repository=REPOSITORY):
    with (archive / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        endpoints = list(csv.DictReader(stream))
    pairs, counts, histories, scores = [], [], {}, {}
    for row in endpoints:
        examples, offsets, log, precise = replay_endpoint(repository, row)
        case = (int(row["seed"]), row["stage"])
        assert case not in histories
        histories[case] = log
        scores[case] = precise
        pairs.extend(examples)
        counts.append(offsets)
    with (archive / "held-out-predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(Prediction._fields)
        writer.writerows(pairs)
    with (archive / "error-offsets.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", "stage", *[f"offset_{i}" for i in range(MODULUS)]])
        for row, offsets in zip(endpoints, counts, strict=True):
            writer.writerow([row["seed"], row["stage"], *offsets])
    draw_offsets(archive, endpoints, np.stack(counts))
    draw_trajectories(archive, histories)
    endpoint_changes(archive, repository, endpoints, pairs, scores)
    return pairs


if __name__ == "__main__":
    rows = rebuild()
    print(f"Rebuilt {len(rows)} held-out predictions, the endpoint comparisons, and both figures.")
