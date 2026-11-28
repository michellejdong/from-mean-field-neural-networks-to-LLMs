"""Rescore the 64 matched checkpoints and compare the two OpenBLAS kernels."""

import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))
from analyze import measure, summarize, write_csv

SEEDS = range(1, 17)
KERNELS = ("Haswell", "Sandybridge")
GAMMAS = (2, 4)
RAW = {"Haswell": STUDY / "raw", "Sandybridge": HERE / "raw"}


def load_fit(seed, kernel, gamma):
    label = f"corrected-{kernel.lower()}-g{gamma}"
    folder = RAW[kernel] / f"seed-{seed:02}" / label
    receipt = json.loads((folder / "receipt.json").read_bytes())
    if (
        receipt["seed"] != seed
        or receipt["gamma"] != gamma
        or receipt["prefix"]
        or receipt["requested_core"] != kernel
        or receipt["backend"]["architecture"].lower() != kernel.lower()
    ):
        raise ValueError(f"Incorrect fit identity in {folder}")
    (path,) = folder.glob("tfB_*.json")
    weights = path.with_name(path.stem + "_weights.npz")
    row = measure(label, path, weights, receipt)
    if row["n_test"] != 159:
        raise ValueError(f"Unexpected held-out set size in {folder}")
    config = json.loads(path.read_bytes())["config"]
    return row, receipt, config


def collect():
    fits = {}
    for seed in SEEDS:
        common = None
        for kernel in KERNELS:
            for gamma in GAMMAS:
                row, receipt, config = load_fit(seed, kernel, gamma)
                # Only the architecture field should change in the recorded BLAS configuration.
                backend = {k: v for k, v in receipt["backend"].items() if k != "architecture"}
                comparable = (
                    receipt["trainer"], receipt["split_hash"], receipt["trace"]["initial_weights"],
                    receipt["machine"], receipt["python"], receipt["numpy"], backend,
                    {k: v for k, v in config.items() if k != "gamma"},
                )
                if common is None:
                    common = comparable
                elif comparable != common:
                    raise ValueError(f"Unmatched training inputs or library versions for seed {seed}")
                host = tuple(receipt[k] for k in ("workflow", "runner", "cpu", "platform"))
                if gamma == 2:
                    pair_host = host
                elif host != pair_host:
                    raise ValueError(f"The gamma pair ran on different hosts for {kernel}, seed {seed}")
                fits[seed, kernel, gamma] = dict(
                    seed=seed, kernel=kernel, gamma=gamma, correct=row["correct"], n_test=row["n_test"],
                    tau_near_500=row["tau_near_500"], accuracy_near_500=row["accuracy_near_500"],
                    steps=row["accepted_steps"], final_tau=row["last_logged_tau"],
                    cpu=receipt["cpu"], runner=receipt["runner"], workflow=receipt["workflow"],
                )
    return fits


def pair_results(fits, near500=False):
    rows = []
    for seed in SEEDS:
        paired = {"seed": seed}
        for kernel in KERNELS:
            for gamma in GAMMAS:
                fit = fits[seed, kernel, gamma]
                correct = fit["correct"]
                if near500:
                    accuracy = fit["accuracy_near_500"]
                    correct = None if accuracy is None else round(accuracy * fit["n_test"])
                paired[f"{kernel.lower()}_g{gamma}_correct"] = correct
        if None in paired.values():  # Compare the same available seeds on both kernels.
            continue
        n_test = fits[seed, "Haswell", 2]["n_test"]
        gaps = {}
        for kernel in KERNELS:
            core = kernel.lower()
            gaps[core] = paired[f"{core}_g4_correct"] - paired[f"{core}_g2_correct"]
            paired[f"{core}_gap_pp"] = 100 * gaps[core] / n_test
        paired["gap_change_pp"] = 100 * (gaps["sandybridge"] - gaps["haswell"]) / n_test
        rows.append(paired)
    return rows


def summarize_pairs(rows):
    if not rows:
        return {"n": 0}
    result = {"n": len(rows)}
    for kernel in KERNELS:
        core = kernel.lower()
        result[core] = summarize([r[f"{core}_gap_pp"] for r in rows])
        for gamma in GAMMAS:
            correct = [r[f"{core}_g{gamma}_correct"] for r in rows]
            result[core][f"g{gamma}_mean_accuracy_pct"] = float(100 * np.mean(correct) / 159)
    result["gap_change"] = summarize([r["gap_change_pp"] for r in rows])
    return result


def plot_gaps(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, ax = plt.subplots(figsize=(7.3, 5.8))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.11, top=0.86)
    fig.suptitle("Held-out accuracy gap by seed and kernel", y=0.98)
    seeds = [r["seed"] for r in rows]
    haswell = [r["haswell_gap_pp"] for r in rows]
    sandybridge = [r["sandybridge_gap_pp"] for r in rows]
    ax.axvline(0, color="#454a52", linewidth=1)
    ax.hlines(seeds, np.minimum(haswell, sandybridge), np.maximum(haswell, sandybridge),
              color="#a8b0b8", linewidth=1.5)
    ax.scatter(haswell, seeds, label="Haswell", marker="o", facecolors="white",
               edgecolors="#126781", linewidths=1.6, s=53, zorder=3)
    ax.scatter(sandybridge, seeds, label="Sandybridge", marker="D", color="#a74322", s=16, zorder=4)
    ax.set(yticks=seeds, ylabel="Seed", xlabel="γ = 4 minus γ = 2 held-out accuracy (percentage points)")
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="x", alpha=0.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=2, frameon=False)
    fig.savefig(HERE / "paired-gaps.png", dpi=165)
    plt.close(fig)


def main():
    fits = collect()
    rows = pair_results(fits)
    matched = pair_results(fits, near500=True)
    result = {"endpoint": summarize_pairs(rows), "near_tau500": summarize_pairs(matched)}
    write_csv(HERE / "per-fit.csv", list(fits.values()))
    write_csv(HERE / "paired-seeds.csv", rows)
    if matched:
        write_csv(HERE / "paired-seeds-near500.csv", matched)
    (HERE / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot_gaps(rows)


if __name__ == "__main__":
    main()
