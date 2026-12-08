"""Plot accepted updates for the four modulo-10 runs that reach the same time cutoff."""

import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARCHIVE = Path(__file__).resolve().parent
REPOSITORY = ARCHIVE.parents[2]
RICHNESS = (20, 50, 100, 1000)


def endpoints():
    with (ARCHIVE / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = {int(float(r["gamma"])):r for r in csv.DictReader(stream)
                if r["p"] == "10" and float(r["gamma"]) in RICHNESS}
    steps, losses = [], []
    assert set(rows) == set(RICHNESS) and len({r["held_out_indices_sha256"] for r in rows.values()}) == 1
    for gamma in RICHNESS:
        row = rows[gamma]
        history = (REPOSITORY / row["history"]).read_bytes()
        weights = REPOSITORY / row["checkpoint"]
        assert sha256(history).hexdigest() == row["history_sha256"]
        assert sha256(weights.read_bytes()).hexdigest() == row["checkpoint_sha256"]
        with np.load(weights, allow_pickle=False) as archive:
            assert archive["record"].item().encode() == history
        data = json.loads(history)
        cfg, log = data["config"], data["log"]
        assert cfg["finished"] and (cfg["seed"],cfg["p"],cfg["frac"],cfg["gamma"]) == (0,10,.4,gamma)
        assert log["tau"][-1] == float(row["tau_end"]) == 10_000
        assert (log["acc_tr"][-1],log["acc_te"][-1]) == (1.,0.)
        assert int(row["steps_end"]) == log["step"][-1]
        assert float(row["held_out_loss_at_saved_end"]) == log["loss_te"][-1]
        steps.append(log["step"][-1])
        losses.append(log["loss_te"][-1])
    return steps, losses


def main():
    steps, losses = endpoints()
    fig, ax = plt.subplots(figsize=(9.7,4.8), facecolor="white")
    fig.subplots_adjust(left=.15, right=.67, top=.72, bottom=.24)
    fig.suptitle("How many updates did τ = 10,000 take?", x=.055, y=.975, ha="left",
                 fontsize=18, weight="bold", color="#173443")
    fig.text(.055,.856,"Modulo 10  ·  seed 0  ·  each model finished with 40/40 training and 0/60 held-out sums correct",
             fontsize=10, color="#38525e")
    ax.set_xscale("log")
    ax.set_xlim(2.5e5, 4.5e8)
    ax.set_ylim(3.55, -.55)
    ax.set_yticks(range(len(RICHNESS)), [f"γ = {g:,}" for g in RICHNESS])
    ax.set_xticks([3e5,1e6,1e7,1e8], ["300k","1M","10M","100M"])
    ax.set_xlabel("Accepted updates (log scale)")
    ax.grid(axis="x", color="#dce5e8", linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", which="both", length=0, pad=7)
    ax.spines[["top","left","right"]].set_visible(False)
    ax.spines["bottom"].set_color("#a1aeb4")
    for y, (count, loss) in enumerate(zip(steps, losses, strict=True)):
        ax.hlines(y, 2.5e5, count, color="#bdd3dc", lw=2)
        ax.plot(count,y,"o",color="#266783", ms=8)
        ax.text(1.08,y,f"{count:,}",transform=ax.get_yaxis_transform(),va="center",fontsize=11)
        ax.text(1.40,y,f"{loss:.4f}",transform=ax.get_yaxis_transform(),va="center",fontsize=11)
    ax.text(1.08,1.035,"Accepted updates",transform=ax.transAxes,weight="bold",fontsize=9)
    ax.text(1.40,1.035,"Held-out loss",transform=ax.transAxes,weight="bold",fontsize=9)
    ratio = steps[-1] / steps[0]
    fig.text(.055,.055,f"At the same cutoff, γ = 1,000 used {ratio:,.1f} times as many accepted updates as γ = 20.",
             fontsize=10.5, color="#284855")
    fig.savefig(ARCHIVE / "modulo10-accepted-updates.png", dpi=160, facecolor="white")
    plt.close(fig)
    print("Accepted updates at the common cutoff:", dict(zip(RICHNESS,steps,strict=True)))


if __name__ == "__main__":
    main()
