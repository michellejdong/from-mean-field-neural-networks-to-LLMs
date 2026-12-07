"""Replay two fully trained clock-75 models and score them at identical updates.

Use the trainer revision and the measurement patch linked in the study README.
The two original histories and their final weights are in the adjacent runs directory.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

UPDATES = (12000, 25001)


def replay(native, records, gamma):
    import numpy as np
    from mfsafety.metrics import fourier_ipr
    from mfsafety.tasks import modular_addition

    name = f"grok_p75_f0.4_g{gamma}_wd0.0_N512_s0_long"
    source = json.loads((records / (name+".json")).read_bytes())
    cfg, history = source["config"], source["log"]
    assert (cfg["p"], cfg["frac"], cfg["gamma"], cfg["N"], cfg["seed"], cfg["wd"]) == (75, .4, gamma, 512, 0, 0)
    assert cfg["finished"] and not source["rollback_events"]
    split = modular_addition(75, .4, seed=0)
    accepted = 0
    elapsed = 0.
    rows = []
    native_step = native.step
    def measure_step(model, data, eta, wd):
        nonlocal accepted, elapsed
        loss = native_step(model, data, eta, wd)
        accepted += 1
        elapsed += eta
        if accepted in UPDATES:
            row = dict(gamma=gamma, update=accepted, tau=elapsed)
            for which, label in (("tr","train"), ("te","held")):
                scores = model.forward(split["X"+which])
                labels = split["c"+which]
                row[label+"_correct"] = int(np.count_nonzero(scores.argmax(axis=1) == labels))
                row[label+"_total"] = len(labels)
                row[label+"_loss"] = .5 * float(np.mean(np.sum((scores - split["Y"+which])**2, axis=1)))
            row["ipr"] = fourier_ipr(model.W, 75)
            row["in_original_history"] = int(accepted in history["step"])
            if row["in_original_history"]:
                idx = history["step"].index(accepted)
                for label, which in (("train", "tr"), ("held", "te")):
                    assert round(history["acc_"+which][idx] * row[label+"_total"]) == row[label+"_correct"]
                    assert math.isclose(history["loss_"+which][idx], row[label+"_loss"], rel_tol=3e-5, abs_tol=2e-7)
                assert math.isclose(history["tau"][idx], elapsed, rel_tol=1e-10)
                assert math.isclose(history["ipr"][idx], row["ipr"], rel_tol=3e-5, abs_tol=2e-7)
            rows.append(row)
        return loss

    with tempfile.TemporaryDirectory() as directory, patch.object(native, "step", measure_step):
        out = native.run(p=75, frac=.4, gamma=gamma, seed=0, N=512, wd=0., tau_max=10000.,
                         stop_factor=3., stop_when_saturated=False, save_every_s=float("inf"), quiet=True, outdir=directory)
        repeated = json.loads(Path(out).read_bytes())
        assert not repeated["rollback_events"] and repeated["config"]["stop_reason"] == cfg["stop_reason"]
        assert accepted == history["step"][-1] == repeated["log"]["step"][-1]
        assert repeated["config"]["stop_90_tau"] == cfg["stop_90_tau"]
        assert elapsed == history["tau"][-1]
        with np.load(Path(directory)/(name+"_weights.npz"), allow_pickle=False) as fresh, np.load(records/(name+"_weights.npz"), allow_pickle=False) as original:
            for key in ("W","A"):
                np.testing.assert_array_equal(fresh[key], original[key])
    assert [r["update"] for r in rows] == list(UPDATES)
    return rows


def plot_clock75(records, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (out/"clock75-matched-updates.csv").open() as stream:
        exact=list(csv.DictReader(stream))
    fig, (main_ax, zoom) = plt.subplots(1, 2, figsize=(10.6, 3.95), sharex=True, layout="constrained",
                                       gridspec_kw={"width_ratios": [1.55, 1]})
    for gamma, color in ((.4,"#90501f"),(1.25,"#176d72")):
        name=f"grok_p75_f0.4_g{gamma}_wd0.0_N512_s0_long.json"
        log=json.loads((records/name).read_bytes())["log"]
        axes=(main_ax,zoom) if gamma==.4 else (main_ax,)
        for ax in axes:
            ax.plot(log["step"],[100*a for a in log["acc_te"]],color=color,lw=1.8,label=f"γ = {gamma:g}")
            for r in exact:
                if float(r["gamma"])!=gamma:continue
                count,total=int(r["held_correct"]),int(r["held_total"])
                ax.scatter(int(r["update"]),100*count/total,facecolor="white",edgecolor=color,s=43,lw=1.5,zorder=3)
                if ax is zoom:
                    left_mark = int(r["update"]) == UPDATES[0]
                    ax.annotate(f"{count}/{total:,}", (int(r["update"]),100*count/total),
                                xytext=(5,-13) if left_mark else (-4,8),textcoords="offset points",
                                ha="left" if left_mark else "right",fontsize=8,color=color)
    main_ax.axhline(90,color="#72777a",linestyle=":",lw=1)
    main_ax.text(450,91,"90%",va="bottom",fontsize=8,color="#596066")
    for ax in (main_ax,zoom):
        for step in UPDATES:ax.axvline(step,color="#c5cacc",lw=.8,ls="--",zorder=0)
        ax.set(xlim=(-500,26250),xticks=[0,12000,25001],xticklabels=["0","12,000","25,001"],xlabel="Accepted updates")
        ax.grid(axis="y",alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
    main_ax.set(ylim=(-3,104),yticks=[0,25,50,75,100],ylabel="Held-out accuracy (%)")
    main_ax.set_title("A. Both models on the same 3,375 unseen sums",loc="left",fontsize=10,fontweight="bold")
    main_ax.legend(frameon=False,loc="center right")
    zoom.set(ylim=(-.1,3.4),yticks=[0,1,2,3],ylabel="Held-out accuracy (%)")
    zoom.set_title("B. Lower-richness run, enlarged",loc="left",fontsize=10,fontweight="bold")
    fig.suptitle("Clock 75 at matched training updates",fontsize=15,fontweight="bold")
    fig.savefig(out/"clock75-matched-updates.png",dpi=150,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer-root", type=Path, required=True)
    parser.add_argument("--records", type=Path, default=Path(__file__).resolve().parent/"runs")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    trainer=args.trainer_root.resolve()
    sys.path[:0]=[str(trainer/"scripts"), str(trainer)]
    import run_grokking_long as native
    rows=[]
    for gamma in (.4,1.25):
        rows.extend(replay(native,args.records.resolve(),gamma))
        print(f"Reproduced the original terminal weights at richness {gamma}.",flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"clock75-matched-updates.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot_clock75(args.records,args.out)


if __name__ == "__main__":
    main()
