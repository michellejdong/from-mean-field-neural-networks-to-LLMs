"""Recompute changes in predictions, score vectors, and margins on one fixed held-out split."""
import argparse
import csv
from hashlib import sha256
import json
from math import fsum
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

ARCHIVE = Path(__file__).resolve().parent
MODULUS = 59
GAMMAS = (50, 100)


def checkpoint_scores(row, repository, train, held):
    raw = (repository / row["history"]).read_bytes()
    weight_path = repository / row["checkpoint"]
    assert sha256(raw).hexdigest() == row["history_sha256"]
    assert sha256(weight_path.read_bytes()).hexdigest() == row["checkpoint_sha256"]
    record = json.loads(raw)
    cfg, log = record["config"], record["log"]
    gamma = int(row["gamma"])
    assert (cfg["p"], cfg["frac"], cfg["N"], cfg["wd"], cfg["seed"], cfg["gamma"]) == (59, .3, 512, 0, 0, gamma)
    assert float(row["tau"]) == log["tau"][-1] and int(row["accepted_updates"]) == log["step"][-1]
    assert (row["kind"] != "intermediate") == bool(cfg["finished"])
    with np.load(weight_path, allow_pickle=False) as weights:
        assert weights["record"].item().encode() == raw
        embedding = np.ascontiguousarray(weights["W"].T)
        readout = weights["A"]
        for pairs, part in ((train, "tr"), (held, "te")):
            a, b = divmod(pairs, MODULUS)
            target = (a + b) % MODULUS
            hidden = embedding[a] + embedding[MODULUS + b]
            scores = (hidden * hidden) @ readout / (gamma * cfg["N"])
            assert np.isfinite(scores).all()
            predicted = scores.argmax(axis=1)
            assert np.mean(predicted == target) == log["acc_" + part][-1]
            errors = scores.copy()
            errors[np.arange(len(pairs)),target] -= 1
            loss = .5 * float(np.mean(np.sum(errors ** 2, axis=1)))
            assert np.isclose(loss, log["loss_" + part][-1], rtol=2e-6, atol=1e-10)
    return record, scores.astype(np.float64), predicted


def focus_pair(row, repository, scores, held):
    index, = np.flatnonzero(held == 36 * MODULUS + 28)
    observed = scores[index]
    with np.load(repository / row["checkpoint"], allow_pickle=False) as weights:
        embedding = weights["W"].T.astype(np.float64)
        readout = weights["A"].astype(np.float64)
        hidden = (embedding[36] + embedding[MODULUS + 28]) ** 2
        normalization = int(row["gamma"]) * len(hidden)
        precise = np.array([fsum(hidden * readout[:, k]) / normalization for k in range(MODULUS)])
    ranks = np.argsort(-observed, kind="stable")
    precise_ranks = np.argsort(-precise, kind="stable")
    return dict(tau=float(row["tau"]),accepted_updates=int(row["accepted_updates"]),kind=row["kind"],
                a=36,b=28,true_sum=5,predicted=int(ranks[0]),runner_up=int(ranks[1]),
                score_2=observed[2],score_47=observed[47],score_2_minus_47=observed[2]-observed[47],
                fsum_predicted=int(precise_ranks[0]),fsum_runner_up=int(precise_ranks[1]),fsum_score_2=precise[2],
                fsum_score_47=precise[47],fsum_score_2_minus_47=precise[2]-precise[47])


def plot_focus(data, path):
    fig, ax = plt.subplots(figsize=(9.0,4.2))
    fig.subplots_adjust(left=.12,right=.95,bottom=.24,top=.74)
    fig.suptitle("A changed answer with the same accuracy",x=.055,y=.975,ha="left",fontsize=18,
                 fontweight="bold",color="#162f39")
    fig.text(.055,.845,"(36 + 28) mod 59 = 5  ·  richness γ = 100  ·  the model’s scores for residues 2 and 47",
             fontsize=10,color="#36535d")
    times=[r["tau"] for r in data]
    scale=1_000_000
    gaps=[r["score_2_minus_47"]*scale for r in data]
    precise=[r["fsum_score_2_minus_47"]*scale for r in data]
    ax.axhline(0,color="#354a52",lw=1.25)
    ax.plot(times,gaps,marker="o",markersize=5,color="#955326",lw=1.5,label="Training-precision replay")
    ax.scatter(times,precise,marker="x",s=36,color="#223f51",lw=1.3,label="Higher-precision sum",zorder=3)
    ax.set(xlabel="Function time τ",ylabel="Score for 2 − score for 47\n(millionths)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x/1000:g}k"))
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",color="#dce2de",lw=.7)
    ax.legend(frameon=False,fontsize=8.8,loc="best")
    fig.text(.055,.071,"Above zero, residue 2 scores higher. Below zero, residue 47 scores higher. Both answers miss the true sum of 5.",
             fontsize=9,color="#36535d")
    fig.savefig(path,dpi=155,facecolor="white")
    plt.close(fig)


def compare(inputs, repository):
    ordered = np.random.default_rng(0).permutation(MODULUS ** 2)
    train, held = np.split(ordered, [round(.3 * len(ordered))])
    target = (held // MODULUS + held % MODULUS) % MODULUS
    example, = np.flatnonzero(held == 1)
    assert len(train) == 1044 and len(held) == 2437 and target[example] == 1
    with inputs.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    results, switches, focus = [], [], []
    for gamma in GAMMAS:
        selected = sorted((r for r in rows if int(r["gamma"]) == gamma), key=lambda r: float(r["tau"]))
        assert len(selected) >= 2 and selected[0]["kind"] == "original cutoff" and float(selected[0]["tau"]) == 10_000
        assert all(float(a["tau"]) < float(b["tau"]) for a, b in zip(selected, selected[1:]))
        previous = None
        for row in selected:
            assert row["held_out_indices_sha256"] == sha256(held.astype("<u4").tobytes()).hexdigest()
            record, scores, predictions = checkpoint_scores(row, repository, train, held)
            log = record["log"]
            if gamma==100:
                focus.append(focus_pair(row,repository,scores,held))
            if previous is None:
                original_scores, original_labels = scores, predictions
            else:
                assert all(log[k][:len(v)] == v for k,v in previous["log"].items())
                rollback = previous.get("rollback_events", [])
                assert record.get("rollback_events", [])[:len(rollback)] == rollback
            correct = predictions == target
            original_correct = original_labels == target
            changed = predictions != original_labels
            gained = int(np.sum(correct & ~original_correct))
            lost = int(np.sum(~correct & original_correct))
            switched = int(np.sum(~correct & ~original_correct & changed))
            assert int(changed.sum()) == gained + lost + switched
            top = np.partition(scores, -2, axis=1)[:, -2:]
            margins = top[:, 1] - top[:, 0]
            assert np.min(margins) >= 0
            if previous is None:
                original_margins = margins
            for i in np.flatnonzero(changed & ~correct & ~original_correct):
                a, b = divmod(int(held[i]), MODULUS)
                switches.append(dict(gamma=gamma,tau=log["tau"][-1],accepted_updates=log["step"][-1],
                                     a=a,b=b,true_sum=int(target[i]),original_prediction=int(original_labels[i]),
                                     saved_prediction=int(predictions[i]),original_top_two_margin=float(original_margins[i]),
                                     saved_top_two_margin=float(margins[i])))
            drift = float(np.sqrt(np.mean((scores - original_scores) ** 2)))
            logged_counts = [round(a * len(held)) for t,a in zip(log["tau"],log["acc_te"],strict=True) if t>=10_000]
            assert logged_counts[0] == int(original_correct.sum()) and logged_counts[-1] == int(correct.sum())
            result = dict(gamma=gamma, kind=row["kind"], tau=log["tau"][-1], accepted_updates=log["step"][-1],
                          held_out_pairs=len(held), correct=int(correct.sum()), changed_labels=int(changed.sum()),
                          observations_from_cutoff=len(logged_counts), min_correct_from_cutoff=min(logged_counts),
                          max_correct_from_cutoff=max(logged_counts),
                          gained=gained, lost=lost, changed_between_wrong_labels=switched, score_rms_change=drift,
                          median_top_two_margin=float(np.median(margins)), held_out_score_loss=log["loss_te"][-1],
                          prediction_0_plus_1=int(predictions[example]), margin_0_plus_1=float(margins[example]))
            results.append(result)
            previous = record
    assert len(results) == len(rows)
    return results, switches, focus


def plot(data, path):
    colors = {50: "#27788a", 100: "#955326"}
    fig, ax = plt.subplots(2, 2, figsize=(10.4, 6.7), sharex=True)
    fig.subplots_adjust(left=.10, right=.96, top=.80, bottom=.19, wspace=.28, hspace=.42)
    fig.suptitle("When do the answers change?", x=.065, y=.975, ha="left", fontsize=20, fontweight="bold", color="#162f39")
    fig.text(.065,.891,"Modulo 59  ·  30% training  ·  each point replays all 2,437 held-out pairs from saved weights",
             fontsize=10.5, color="#35525c")
    for idx, gamma in enumerate(GAMMAS):
        samples = [r for r in data if r["gamma"] == gamma]
        times = [r["tau"] for r in samples]
        series = ([r["changed_labels"] for r in samples], [r["score_rms_change"] for r in samples])
        for axis, vals in zip(ax[:,idx], series, strict=True):
            axis.plot(times, vals, marker="o", ms=4, lw=1.25, color=colors[gamma], clip_on=False, zorder=3)
            axis.grid(axis="y", color="#dde3e1", lw=.7)
            axis.spines[["top","right"]].set_visible(False)
            axis.tick_params(labelsize=9)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
            axis.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x/1000:g}k"))
        ax[0,idx].set_title(f"Richness γ = {gamma}", loc="left", color=colors[gamma], fontsize=13, fontweight="bold")
        peak = max(series[0])
        span = max(1, peak)
        ax[0,idx].set_ylim(-.04 * span, 1.22 * span)
        ax[0,idx].yaxis.set_major_locator(MaxNLocator(nbins=4,integer=True))
        ax[0,idx].yaxis.set_major_formatter(FuncFormatter(lambda y,_: f"{y:,.0f}"))
        ax[0,idx].text(.025,.96,f"Up to {peak:,} of 2,437 changed",transform=ax[0,idx].transAxes,
                       color=colors[gamma],fontsize=9,va="top")
        ax[1,idx].set_ylim(bottom=0)
        ax[1,idx].ticklabel_format(axis="y",style="sci",scilimits=(-2,2),useMathText=True)
        ax[1,idx].set_xlabel("Function time τ")
    ax[0,0].set_ylabel("Changed labels (pairs)")
    ax[1,0].set_ylabel("RMS score change")
    fig.text(.065,.070,"Both rows compare each model with its own τ = 10,000 weights. Each column uses its own vertical scales.",
             fontsize=9.3, color="#36535d")
    fig.text(.065,.036,"Lines connect measured checkpoints. The model can change between them.",fontsize=9.3,color="#36535d")
    fig.savefig(path,dpi=155,facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ARCHIVE/"score-checkpoints.csv")
    parser.add_argument("--repository", type=Path, default=ARCHIVE.parents[1])
    parser.add_argument("--output-dir", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    data, switches, focus = compare(args.inputs, args.repository)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with (args.output_dir/"score-changes.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    switch_fields = ("gamma","tau","accepted_updates","a","b","true_sum","original_prediction","saved_prediction",
                     "original_top_two_margin","saved_top_two_margin")
    with (args.output_dir/"wrong-label-switches.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=switch_fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(switches)
    for result in data:
        count = sum(r["gamma"]==result["gamma"] and r["tau"]==result["tau"] for r in switches)
        assert count==result["changed_between_wrong_labels"]
    with (args.output_dir/"near-tie-replay.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(focus[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(focus)
    plot_focus(focus,args.output_dir/"near-tie-scores.png")
    plot(data,args.output_dir/"score-changes.png")
    for gamma in GAMMAS:
        last = next(r for r in reversed(data) if r["gamma"] == gamma)
        print(f'γ={gamma}, τ={last["tau"]:,.2f}, changed labels={last["changed_labels"]:,}, RMS score change={last["score_rms_change"]:.7g}')
if __name__ == "__main__":main()
