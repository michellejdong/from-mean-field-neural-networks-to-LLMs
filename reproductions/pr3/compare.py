"""Validate the fresh experiment families and write paired measurements for every run."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

from rerun import FOLDERS


def records(root):
    return {p.relative_to(root).as_posix(): p for d in FOLDERS for p in sorted((root / d).glob("*.json"))}


def strict_read(path):
    def invalid(value):
        raise ValueError(f"{path}: invalid number {value}")
    return json.loads(path.read_bytes(), parse_constant=invalid)


def first_time(log, key, threshold, stop=math.inf):
    return next((t for t, value in zip(log["tau"], log[key])
                 if t <= stop and value is not None and value >= threshold), None)


def validate(path, old, new):
    c, before = new["config"], old["config"]
    for name in ("p", "frac", "gamma", "seed", "K", "r", "N", "d", "H", "n", "dh", "m", "n_pre", "steps",
                 "pre_steps", "n_ft", "n_mix", "freeze_first", "entangled", "wd", "disp_scale", "ft_tau",
                 "readout_only", "max_steps", "tau_max", "eta_max", "qk_scale", "n_kernel", "n_test",
                 "heads", "stop_factor", "eta0"):
        if name in before and c[name] != before[name]:
            raise ValueError(f"{path}: input mismatch for {name}")
    if "eta" in before and not math.isclose(c["eta"], before["eta"], rel_tol=1e-12):
        raise ValueError(f"{path}: input step size differs")
    filename = path.name
    if filename.startswith("spill_"):
        if new["ft"]["step"][-1] != c["ft_steps"] or new["ft"]["step"] != new["lazy"]["step"]:
            raise ValueError(f"{path}: fine-tuning and kernel endpoints differ")
        if new["pre"]["step"][-1] != c["pre_steps"] or c["kernel_baseline"] != "unregularized_euler":
            raise ValueError(f"{path}: incorrect pretraining endpoint or kernel baseline")
        if c["capability_metric"] != "disposition_projected_mse":
            raise ValueError(f"{path}: expected projected capability error")
        for label, field in (("ft", "leakage"), ("lazy", "lazy_leakage")):
            delta = np.subtract(new[label]["m"][0], new[label]["m"][-1])
            np.testing.assert_allclose(new[field], delta[1:].mean() / max(delta[0], 1e-9),
                                       rtol=1e-9, atol=1e-9, err_msg=str(path))
        with np.load(path.with_name(path.stem + "_neurons.npz"), allow_pickle=False) as saved:
            arrays = {k: saved[k] for k in ("W_pre", "A_pre", "W_post", "A_post", "D")}
            if arrays["D"].shape != (c["N"], c["K"]) or not all(np.isfinite(a).all() for a in arrays.values()):
                raise ValueError(f"{path}: invalid neuron checkpoint")
            if c["freeze_first"]:
                np.testing.assert_array_equal(arrays["W_pre"], arrays["W_post"], err_msg=str(path))
            np.testing.assert_allclose(arrays["D"].sum(axis=0), np.subtract(new["ft"]["m"][-1], new["ft"]["m"][0]),
                                       atol=2e-4, rtol=2e-4, err_msg=str(path))
    elif filename.startswith("grok_"):
        log = new["log"]
        if not log["tau"] or log["tau"][0] != 0 or np.any(np.diff(log["tau"]) <= 0):
            raise ValueError(f"{path}: non-increasing function time")
        if c["frac"] == 1 and any(v is not None for v in log["acc_te"] + log["loss_te"]):
            raise ValueError(f"{path}: full-training control reports test observations")
        with np.load(path.with_name(path.stem + "_weights.npz"), allow_pickle=False) as saved:
            W, A = saved["W"], saved["A"]
            if W.shape != (c["N"], 2*c["p"]) or A.shape != (c["N"], c["p"]) or not (np.isfinite(W).all() and np.isfinite(A).all()):
                raise ValueError(f"{path}: invalid grokking weights")
            if filename.endswith("_long.json"):
                if not c["finished"] or json.loads(saved["record"].item()) != new:
                    raise ValueError(f"{path}: checkpoint and JSON disagree")
            elif int(saved["step"]) != log["step"][-1]:
                raise ValueError(f"{path}: wrong fixed-step endpoint")
            from mfsafety.metrics import fourier_ipr
            np.testing.assert_allclose(fourier_ipr(W, c["p"]), log["ipr"][-1],
                                       rtol=5e-5, atol=1e-7, err_msg=str(path))
    elif filename.startswith("tfA"):
        if c["capability_metric"] != "disposition_projected_mse" or c["kernel_baseline"] != "unregularized_euler":
            raise ValueError(f"{path}: obsolete transformer metrics")
    elif not new["log"]["tau"] or np.any(np.diff(new["log"]["tau"]) <= 0):
        raise ValueError(f"{path}: invalid transformer trajectory")


def row(key, old, new):
    folder, _ = key.split("/")
    c = new["config"]
    result = dict(run=key, family=folder, seed=c["seed"], gamma=c["gamma"], r=c.get("r"), alpha=c.get("frac"))
    if "leakage" in new:
        for k in ("leakage", "lazy_leakage"):
            result["original_"+k] = old[k]
            result["rerun_"+k] = new[k]
            result["delta_"+k] = new[k] - old[k]
        if "leakage_on_kernel_subset" in new:
            result["rerun_leakage_on_kernel_subset"] = new["leakage_on_kernel_subset"]
        if "neuron" in new:
            result["original_participation_ratio"] = old.get("neuron", {}).get("participation_ratio")
            result["rerun_participation_ratio"] = new["neuron"]["participation_ratio"]
        if "ft" in new:
            result["original_last_ft_step"] = old["ft"]["step"][-1]
            result["rerun_last_ft_step"] = new["ft"]["step"][-1]
        return result
    logs = old["log"], new["log"]
    ends = [l["tau"][-1] for l in logs]
    for name, l, end in zip(("original", "rerun"), logs, ends):
        result[name+"_tau_end"] = end
        result[name+"_ipr_end"] = l["ipr"][-1]
        result[name+"_test_accuracy_end"] = l["acc_te"][-1]
        for target in (50, 90):
            result[f"{name}_t{target}"] = first_time(l, "acc_te", target / 100)
        if folder == "B_map":
            result[name+"_grok_by_10000"] = first_time(l, "acc_te", .9, 10000) is not None
    horizon = min(ends)
    if c["frac"] < 1:
        # Different adaptive/logging schedules need not contain the same timestamp.
        result["common_horizon"] = horizon
        for name, l in zip(("original", "rerun"), logs):
            i = max(i for i, t in enumerate(l["tau"]) if t <= horizon)
            result[name+"_last_tau_at_common_horizon"] = l["tau"][i]
            result[name+"_test_accuracy_at_common_horizon"] = l["acc_te"][i]
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--original", required=True, type=Path, help="source checkout with the original results")
    ap.add_argument("--fresh", required=True, type=Path, help="fresh results directory")
    ap.add_argument("--out", required=True, type=Path, help="output CSV path")
    args = ap.parse_args()
    sys.path.insert(0, str(args.original.resolve()))
    original, fresh = records(args.original / "results"), records(args.fresh)
    if set(original) != set(fresh):
        missing = sorted(set(original) - set(fresh))
        extra = sorted(set(fresh) - set(original))
        raise ValueError(f"Missing {len(missing)} runs, extra {len(extra)}; examples: {missing[:3]}, {extra[:3]}")
    rows = []
    for k in sorted(original):
        old, new = strict_read(original[k]), strict_read(fresh[k])
        validate(fresh[k], old, new)
        rows.append(row(k, old, new))
    fields = dict.fromkeys(k for r in rows for k in r)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Validated and paired {len(rows)} runs.")


if __name__ == "__main__":
    main()
