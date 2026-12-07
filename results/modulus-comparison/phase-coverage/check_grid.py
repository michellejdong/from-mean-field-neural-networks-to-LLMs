"""Check all 410 rows against the named native histories in a full research clone.

Run from any working directory with Python 3. The parent Git repository must contain
the study branches referenced in clock-grid.csv. A blank revision selects this checkout.
"""
import csv
import json
import math
from pathlib import Path
import subprocess

folder = Path(__file__).resolve().parent


def check_run(row):
    revision = row["source_revision"] or "HEAD"
    obj = f"{revision}:{row['history_path']}"
    blob = subprocess.check_output(["git", "-C", str(folder), "show", obj])
    native = json.loads(blob)
    cfg, log = native["config"], native["log"]
    settings = (cfg["p"], cfg["gamma"], cfg["seed"], cfg["frac"], cfg["N"], cfg["wd"])
    if settings != (int(row["p"]), float(row["gamma"]), 0, .4, 512, 0):
        raise ValueError(f"Unexpected source settings in {obj}")
    if not cfg.get("finished"):
        raise ValueError(f"Published history is still in progress at {obj}")
    reason = row["native_stop_reason"]
    saved_reason = cfg.get("stop_reason")
    if saved_reason and reason != saved_reason:
        raise ValueError(f"Native stopping reason differs at {obj}")
    if not saved_reason and reason == "time cutoff":
        if not math.isclose(log["tau"][-1], cfg["tau_max"], rel_tol=0, abs_tol=1e-7):
            raise ValueError(f"Archived run ended before its stated time cutoff at {obj}")
    if not saved_reason and reason in {"three-times-90% stop", "wide-sweep post-crossing stop"}:
        max_step = cfg["eta_max"] + 1e-8
        if not any(a >= .9 and -1e-8 <= log["tau"][-1] - 3*t <= max_step
                   for t, a in zip(log["tau"], log["acc_te"])):
            raise ValueError(f"No saved crossing supports the archived stopping time at {obj}")
    window = [i for i, t in enumerate(log["tau"]) if 0 < t <= 10000 + 1e-8]
    peak = max(window, key=log["acc_te"].__getitem__, default=None)
    train = next((i for i in window if log["acc_tr"][i] >= .9), None)
    held = next((i for i in window if log["acc_te"][i] >= .9), None)
    last = window[-1] if window else 0
    train_pairs = round(cfg["p"]**2 * cfg["frac"])
    expected = {"train_pairs": train_pairs, "held_pairs": cfg["p"]**2 - train_pairs}
    for column, index, key in (
            ("initial_held_accuracy", 0, "acc_te"),
            ("peak_held_accuracy", peak, "acc_te"),
            ("peak_tau", peak, "tau"), ("peak_update", peak, "step"),
            ("first_train90_tau", train, "tau"), ("first_held90_tau", held, "tau"),
            ("first_held90_update", held, "step"), ("last_comparable_tau", last, "tau"),
            ("last_comparable_update", last, "step"), ("last_comparable_held_accuracy", last, "acc_te"),
            ("native_end_tau", -1, "tau"), ("native_end_update", -1, "step")):
        expected[column] = log[key][index] if index is not None else None
    for column, value in expected.items():
        reported = row[column]
        if value is None:
            matches = reported == ""
        elif column.endswith(("_pairs", "_update")):
            matches = reported.isdecimal() and int(reported) == value
        else:
            matches = reported != "" and math.isclose(float(reported), value, rel_tol=5e-9, abs_tol=1e-10)
        if not matches:
            raise ValueError(f"{obj} · {column} · table {reported!r}, native {value!r}")
    if not window:
        state = "initialization only"
    elif held is not None:
        state = "reached 90%"
    elif log["tau"][-1] >= 10000 - 1e-7:
        state = "below through cutoff"
    else:
        state = "short without crossing"
    if row["status"] != state:
        raise ValueError(f"{obj} · expected status {state!r}")


def main():
    with (folder / "clock-grid.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    clocks = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 19, 23, 24, 29, 31, 32,
              37, 38, 41, 42, 43, 47, 48, *range(53, 63), 71, 72, 73, 75, 83, 84}
    levels = {.4, 1.25, 2., 4., 5., 10., 20., 50., 100., 1000.}
    expected = {(p, g, 0) for p in clocks for g in levels}
    keys = {(int(r["p"]), float(r["gamma"]), int(r["seed"])) for r in rows}
    if len(rows) != len(expected) or keys != expected:
        raise ValueError("Expected exactly one row for every seed-0 clock and richness setting")
    missing = 0
    for r in rows:
        if r["status"] == "missing":
            if any(value for key, value in r.items() if key not in {"p", "gamma", "seed", "status"}):
                raise ValueError(f"Measurement present in a missing cell at {(r['p'], r['gamma'])}")
            missing += 1
        else:
            check_run(r)
    print(f"{len(rows) - missing} measured settings matched their native histories. {missing} cells are marked missing.")


if __name__ == "__main__":
    main()
