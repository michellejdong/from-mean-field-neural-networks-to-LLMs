"""Build the self-contained interactive report: report/index.html (data embedded, no external data files).

    python scripts/analyze_A.py && python scripts/analyze_B.py && python scripts/make_report.py
"""
from __future__ import annotations

import glob, json, os
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")


def thin(tau, *cols, n=160):
    tau = np.asarray(tau, float)
    keep = tau > 0
    idx = np.where(keep)[0]
    if len(idx) > n:
        lt = np.log10(tau[idx]); grid = np.linspace(lt[0], lt[-1], n)
        idx = np.unique(idx[np.searchsorted(lt, grid).clip(0, len(idx) - 1)])
    return [[round(float(tau[i]), 4)] + [None if c[i] is None else round(float(c[i]), 5) for c in cols] for i in idx]


def grok_runs():
    runs = {}
    for sub in ("long", "B_phase", "B_boundary"):
        for f in sorted(glob.glob(os.path.join(ROOT, "results", sub, "*_long.json"))):
            d = json.load(open(f)); c = d["config"]; L = d["log"]
            key = (c["frac"], c["gamma"], c["seed"])
            end = L["tau"][-1]
            if key not in runs or end > runs[key][0]:
                runs[key] = (end, dict(frac=c["frac"], gamma=c["gamma"], seed=c["seed"], src=sub,
                                       pts=thin(L["tau"], L["acc_te"], L["acc_tr"], L["ipr"])))
    return [runs[k][1] for k in sorted(runs)]


def main():
    SA = json.load(open(os.path.join(ROOT, "results", "summary_A.json"))) if os.path.exists(
        os.path.join(ROOT, "results", "summary_A.json")) else {}
    SB = json.load(open(os.path.join(ROOT, "results", "summary_B.json"))) if os.path.exists(
        os.path.join(ROOT, "results", "summary_B.json")) else {}
    neuron = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "A_*", "spill_*.json"))):
        d = json.load(open(f)); c = d["config"]
        if "neuron" not in d or c["r"] != 2.0 or c["N"] != 512:
            continue
        cond = ("readout-only" if c.get("freeze_first") else "wd 1e-2" if c.get("wd") == 0.01 else
                "wd 1e-3" if c.get("wd") == 0.001 else "entangled" if c.get("entangled") else
                "8 domains" if c.get("K", 4) == 8 else "mix 20" if c.get("n_mix") else
                "baseline" if c["N"] == 512 else None)
        if cond is None:
            continue
        neuron.setdefault(cond, {}).setdefault(str(c["gamma"]), []).append(d["neuron"])
    capf = os.path.join(ROOT, "results", "capability_check.json")
    cap = json.load(open(capf)) if os.path.exists(capf) else []
    mapf = os.path.join(ROOT, "results", "map_summary.json")
    gmap = json.load(open(mapf)) if os.path.exists(mapf) else None
    data = dict(A=SA, B=SB, grok=grok_runs(), neuron=neuron, cap=cap, map=gmap)
    html = open(os.path.join(os.path.dirname(__file__), "report_template.html")).read()
    html = html.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    import base64, io
    from PIL import Image
    for name in ("setup_schematic", "explain_gamma", "explain_ipr", "phase_portrait", "schematic_flow"):
        f = os.path.join(ROOT, "figures", name + ".png")
        if not os.path.exists(f):
            html = html.replace(f"__IMG_{name}__", ""); continue
        im = Image.open(f).convert("RGB"); w = 1400
        if im.width > w:
            im = im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)
        buf = io.BytesIO(); im.save(buf, "PNG", optimize=True)
        html = html.replace(f"__IMG_{name}__", "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
    os.makedirs(os.path.join(ROOT, "report"), exist_ok=True)
    open(os.path.join(ROOT, "report", "index.html"), "w").write(html)
    print("wrote report/index.html", round(len(html) / 1024), "KB")


if __name__ == "__main__":
    main()
