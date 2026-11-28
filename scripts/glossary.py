"""Clickable definitions.

1. Gives every term in docs/DEFINITIONS.md an anchor (<a id="def-..."></a>), so links work on GitHub.
2. Links the first mention of each term in every section of README.md and docs/*.md to its definition,
   e.g. [leakage](DEFINITIONS.md#def-leakage). Idempotent: text already inside a link is never touched.
3. Exports results/glossary.json (term, definition, symbol, values, aliases) for the website, which turns
   those links into click-to-open definition cards.

    python scripts/glossary.py            # anchors + links + json
    python scripts/glossary.py --check    # list how many links each file would get, change nothing
"""
from __future__ import annotations

import json, os, re, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFS = os.path.join(ROOT, "docs", "DEFINITIONS.md")

# extra names under which a term appears in the text (longest match wins; plurals are matched automatically)
ALIASES = {
    "Neuron (particle)": ["neuron"],
    "Width": ["width"],
    "Network output": ["network output"],
    "Activation": ["activation function", "activation"],
    "Neuron distribution": ["neuron distribution", "distribution of neurons", "neuron cloud", "cloud of neurons"],
    "Richness": ["richness"],
    "Learning rate": ["learning rate"],
    "Function time": ["function time", "function-time"],
    "Weight decay": ["weight decay"],
    "Symmetric initialization": ["symmetric initialization", "symmetric init"],
    "Potential (mean field)": ["potential Ψ", "potential"],
    "Wasserstein gradient flow": ["Wasserstein gradient flow", "Wasserstein flow"],
    "Tangent kernel (NTK)": ["tangent kernel", "neural tangent kernel", "kernel"],
    "Readout (conjugate) kernel": ["readout kernel", "conjugate kernel"],
    "Frozen kernel": ["frozen kernel", "frozen-kernel"],
    "Lazy regime / lazy theory": ["lazy regime", "lazy theory", "lazy limit", "lazy training", "lazy"],
    "Rich regime (feature learning)": ["rich regime", "feature learning", "rich"],
    "Kernel speed": ["kernel speed"],
    "NTK parameterization": ["NTK parameterization", "NTK scaling", "NTK limit", "NTK"],
    "μP (mean-field parameterization)": ["μP", "maximal-update parameterization", "mean-field scaling"],
    "Modulus": ["modulus"],
    "Training fraction": ["training fraction", "data fraction"],
    "Memorization": ["memorization", "memorizing"],
    "Generalization": ["generalization", "generalizing"],
    "Grokking": ["grokking", "groks"],
    "Grokking boundary": ["grokking boundary"],
    "Fourier IPR": ["Fourier IPR", "IPR"],
    "Order parameter": ["order parameter"],
    "Kernel–target alignment": ["kernel–target alignment", "kernel-target alignment"],
    "Early warning": ["early warning", "early-warning"],
    "Lead time": ["lead time"],
    "False alarm": ["false alarm"],
    "Domain": ["domain"],
    "Domain distance": ["domain distance", "distance between domains", "separation between domains"],
    "Content": [],
    "Capability": ["capability"],
    "Disposition": ["disposition"],
    "Disposition score": ["disposition score"],
    "Fine-tuning": ["fine-tuning", "fine-tune", "fine-tuned"],
    "Leakage": ["leakage"],
    "Kernel prediction": ["kernel prediction", "frozen-kernel prediction", "lazy prediction"],
    "Measured ÷ kernel": ["measured ÷ kernel"],
    "Representational distance": ["representational distance"],
    "Emergent misalignment (EM)": ["emergent misalignment"],
    "Baseline": ["baseline"],
    "Entangled domains": ["entangled domains", "entangled"],
    "Mixing": ["mixing"],
    "Readout-only": ["readout-only"],
    "Capability error": ["capability error"],
    "Participation ratio": ["participation ratio"],
    "Broad fraction": ["broad fraction"],
    "Seed": [],
    "Mean-field theory": ["mean-field theory", "mean field"],
    "Self-consistency": ["self-consistency", "self-consistent"],
    "Continuity equation (mean-field PDE)": ["continuity equation", "mean-field PDE"],
    "Wasserstein distance": ["Wasserstein distance"],
    "JKO step": ["JKO step", "JKO"],
    "Kernel regression": ["kernel regression"],
    "Kernel overlap": ["kernel overlap"],
    "Spillover": ["spillover"],
    "Disposition direction": ["disposition direction"],
    "Narrow fine-tuning": ["narrow fine-tuning", "narrow fine-tune", "narrow"],
    "NNGP": ["NNGP", "Gaussian process"],
    "Bayesian mean field": ["Bayesian mean field", "kernel renormalization", "adaptive kernel"],
    "DMFT": ["DMFT", "dynamical mean-field theory"],
    "Mean-field Langevin": ["mean-field Langevin"],
    "Signal propagation": ["signal propagation"],
    "Edge of chaos": ["edge of chaos"],
    "Fixed point": ["fixed point"],
    "Saddle": ["saddle"],
    "Phase transition": ["phase transition"],
    "Thermodynamic limit": ["thermodynamic limit"],
}

LINK_FILES = ["README.md"] + [os.path.join("docs", f) for f in
              ("PLAN.md", "THEORY.md", "EXPERIMENTS.md", "SETUP.md", "MEAN_FIELD.md", "MF_THEORIES.md",
               "DERIVATIONS.md", "FAQ.md", "RELATED_WORK.md", "EM_AND_LLMS.md", "OUTLINE.md", "TRANSFORMERS.md", "results_transformers.md", "results_A.md", "results_B.md", "results_map.md")]


def slug(term):
    t = re.sub(r"\(.*?\)", "", term).replace("÷", "over").replace("μP", "mup")
    t = re.sub(r"[^a-zA-Z0-9]+", "-", t.lower()).strip("-")
    return "def-" + t


def parse_defs():
    out, section = [], None
    for line in open(DEFS, encoding="utf-8"):
        if line.startswith("## "):
            section = line[3:].strip()
        if not line.startswith("| ") or line.startswith("| Term") or line.startswith("| ---"):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
        if len(cells) < 2:
            continue
        term = re.sub(r"<a id=\"[^\"]+\"></a>", "", cells[0]).strip()
        out.append(dict(term=term, id=slug(term), definition=cells[1], symbol=cells[2] if len(cells) > 2 else "",
                        values=cells[3] if len(cells) > 3 else "", section=section,
                        aliases=ALIASES.get(term, [re.sub(r"\s*\(.*?\)", "", term).lower()])))
    return out


def ensure_anchors(defs):
    s = open(DEFS, encoding="utf-8").read()
    for d in defs:
        pat = re.compile(r"^\| (?:<a id=\"[^\"]+\"></a>)?" + re.escape(d["term"]) + r" \|", re.M)
        s = pat.sub(f'| <a id="{d["id"]}"></a>{d["term"]} |', s, count=1)
    open(DEFS, "w", encoding="utf-8").write(s)


PROTECT = re.compile(r"(`[^`]*`|@@BLK\d+@@|\$[^$\n]+\$|!?\[[^\]]*\]\([^)]*\)|<[^>]+>|https?://\S+)")


def link_file(path, defs, write=True):
    rel = os.path.relpath(DEFS, os.path.dirname(os.path.join(ROOT, path))).replace(os.sep, "/")
    pairs = sorted(((a, d) for d in defs for a in d["aliases"] if a), key=lambda p: -len(p[0]))
    rx = re.compile(r"(?<![\w-])(" + "|".join(re.escape(a) for a, _ in pairs) + r")(s|es)?(?![\w-])", re.I)
    by_alias = {a.lower(): d for a, d in pairs}
    text = open(os.path.join(ROOT, path), encoding="utf-8").read()
    blocks = []
    text = re.sub(r"```.*?```|\$\$.*?\$\$", lambda m: (blocks.append(m.group(0)), f"@@BLK{len(blocks) - 1}@@")[1], text, flags=re.S)
    out, seen, n = [], set(), 0
    for line in text.split("\n"):
        st = line.strip()
        if st.startswith("#") or st.startswith("| ---") or st.startswith("!["):
            if st.startswith("## ") or st.startswith("# "):
                seen = set()
            out.append(line); continue
        if st.startswith("| ") and out and not out[-1].strip().startswith("|"):
            out.append(line); continue                     # table header row
        parts = PROTECT.split(line)
        for k in range(len(parts)):                        # even = free text, odd = protected
            if k % 2:
                seen.update(re.findall(r"#(def-[\w-]+)\)", parts[k])); continue
            def rep(m):
                nonlocal n
                d = by_alias.get(m.group(1).lower())
                if d is None or d["id"] in seen:
                    return m.group(0)
                seen.add(d["id"]); n += 1
                return f"[{m.group(0)}]({rel}#{d['id']})"
            parts[k] = rx.sub(rep, parts[k])
        out.append("".join(parts))
    res = re.sub(r"@@BLK(\d+)@@", lambda m: blocks[int(m.group(1))], "\n".join(out))
    if write:
        open(os.path.join(ROOT, path), "w", encoding="utf-8").write(res)
    return n


def main():
    defs = parse_defs()
    check = "--check" in sys.argv
    if not check:
        ensure_anchors(defs)
    for f in LINK_FILES:
        if os.path.exists(os.path.join(ROOT, f)):
            print(f"{f}: {link_file(f, defs, write=not check)} links")
    if check:
        return
    json.dump({d["id"]: {k: d[k] for k in ("term", "definition", "symbol", "values", "section", "aliases")} for d in defs},
              open(os.path.join(ROOT, "results", "glossary.json"), "w"), ensure_ascii=False, indent=1)
    print(len(defs), "terms -> results/glossary.json")


if __name__ == "__main__":
    main()
