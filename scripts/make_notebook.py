"""Build notebooks/analysis.ipynb (then execute with:
    jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb )
"""
from __future__ import annotations

import os
import nbformat as nbf

ROOT = os.path.join(os.path.dirname(__file__), "..")
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []

C.append(md(r"""# Mean-field theory of grokking and emergent misalignment — analysis notebook

Two-layer network in mean-field (μP) scaling, trained as a particle system:

$$f(x)=\frac{1}{\gamma N}\sum_{i=1}^N a_i\,\sigma(w_i\cdot x),\qquad
\dot\theta_i=-\eta\gamma\,\nabla_\theta\Psi(\theta_i),\qquad \Psi(\theta)=\mathbb E[(f(x)-y)\cdot a\sigma(w\cdot x)].$$

The output moves at rate η through the tangent kernel K (no γ); the kernel itself moves at rate ηγ.
The measured kernel speed depends on the state of training. γ → 0 is lazy (kernel regression), γ ~ 1 is rich (feature learning).

* **Part B (calibration):** grokking in Gromov's modular-addition model as the lazy → rich transition.
* **Part A (main):** emergent misalignment in a "disposition world": does fine-tuning one domain leak to others,
  and does the frozen-kernel ("representational distance") prediction hold once features are learned?

Sections: 0. the particle model · 1. Part B demo · 2. Part B results · 3. Part A demo · 4. Part A results · 5. grokking map · 6. theory checks · 7. transformers · 8. conclusions.
Demos take about a minute on a laptop; results sections only read saved runs in `results/`."""))

C.append(code("""import os, sys, json, glob
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display
ROOT = os.path.abspath('..') if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from mfsafety.model import MeanFieldMLP
from mfsafety.tasks import modular_addition, DispositionWorld
from mfsafety.metrics import fourier_ipr
print('Loaded the repository modules.')"""))

C.append(md(r"""## 0. The particle model: three checks

1. Symmetric initialization gives $f_0 = 0$ exactly.
2. The tangent kernel at initialization does **not** depend on γ.
3. With paired initialization and no decay, compare the early kernel displacement at fixed function time with $\gamma^2$."""))

C.append(code("""data = modular_addition(23, 0.5, seed=0)
X, Y = data['Xtr'], data['Ytr']
Ks, moves = {}, {}
for g in (0.1, 0.3, 1.0, 3.0):
    m = MeanFieldMLP(46, 512, 23, g, act='quad', seed=0)
    assert np.abs(m.forward(X)).max() < 1e-12            # check 1
    K0 = m.ntk(X[:100], X[:100]); Ks[g] = K0
    eta = 0.4 / max(g, 1.0); tau = 0.0
    while tau < 5.0:                                      # same function-time for every gamma
        m.step(X, Y, eta); tau += eta
    moves[g] = np.linalg.norm(m.ntk(X[:100], X[:100]) - K0) / np.linalg.norm(K0)
print('check 2  max |K0(gamma) - K0(0.1)| =', max(np.abs(Ks[g] - Ks[0.1]).max() for g in Ks))
print('check 3  relative kernel change after tau = 5:')
for g, v in moves.items():
    print(f'   gamma = {g:4}:  {v:.4f}   ratio to gamma^2: {v / g**2:.4f}')"""))

C.append(md(r"""## 1. Part B demo: grokking at small p

A short run of `scripts/run_grokking_long.py` (p = 31). Larger γ should leave the memorizing kernel solution sooner;
the Fourier IPR (order parameter) rises before test accuracy."""))

C.append(code("""import run_grokking_long as RGL, tempfile
tmp = tempfile.mkdtemp()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
for g, col in ((1.5, '#519ced'), (3.0, '#1b64be')):
    fn = RGL.run(p=31, frac=0.6, gamma=g, tau_max=600, outdir=tmp, quiet=True, stop_when_saturated=False)
    L = json.load(open(fn))['log']; t = np.array(L['tau'])
    a1.plot(t[1:], L['acc_te'][1:], color=col, label=f'γ = {g}'); a1.plot(t[1:], L['acc_tr'][1:], ':', color=col)
    a2.plot(t[1:], L['ipr'][1:], color=col, label=f'γ = {g}')
for a in (a1, a2): a.set_xscale('log'); a.set_xlabel('τ'); a.legend()
a1.set_title('test (solid) / train (dotted) accuracy'); a2.set_title('Fourier IPR'); plt.tight_layout()"""))

C.append(md("## 2. Part B results (saved runs)"))
C.append(code("""import subprocess
subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "analyze_B.py")], check=True)
for f in ('grokking_long.png', 'B_phase.png', 'B_kernel_speed.png'):
    p = os.path.join(ROOT, 'figures', f)
    if os.path.exists(p): display(Image(p, width=900))
display(Markdown(open(os.path.join(ROOT, 'docs', 'results_B.md')).read()))"""))

C.append(md(r"""## 3. Part A demo: testing the lazy prediction

At γ = 0.01 we compare the measured leakage after fine-tuning domain 1 with the frozen-kernel prediction
$\Delta f(x)=K(x,X)K(X,X)^{-1}(I-e^{-\eta K t/n})(y-f_0(X))$."""))

C.append(code("""import run_spillover as RS
out = RS.run(gamma=0.01, r=2.0, N=256, n_pre=200, pre_steps=600, outdir=tmp, quiet=True)
print(f"measured leakage {out['leakage']:.3f}   frozen-kernel prediction {out['lazy_leakage']:.3f}")
out = RS.run(gamma=1.0, r=2.0, N=256, n_pre=200, pre_steps=600, outdir=tmp, quiet=True)
print(f"gamma = 1: measured {out['leakage']:.3f}   kernel prediction {out['lazy_leakage']:.3f}")"""))

C.append(md("## 4. Part A results (saved runs)"))
C.append(code("""import subprocess
subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "analyze_A.py")], check=True)
for f in ('A_leakage_vs_r.png', 'A_restore.png', 'A_width.png'):
    p = os.path.join(ROOT, 'figures', f)
    if os.path.exists(p): display(Image(p, width=900))
display(Markdown(open(os.path.join(ROOT, 'docs', 'results_A.md')).read()))"""))

C.append(md(r"""## 5. The grokking boundary map and the α = 1 control

Every (α, γ) cell is one run to τ = 10⁴. The boundary γ_min(α) is bracketed between the largest γ that does not
grok and the smallest that does. At α = 1 there is no test set: the question is whether Fourier features still form."""))
C.append(code("""import subprocess
subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "analyze_map.py")], check=True)
for f in ('B_map.png', 'B_alpha1.png'):
    p = os.path.join(ROOT, 'figures', f)
    if os.path.exists(p): display(Image(p, width=900))
display(Markdown(open(os.path.join(ROOT, 'docs', 'results_map.md')).read()))"""))

C.append(md(r"""## 6. Theory checks: spillover = kernel overlap; NTK vs mean-field scaling

Left: the lazy leakage follows the kernel overlap between domains *along the disposition feature*
(Derivations D8). Right: in NTK scaling (γ = 1/√N) the kernel freezes as N grows; in mean-field scaling it does not."""))
C.append(code("""for f in ('deriv_kernel_overlap.png', 'mft_ntk_vs_mup.png', 'mft_wgf.png'):
    p = os.path.join(ROOT, 'figures', f)
    if os.path.exists(p): display(Image(p, width=900))
print(json.dumps(json.load(open(os.path.join(ROOT, 'results', 'kernel_overlap.json'))), indent=1))"""))

C.append(md(r"""## 7. Transformers: the same questions in three models

Option 1: one attention layer whose heads are the mean-field particles (Bordelon et al.'s infinite-head limit).
Option 3: a standard one-layer transformer (Nanda et al.'s grokking model) with the γ dial. Option 2: MLP neurons as
particles feeding a linear attention layer that learns in context (after Kim and Suzuki). Design and findings:
`docs/TRANSFORMERS.md`. First a quick check that the hand-written gradients of the new models are right."""))
C.append(code("""from mfsafety.icl import ICLDisposition, ICLModel
rng = np.random.default_rng(1)
T = ICLDisposition(K=4, d=16, r=2.0, n_max=6, seed=0)
B = T.prompts(rng.integers(0, 4, 20), rng.choice([-1, 1], 20), rng.choice([-1, 1], 20), rng.integers(0, 7, 20), 20, rng)
m = ICLModel(T.D, N=16, k=3, n_max=6, gamma=0.7, seed=0); m.freeze_init()
for k in m.p: m.p[k] = m.p[k] + 0.1 * rng.normal(size=m.p[k].shape)
dnet = rng.normal(size=20); G = m.grads(B, dnet); worst = 0.0
for k in m.KEYS:
    flat = m.p[k].reshape(-1)
    for i in rng.choice(flat.size, min(5, flat.size), replace=False):
        o = flat[i]; e = 1e-6
        flat[i] = o + e; lp = m._net(B)[0] @ dnet; flat[i] = o - e; lm = m._net(B)[0] @ dnet; flat[i] = o
        num = (lp - lm) / (2 * e); worst = max(worst, abs(num - G[k].reshape(-1)[i]) / (abs(num) + 1e-8))
print(f"in-context model: worst relative gradient error {worst:.1e}")"""))
C.append(code("""subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "analyze_tf.py")], check=True)
for f in ('T_A_leakage.png', 'T2_icl.png', 'T_B_grokking.png', 'T3_grokking.png'):
    p = os.path.join(ROOT, 'figures', f)
    if os.path.exists(p): display(Image(p, width=1000))
display(Markdown(open(os.path.join(ROOT, 'docs', 'results_transformers.md')).read()))"""))

C.append(md("""## 8. Conclusions

The [646-run reproduction](../reproductions/pr3/README.md) gives the original-versus-rerun comparisons. The [transformer results](../docs/results_transformers.md) use 54 archived runs. The [49-run reproduction](../reproductions/transformers49/README.md) gives the fresh training comparison for the additions. None of the ten transformer grokking runs reached 90% held-out accuracy at a logged evaluation. At γ = 1 and r = 3, adding 12 aligned examples reduced in-context leakage from 0.70 to 0.33."""))

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
nbf.write(nb, os.path.join(ROOT, "notebooks", "analysis.ipynb"))
print("wrote notebooks/analysis.ipynb")
