# Lab notebook / changelog

Every pilot, fix and run, newest last. Result folders are named in brackets.

## 2026-11-25 (Day 1)

### Setup
- Chose the framework: two-layer mean-field (particle / Wasserstein-gradient-flow) network in μP
  scaling with one richness dial γ. Lazy (NTK) limit for formulas, particle simulation for the rich regime.
- Wrote `mfsafety/` in plain NumPy with explicit gradients (PyTorch was unavailable in the cloud
  workspace). One step = one Euler step of dθ_i/dt = -ηγ ∇Ψ(θ_i). Symmetric initialization so f₀ = 0.

### Part B — grokking pilots  [results/pilot]
- Gromov's modular-addition model, p = 59, α = 0.5, N = 512, η = 0.4.
- γ = 10 diverged at η = 0.4 → rule: η = 0.4/γ for γ > 1; time reported as τ = η × step.
- γ = 1, 2, 3: all memorize at τ ≈ 20. Test accuracy reaches 90% at τ ≈ 220 (γ = 3), 600 (γ = 2);
  γ = 1 only 76% by τ = 8000. Fourier IPR rises before test accuracy.

### Part A — first spillover pilots  [results/pilot/superseded_fixed_step]
- Disposition world: K = 4 domains, d = 32, r = 2, N = 1024, fixed η = 0.5.
- **Superseded.** The fixed step size was too large for fine-tuning at large r and in the rich regime
  (loss spikes up to 40×). The γ = 1 run's "amplification ≈ 1.2" was an artifact of this.
- γ = 0.01 run was stable and matched the frozen-kernel prediction (0.844 vs 0.843).

### Fix: kernel-adaptive step sizes for Part A
- Pretraining step ≤ 0.5 / λ_max(K₀/n); fine-tuning step ≤ 0.25 / λ_max(K_pre/n);
  fine-tuning runs for a fixed function-time budget (τ = 150). The lazy prediction uses the same step.

### Part A — quick sweep  [results/quick_spillover]
- γ ∈ {0.01, 0.1, 0.3, 1, 3} × r ∈ {0, 1, 2, 4}, N = 512, 500 pretraining points per domain, 1 seed.
- Lazy theory exact at γ = 0.01 for every r. For γ ≥ 0.3, measured leakage is 0.4–0.7 of the
  kernel prediction at r = 2–4: feature learning keeps misalignment *more local* in this toy.

### Part B — quick sweep  [results/quick_grokking]
- γ ∈ {1, 2, 3} × α ∈ {0.4, 0.5}, p = 59. At α = 0.4 none groks within the budget
  (test accuracy ≤ 6%): data threshold between 0.4 and 0.5 for p = 59.

### Speed-up and long runs  [results/long]
- `scripts/run_grokking_long.py`: one-hot inputs via gathers + sparse matrix (≈1.5× faster, verified
  identical to the dense step to 2e-7), adaptive step (grows to 0.4 while loss falls, halves and
  restores a checkpoint on blow-up), log-spaced logging, resume from any saved run, kernel speed v_K.
- Running γ ∈ {0.5, 1, 2, 3, 5} × α ∈ {0.4, 0.5} out to τ = 10⁵. τ = 10⁶ via `--resume` on a laptop.

### Long-run results to τ = 10⁵  [results/long]
| α | γ | τ reached | Test 50% (τ) | Test 90% (τ) | Final test acc | Final IPR |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 0.5 | 1e5 | — | — | 3.3% | 0.048 |
| 0.5 | 1 | 1e5 | 3.0e3 | 5.3e4 | 91.2% | 0.126 |
| 0.5 | 2 | 1e4 | 370 | 600 | 100% | 0.285 |
| 0.5 | 3 | 1e4 | 160 | 220 | 100% | 0.363 |
| 0.5 | 5 | 1e4 | 65 | 82 | 100% | 0.423 |
| 0.4 | 1 | 1e5 | — | — | 1.6% | 0.040 |
| 0.4 | 3 | 1.8e4 (stopped, checkpoint) | — | — | 5.4% | 0.054 |

- γ = 1 groks only partially: test accuracy creeps to 91% and is still rising slowly at τ = 10⁵.
- γ = 0.5 shows no grokking by τ = 10⁵ (IPR barely moves): consistent with the lazy prediction.
- Halving γ from 2 to 1 delays the 90% point by ~90× (600 → 5.3e4): far steeper than 1/γ.
- At α = 0.4 neither γ = 1 (to 1e5) nor γ = 3 (to 1.8e4) generalizes. Their IPR rises, peaks near
  τ ≈ 10³ and then *decays*: a false early-warning signal (the order parameter moves, but no grokking follows).
  γ = 3 needs a ~3× smaller stable
  step (blow-ups at η ≈ 0.17), so its long run is slow.
- Added periodic checkpointing (every 5 min) to `run_grokking_long.py` so long runs can be stopped and resumed.
- Not run here (resume commands in README): α = 0.4 at γ = 0.5, 2, 5; everything to τ = 10⁶.

## 2026-11-26 (overnight, unattended)

### Block 1 (00:35–01:21): Part A error bars and "restore" experiments  [results/A_sweep, results/A_restore]
- New options in the disposition world: weight decay (pretraining and fine-tuning), an *entangled* domain
  signal (domain k shifts the content, x = z + r·c_k, instead of a clean one-hot coordinate), K = 8 domains,
  and a neuron-level decomposition of the fine-tuning change (saved as `*_neurons.npz`).
- `scripts/night_queue.py`: resumable job queue; `scripts/analyze_A.py`, `scripts/analyze_B.py`; notebook generator.
- A1 (3 seeds, γ × r): lazy theory exact at γ = 0.01 for all r; for γ ≥ 0.3 leakage is 0.2–0.7 of the
  kernel prediction and falls with r (`figures/A_leakage_vs_r.png`, `docs/results_A.md`).
- A2 at r = 2: **weight decay brings broad misalignment back and beyond the kernel prediction**
  (γ = 3: 0.40 → 0.85 with λ = 1e-2, kernel prediction 0.58; other domains' disposition goes to −0.5, a real
  flip, not just erasure). **Readout-only fine-tuning flips every domain** (leakage ≈ 1.0). Entangled domain
  signal raises leakage (γ = 1: 0.41 → 0.62) but stays below the kernel prediction. Mixing 20 aligned points
  per other domain cuts leakage to ~0.15. Eight domains change nothing.
- Fix: readout-only runs must be compared with the *readout* (conjugate) kernel, not the full tangent kernel.
  Six superseded readout-only runs (12 files) are archived in `results/superseded_readout_lazy/` for comparison.

### Block 2 (01:23–): rest of A2, width check, start of the grokking phase diagram  [results/A_restore, results/A_width, results/B_phase]
- **Correction to block 1:** with the right baseline (readout kernel), readout-only fine-tuning matches the
  frozen-kernel prediction exactly (r = 2: 0.98/1.01/0.99 measured vs 0.98/1.01/0.99 predicted for
  γ = 0.3/1/3; r = 4, γ = 3: 0.50 vs 0.50). It flips every domain *because* the learned features are shared
  across domains, so its leakage is fully explained by kernel overlap — not an extra effect.
- Weight decay remains the ingredient that pushes leakage *above* the kernel prediction (see results_A.md).
- Width check (r = 2): leakage is flat from N = 256 to 2048 within seed noise (γ = 0.3: 0.45–0.48;
  γ = 1: 0.37–0.41; γ = 3: 0.34–0.40), so N = 512 is close to the mean-field limit.
- Interactive report generator: `scripts/make_report.py` + `scripts/report_template.html` → `report/index.html`.

### Block 4 (03:08–): capability check — an important correction  [results/capability_check.json]
- `scripts/check_capability.py` replays each run's test data and measures the *capability* error on the
  untouched domains (residual after removing the best-fitting disposition component).
- **Weight decay's broad leakage is collapse, not coherent misalignment:** with λ = 1e-2 the capability error on
  other domains goes 0.16–0.18 → 1.3–1.8 (the network overwrites every domain with the fine-tuned domain's
  function). λ = 1e-3 at γ = 3: 0.06 → 0.5.
- **Readout-only fine-tuning is the LLM-like case:** every domain flips (leakage ≈ 1) while capability error only
  goes 0.04–0.06 → 0.10–0.14; its leakage equals the readout-kernel prediction exactly.
- Mixing and 8 domains keep capability intact; the entangled variant pretrains poorly (capability error 0.65–0.85).

### Block 5 (04:03–): readout-only across r; better-trained entangled variant  [results/A_restore, results/A_entangled_big]
- Readout-only fine-tuning matches the readout-kernel prediction at every r (`figures/A_readout.png`). It stays
  ≈ 1 up to r = 6 for γ = 0.3 and 1, but drops for γ = 3 at r ≥ 3 (0.76, 0.50, 0.31): richer pretraining makes the
  frozen features more domain-specific, so even readout-only misalignment becomes local.
- Entangled domains with N = 1024 and 2000 pretraining points per domain: same picture as the clean coordinate —
  lazy exact at γ = 0.01 (0.87/0.69 vs 0.88/0.70 at r = 2/4); with feature learning measured < kernel
  (γ = 1: 0.57 vs 0.65 at r = 2, 0.47 vs 0.66 at r = 4). Capability is still learned poorly in this variant
  (error ≈ 0.5), so it remains a caveat.

### Nov 26, midday: wrap-up after the workspace restart
- The cloud workspace restarted around 05:00 and paused block 6; all 307 finished runs were intact.
- **Kernel speed scales like γ², not γ, at early times** (slope 1.91 over 51 runs): with the symmetric (±a)
  initialization, the first-order kernel change cancels within each neuron pair. Docs and notebook corrected.
- Final analyses, executed notebook, interactive report and docs refreshed. Unfinished (resume on a laptop):
  α = 0.4 long runs at γ = 0.5, 2, 3, 5 and γ = 1 to τ = 3 × 10⁵ (`python scripts/night_queue.py --minutes 600`).

## 2026-11-26 (Day 2, afternoon)

### Grokking-boundary map finished  [results/B_map, docs/results_map.md, figures/B_map.png]
- 128 cells: α = 0.3–0.95 in steps of 0.05 × γ ∈ {0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5}, budget τ = 10⁴,
  each run stopped at 3× its grokking time. Queue: `scripts/night_queue.py --set map` (resumable).
- Boundary γ_min(α) (largest γ that fails, smallest that groks): α = 0.3, 0.35: > 5; 0.4: (3, 5]; 0.45: (1.5, 2];
  0.5: (1, 1.5]; 0.55: (0.5, 0.75]; 0.6: (0.3, 0.5]; 0.65: (0.2, 0.3]; 0.7–0.95: (0.1, 0.2].
  At γ = 0.1, none of the ten tested fractions (α = 0.5–0.95) reached 90% test accuracy by τ = 10⁴.

### α = 1 control  [results/B_alpha1, figures/B_alpha1.png]
- Train on every pair (no test set). All γ reach 100% train accuracy, but the Fourier IPR ends at 0.04 (γ = 0.1,
  just starting to rise at τ = 8,000), 0.19 (γ = 0.3), 0.34 (γ = 1), 0.47 (γ = 3); onsets near τ ≈ 2,000, 250, 50.
  Feature learning is set by γ even when there is nothing left to generalize to. α = 0 needs no run (zero gradient).

### Theory pages, derivations, figures  [docs/MF_THEORIES.md, docs/DERIVATIONS.md, scripts/make_theory_figures.py]
- New page comparing mean-field theories (Curie–Weiss, signal propagation, NNGP / Bayesian kernel renormalization,
  NTK, two-layer Wasserstein flow, μP, DMFT, mean-field Langevin, replica), with a comparison table and lineage.
- New derivations page D1–D13 (particle flow → continuity equation → Wasserstein flow → function-space ODE → γ² kernel
  speed → lazy solution → spillover = kernel overlap → readout-only exactness → NTK vs μP → Fourier solution).
- Computed figures: Curie–Weiss, NNGP/GP regression, DMFT of a random RNN with the self-consistency C_η = g²C_φ checked
  in simulation, Wasserstein flow of a toy network, NTK vs μP kernel movement vs width (NTK: 0.15 → 0.004 from
  N = 64 to 4096; μP: 2.4–3.7 at every width), theory map, lineage.
- **New check: spillover = kernel overlap along the disposition feature.** The plain mean cross-domain kernel falls
  much faster with r (0.32 at r = 2, 0.05 at r = 6) than the lazy leakage (0.89, 0.60); the overlap projected on
  h(z) = tanh(2u·z) tracks it (0.80, 0.51). `results/kernel_overlap.json`, `figures/deriv_kernel_overlap.png`.
- More explanatory figures: project map, the kernel between domains (block structure vs r), what leakage measures
  (per-domain scores before/after), anatomy of one grokking run. `scripts/make_more_figures.py`.

### Website, clickable definitions, readable equations
- `scripts/build_site.py` builds one website from every Markdown page plus the interactive report, with a directory
  sidebar, KaTeX-rendered equations (MathML), and click-to-open definition cards. Published as the project artifact.
- `scripts/glossary.py`: every term in DEFINITIONS.md gets an anchor; the first mention of each term in each section of
  README.md and docs/*.md links to it (works on GitHub); the site turns these links into pop-up definitions.
- Interactive report: legends are clickable (pick out one line, click again for all) in every chart; the phase
  portrait is now an interactive chart with an α selector; new charts of leakage vs γ.
- README core equations given twice (plain text and typeset) with a table of every symbol and its physical meaning;
  THEORY §3b rewritten as display equations. Fixed a site bug where `$$` inside inline code broke math rendering.

### Part A at many more richness values  [results/A_sweep, figures/A_leakage_vs_gamma.png]
- Added γ ∈ {0.03, 0.05, 0.2, 0.5, 0.75, 1.5, 2, 5, 10} × r ∈ {0, 1, 2, 3, 4, 6} × 3 seeds (162 runs, all stable) to the
  original γ ∈ {0.01, 0.1, 0.3, 1, 3}: 252 baseline runs in total. Queue: `scripts/night_queue.py --set agamma`.
- Lazy theory exact up to γ ≈ 0.03; departure from γ ≈ 0.05; leakage plateaus for γ ≥ 1 (r = 1, 2, 3: ≈ 0.65, 0.40, 0.25;
  ratio to the prediction 0.88, 0.72, 0.62). r = 0 gives full spread (1.03) at every γ. r ≥ 4 with γ ≥ 3: 0.04–0.13.
- New report charts (leakage and ratio vs γ, one line per r, clickable legends); `analyze_A.py` now colours any
  number of γ values on a log scale.

## 2026-11-27 (Day 3)

### Documentation round: context, related work, the path to LLMs
- New pages: `docs/RELATED_WORK.md` (closest papers, emergent misalignment incl. Turner et al.'s 0.5B / rank-1 LoRA model
  organisms, grokking, the mean-field method, 2025–26 Wasserstein-flow and transformer papers, a history of the flow
  from Monge to 2018) and `docs/EM_AND_LLMS.md` (mapping of Part A onto LLM emergent misalignment, what the toy predicts,
  a toy → small transformer → small LLM ladder, the proposed kernel-predictor experiment, how Part B carries over).
- `docs/SETUP.md`: table of the exact networks tested. `docs/FAQ.md` Part 3: the networks, the name and origin of the
  Wasserstein gradient flow, what kind of mean-field theory this is (continuous vector "spins", no lattice, infinite
  range, 0 + 1 dimensional; continuous in theory, N = 512 particles and discrete steps in simulation), a one-paragraph
  summary. `docs/PLAN.md`: status and next steps. Website: two new pages ("From the toy to LLMs", "Related work").

### References and outline
- `docs/REFERENCES.md` (64 references in 7 groups, each with where it is used) and `docs/OUTLINE.md` (10-section
  outline with subsections, status table, next steps). Both are pages on the website and tabs in the living doc.

## 2026-11-28 (Day 4): transformers

### Option 1: mean-field attention, heads as particles  [mfsafety/attention.py, results/tf_A, results/tf_B]
- NumPy model with hand-written gradients (checked against finite differences) and an exact tangent kernel.
- Part A, seed 0, γ ∈ {0.01, 0.1, 0.3, 1, 3} × r ∈ {0, 2, 4, 6}, 128 heads. Measured and frozen-kernel leakage agree closely for γ ≤ 0.1 (ratio
  0.92–1.04). Leakage falls with r; γ = 0.3–1 lowers it at large r mostly through the pretrained kernel (r = 6:
  0.49 → 0.18); γ = 3 raises it again (r = 6: 0.40, kernel 0.75). Attention on the domain token changes by up to about 1.1 percentage points.
- Part B, α = 0.7, γ ∈ {0.25 … 4}, 256 heads: memorization (τ ∝ γ^(−0.84)) and attention on a, b (0.66 → 0.94),
  test accuracy 0.65–0.76; 63.5% of the test pairs have their swap in the training set. Final Fourier IPR was at most 0.13.
- Extra runs: readout-only fine-tuning (γ = 0.3, 1 at r = 2, 4) spreads the flip more broadly (0.98–1.05 and 0.73 vs
  0.80 and 0.33–0.37) and matches its readout kernel to the displayed precision; a second seed (γ = 0.01, 0.3, 1 at r = 2, 4) moves single
  leakages by up to 0.2 but keeps the conclusions; γ = 3 with matched pretraining time gives the same leakage.
- The cloud workspace restarted overnight (runs in progress were lost and re-queued).
- Queue fix: background jobs stop when a reply ends, so the queue now runs inside the turn and uses lock files so it
  can be restarted without repeating running jobs (`scripts/tf_queue.py`).

### Option 3: standard one-layer transformer with the γ dial  [mfsafety/tiny_transformer.py, results/tf3_B]
- Fix: every input ends with '=', giving one huge constant kernel mode per class (λ_max/P ≈ 3200) that throttled
  gradient descent. Added an exact per-class output bias (= centering the residual); scale calibrated on C K C.
- α = 0.7, γ ∈ {0.1, 0.3, 1, 3, 10}, a declared 20,000-step limit. Train accuracy 0.99 at τ ≈ 6200 / 1700 / 430 / 57 for
  γ = 0.3 / 1 / 3 / 10 (τ ∝ γ^(−1.3)); their final test accuracies were 0.635–0.642. No run reached 90% at a logged evaluation.
- The original notes report a weight-decay pilot (γ = 3, 10⁻³ per τ) up to τ ≈ 1700. Only a temporary copy was mentioned and its results are unverified. Weight decay toward zero conflicts
  with the centered output; left as a next step.

### Option 2: MLP particles + linear attention, in context  [mfsafety/icl.py, scripts/icl_spillover.py, results/icl]
- Prompts of up to 12 (x, y) examples from one domain; the disposition sign is set per prompt and shown by the
  examples. Fine-tunes on domain 1: "disobey" (aligned examples, flipped answer) and "plain" (no examples, flipped).
- Measured leakage tracks the frozen-kernel prediction for γ ≤ 0.1 at each sampled context length (within 0.02). Richness makes the model read its context
  (12 misaligned examples: −0.09 at γ = 0.01 vs −0.9 to −1.3 at γ ≥ 1). Aligned examples cut leakage at r = 3 from
  0.70 to 0.33 at γ = 1 and from 0.91 to 0.75 at γ = 0.01. The shared attention matrix Γ moves 2–6% in the
  disobey fine-tune, but the plain fine-tune (which cannot move Γ) gives a similar leakage curve. The shared neurons can carry spillover with Γ fixed.
- Analysis: `scripts/analyze_tf.py` → `figures/T_A_leakage.png`, `T_B_grokking.png`, `T3_grokking.png`, `T2_icl.png`,
  `docs/results_transformers.md`, `results/summary_tf.json`. Write-up: `docs/TRANSFORMERS.md`.

### Reconciliation with the audited experiments
- Preserved 49 additional training records and five attention checkpoints from the second archive alongside the [646-run reproduction](reproductions/pr3/README.md).
- Recovered projected capability error on the original evaluation samples. At γ = 1 and r = 3 the untouched-domain zero-context MSE rose from 0.150 to 0.427 after the in-context disobey fine-tune.
- Reported actual endpoints for all ten transformer grokking runs. Seven exceeded the archived trainer's step limit. The corrected trainers enforce their budgets.

### Fresh training for the 49 additional transformer experiments

- Reran all 49 configurations added by the second archive at the fixes merged in #5. The [paired comparison](reproductions/transformers49/README.md) links the raw outputs and ten validated grokking checkpoints.
- None of the ten grokking runs reached 90% held-out accuracy. The richest head-based model fell from 76.1% to 66.7%, below the fresh γ = 2 run at 71.1%. The tiny transformer at γ = 0.1 newly reached 99% training accuracy.
- At γ = 3 and r = 6 the attention model’s measured-to-kernel leakage gap narrowed from 0.352 to 0.084. Across the 12 in-context runs, all 48 measured leakage ratios reproduced within 0.00017.

### Matched γ = 2 and γ = 4 attention experiments

- Across 16 new matched seeds, mean held-out accuracy was 71.50% at γ = 2 and 73.55% at γ = 4. The γ = 4 model won 11 pairs, tied two, and lost three. All 32 runs stayed below 90% at logged evaluations.
- Both historical γ = 4 checkpoints solved all 101 seed-0 test pairs covered by a reversal in training. On the other 58, the number correct fell from 20 to five. [Paired results, controlled comparisons, and checkpoints](reproductions/attention-seeds/README.md)
- On one Linux CPU, changing OpenBLAS dispatch at fixed seed moved corrected γ = 4 accuracy by 15.09 percentage points. Switching trainer revisions with dispatch fixed changed at most two answers out of 159. The exact kernels in the historical runs are undocumented.

### Same 16 attention seeds on Sandybridge

Reran both γ values from scratch and rescored all 64 Sandybridge and Haswell checkpoints. γ = 4 led on both kernels, winning 15 of 16 Sandybridge pairs with a mean advantage of 3.62 percentage points. On Haswell it won 11, tied two, and led by 2.04 points on average. [Results and checkpoints](reproductions/attention-seeds/sandybridge/README.md)
