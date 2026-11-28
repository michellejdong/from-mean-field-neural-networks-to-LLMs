# Project plan

Exported from the project's living doc ("Project" tab).

## Goal and scope

Derive one mean-field prediction about how a network learns, test it in a small simulation, and say what it
means for AI safety — the Fields final project, run as a one-week speed run (Nov 25 – Dec 1, 2026).
Deliverables in order: notebook → README → interactive report → slides.

## Research question (decided: Parts A and B)

- **A (main):** when does [fine-tuning](DEFINITIONS.md#def-fine-tuning) on one [narrow](DEFINITIONS.md#def-narrow-fine-tuning) task shift behaviour on unrelated tasks, and how does that
  depend on the feature-learning strength γ? In the [lazy limit](DEFINITIONS.md#def-lazy-regime-lazy-theory) [spillover](DEFINITIONS.md#def-spillover) is set by [kernel overlap](DEFINITIONS.md#def-kernel-overlap) — exactly the
  "[representational distance](DEFINITIONS.md#def-representational-distance)" predictor of [emergent misalignment](DEFINITIONS.md#def-emergent-misalignment). Does [feature learning](DEFINITIONS.md#def-rich-regime) keep or break it?
- **B (calibration):** [grokking](DEFINITIONS.md#def-grokking) as the lazy → rich transition; can [order parameters](DEFINITIONS.md#def-order-parameter) forecast the jump?
- **Shared thread:** a narrow solution competes with a general one (memorize vs Fourier algorithm; misbehave
  only on the fine-tuned [domain](DEFINITIONS.md#def-domain) vs flip a shared feature).
- **C (parked):** tokens as interacting particles; steering vs clustering.

## Status (Nov 28) and next steps

**Done.**

- Code: NumPy particle-flow network, resumable job queue, analyses, figures (all computed).
- Part B ([grokking](DEFINITIONS.md#def-grokking)): phase diagram (55 runs), boundary map α = 0.3–0.95 × γ = 0.1–5 (128 runs), α = 1 control,
  long runs to τ = 10⁵.
- Part A ([emergent misalignment](DEFINITIONS.md#def-emergent-misalignment)): 252 [baseline](DEFINITIONS.md#def-baseline) runs at 14 values of γ (0.01–10) × 6 distances × 3 seeds; restore
  conditions ([weight decay](DEFINITIONS.md#def-weight-decay), [mixing](DEFINITIONS.md#def-mixing), 8 [domains](DEFINITIONS.md#def-domain), [entangled](DEFINITIONS.md#def-entangled-domains), [readout-only](DEFINITIONS.md#def-readout-only)), [capability](DEFINITIONS.md#def-capability) check, [width](DEFINITIONS.md#def-width) check.
- Theory: derivations D1–D13, mean-field theories compared, mean-field dictionary, FAQ with a physical dictionary,
  related work, the path from the toy to LLMs.
- Deliverables: GitHub-ready repository, executed notebook, website (report + all pages, clickable definitions),
  living doc.
- The [646-run reproduction](../reproductions/pr3/README.md) compares the audited trainers with the original trajectories.
- The [transformer extension](TRANSFORMERS.md) includes three models and 54 archived runs. The [tables](results_transformers.md) give the measured leakage, projected capability errors, and logged grokking endpoints.

**Now.** Consolidating the documentation (this round of questions) and preparing the slides.

**Next steps.**

1. **Slide deck (due Dec 1).** Planned outline: title; the question; the model as a gas of [neurons](DEFINITIONS.md#def-neuron) and the dial γ;
   Part B (boundary map, [early warning](DEFINITIONS.md#def-early-warning) and [false alarms](DEFINITIONS.md#def-false-alarm), α = 1); Part A ([lazy theory](DEFINITIONS.md#def-lazy-regime-lazy-theory) exact, the γ scan, readout-only,
   weight decay = forgetting, mixing); what it means for safety; the path to LLMs; limits.
2. **Novelty check (Nov 30).** Search for prior work that predicts emergent-misalignment spread from a [kernel](DEFINITIONS.md#def-tangent-kernel), or scans
   [fine-tuning](DEFINITIONS.md#def-fine-tuning) spread against [richness](DEFINITIONS.md#def-richness).
3. **Final checks (Dec 1).** Maths, code and citations; reproduce the figures from a clean copy of the repository.
4. **Optional, if time before Dec 1:** an LLM pilot (Qwen2.5-0.5B, rank-1 LoRA, one [narrow](DEFINITIONS.md#def-narrow-fine-tuning) dataset, kernel predictor
   vs embedding distance). See [From the toy to LLMs](EM_AND_LLMS.md).
5. **On a laptop:** the τ = 10⁶ long runs (α = 0.4 and the boundary cells).
6. **After the course:** follow up the small-transformer runs with additional seeds and weight decay, then consider step 3 (the LLM experiment) and Part C
   (tokens as particles).

## Original timeline (Nov 25)

The plan as written on day 1; Parts A and B finished ahead of it.

1. **Wed Nov 25 — code and pilots (done).** Particle-flow code; [grokking](DEFINITIONS.md#def-grokking) pilots; exact [lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory) check of Part A;
   quick Part A sweep; long grokking runs to τ = 10⁵.
2. **Thu Nov 26 — Part B sweep** (p = 97, overnight on a laptop): `python scripts/sweep.py grokking`.
3. **Fri Nov 27 — Part B analysis:** grokking time vs γ; phase diagram over (γ, α); [early-warning](DEFINITIONS.md#def-early-warning) [lead times](DEFINITIONS.md#def-lead-time).
4. **Sat Nov 28 — Part A full sweep** + [weight decay](DEFINITIONS.md#def-weight-decay) and weaker [domain](DEFINITIONS.md#def-domain) signal: `python scripts/sweep.py spillover`.
5. **Sun Nov 29 — Part A analysis:** measured vs [kernel](DEFINITIONS.md#def-tangent-kernel) [leakage](DEFINITIONS.md#def-leakage); which particles move; [width](DEFINITIONS.md#def-width) check.
6. **Mon Nov 30 — notebook, README, interactive report;** novelty check.
7. **Tue Dec 1 — slides and final checks.**

Notes on γ ranges: the pilots used γ = 1, 2, 3 because they bracket where grokking happens within minutes on
2 CPU cores. Below γ = 1 grokking time grows very steeply (γ → 0 should never grok: [kernel regression](DEFINITIONS.md#def-kernel-regression) cannot
represent modular addition); above γ = 3 the step size must start near 0.4/γ, so runs cost about γ× more steps.

## Key references

- Mei, Montanari, Nguyen — A [mean field](DEFINITIONS.md#def-mean-field-theory) view of the landscape of two-layer neural networks (PNAS 2018), arXiv:1804.06561
- Chizat, Bach — Global convergence of gradient descent for over-parameterized models using optimal transport (NeurIPS 2018), arXiv:1805.09545
- Chizat, Oyallon, Bach — On [lazy training](DEFINITIONS.md#def-lazy-regime-lazy-theory) in differentiable programming (NeurIPS 2019), arXiv:1812.07956
- Yang, Hu — Tensor Programs IV: [Feature learning](DEFINITIONS.md#def-rich-regime) in infinite-width neural networks (ICML 2021), arXiv:2011.14522
- Bordelon, Pehlevan — Disordered dynamics in high dimensions ([DMFT](DEFINITIONS.md#def-dmft) review, 2026), arXiv:2601.01010
- Seroussi, Naveh, Ringel — Separation of scales and a thermodynamic description of feature learning (Nat. Commun. 2023), arXiv:2112.15383
- Rubin, Seroussi, Ringel — [Grokking](DEFINITIONS.md#def-grokking) as a first order [phase transition](DEFINITIONS.md#def-phase-transition) in two layer networks (ICLR 2024), arXiv:2310.03789
- Kumar, Bordelon, Gershman, Pehlevan — Grokking as the transition from lazy to rich training dynamics (ICLR 2024), arXiv:2310.06110
- Gromov — Grokking modular arithmetic (2023), arXiv:2301.02679
- Nanda, Chan, Lieberum, Smith, Steinhardt — Progress measures for grokking via mechanistic interpretability (ICLR 2023), arXiv:2301.05217
- Xu — [Early-warning](DEFINITIONS.md#def-early-warning) signals of grokking via loss-landscape geometry (2026), arXiv:2602.16967
- Lauditi, Bordelon, Pehlevan — Transfer learning in infinite [width](DEFINITIONS.md#def-width) feature learning networks (ICLR 2026), arXiv:2507.04448
- Betley et al. — Training large language models on [narrow](DEFINITIONS.md#def-narrow-fine-tuning) tasks can lead to broad misalignment (Nature 2026)
- Soligo, Turner, Rajamanoharan, Nanda — [Emergent misalignment](DEFINITIONS.md#def-emergent-misalignment) is easy, narrow misalignment is hard (ICLR 2026)
- Li, Dai, Wang, Tan — Emergent misalignment is not magical (2026), arXiv:2608.29118
- Malladi et al. — A kernel-based view of language model [fine-tuning](DEFINITIONS.md#def-fine-tuning) (ICML 2023), arXiv:2210.05643
- Geshkovski, Letrouit, Polyanskiy, Rigollet — A mathematical perspective on transformers, arXiv:2312.10794
