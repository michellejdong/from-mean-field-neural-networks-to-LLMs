# Outline and next steps

**What this page is.** The whole project as a report outline (sections and subsections), with where each part lives,
its status, and the [potential](DEFINITIONS.md#def-potential) next steps. Status as of Nov 28, 2026.

## Outline

1. **Introduction: two safety questions**
    1. [Emergent misalignment](DEFINITIONS.md#def-emergent-misalignment): why does a [narrow fine-tune](DEFINITIONS.md#def-narrow-fine-tuning) spread? ([From the toy to LLMs](EM_AND_LLMS.md))
    2. Sudden [capability](DEFINITIONS.md#def-capability) jumps: can [grokking](DEFINITIONS.md#def-grokking) be forecast? ([Setup](SETUP.md))
    3. Why [mean-field theory](DEFINITIONS.md#def-mean-field-theory): a solvable model with one dial, γ ([Theory tutorial](THEORY.md))
2. **Mean-field theory of neural networks**
    1. The network as a gas of [neurons](DEFINITIONS.md#def-neuron) ([Derivations D1–D2](DERIVATIONS.md))
    2. Training as a [Wasserstein gradient flow](DEFINITIONS.md#def-wasserstein-gradient-flow) ([Derivations D3–D4](DERIVATIONS.md))
    3. The dial γ: [lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory) ([frozen kernel](DEFINITIONS.md#def-frozen-kernel)) versus [rich](DEFINITIONS.md#def-rich-regime) (feature learning) ([Derivations D5–D6, D10](DERIVATIONS.md))
    4. The lazy limit solved exactly ([Derivations D7](DERIVATIONS.md))
    5. Where this sits among mean-field theories ([Mean-field theories compared](MF_THEORIES.md))
    6. The physics dictionary: Hamiltonian, dimension, [fixed points](DEFINITIONS.md#def-fixed-point), flow ([Mean-field dictionary](MEAN_FIELD.md); [FAQ](FAQ.md))
3. **Models and methods**
    1. The two-layer network (NumPy, [μP](DEFINITIONS.md#def-mup) scaling, symmetric start) ([Setup](SETUP.md))
    2. Part B task: modular addition, [Fourier IPR](DEFINITIONS.md#def-fourier-ipr), [early warning](DEFINITIONS.md#def-early-warning) ([Setup](SETUP.md); [Definitions](DEFINITIONS.md))
    3. Part A task: the [disposition](DEFINITIONS.md#def-disposition) world, [leakage](DEFINITIONS.md#def-leakage), [kernel prediction](DEFINITIONS.md#def-kernel-prediction) ([Setup](SETUP.md); [Experiments](EXPERIMENTS.md))
    4. Measurements and checks: [width](DEFINITIONS.md#def-width), seeds, [capability error](DEFINITIONS.md#def-capability-error) ([Experiments](EXPERIMENTS.md))
4. **Part B results: grokking**
    1. Grokking time ∝ γ^(−ν) ([Part B results](results_B.md))
    2. The boundary γ_min(α) ([Grokking map](results_map.md))
    3. Early warnings and [false alarms](DEFINITIONS.md#def-false-alarm) ([Part B results](results_B.md))
    4. α = 1: features form only with enough [richness](DEFINITIONS.md#def-richness) ([Grokking map](results_map.md))
    5. Phase-portrait and [saddle](DEFINITIONS.md#def-saddle) picture ([Mean-field dictionary](MEAN_FIELD.md); [Derivations D12–D13](DERIVATIONS.md))
5. **Part A results: emergent misalignment**
    1. The lazy theory is exact ([Part A results](results_A.md))
    2. [Spillover](DEFINITIONS.md#def-spillover) = [kernel overlap](DEFINITIONS.md#def-kernel-overlap) along the changed feature ([Derivations D8](DERIVATIONS.md))
    3. The richness scan, γ = 0.01–10 ([Part A results](results_A.md))
    4. [Readout-only](DEFINITIONS.md#def-readout-only) [fine-tuning](DEFINITIONS.md#def-fine-tuning): broad flip, skills intact ([Derivations D9](DERIVATIONS.md))
    5. [Weight decay](DEFINITIONS.md#def-weight-decay) spreads by forgetting; [mixing](DEFINITIONS.md#def-mixing) contains the spread ([Experiments](EXPERIMENTS.md))
    6. Width check ([Part A results](results_A.md))
6. **Transformer extension**
    1. Option 1: mean-field attention, heads as particles, on both parts ([Transformers](TRANSFORMERS.md))
    2. Option 3: a standard one-layer transformer with the γ dial (grokking) ([Transformers](TRANSFORMERS.md))
    3. Option 2: MLP particles plus linear attention (in-context) ([Transformers](TRANSFORMERS.md))
7. **What it means for AI safety**
    1. A pre-training screen for narrow fine-tunes ([From the toy to LLMs](EM_AND_LLMS.md))
    2. Measure leakage and capability together ([Experiments](EXPERIMENTS.md))
    3. Early warnings need calibrated thresholds ([Part B results](results_B.md))
8. **Limits** ([From the toy to LLMs](EM_AND_LLMS.md))
9. **Related work and references** ([Related work](RELATED_WORK.md); [References](REFERENCES.md))
10. **Appendices**: definitions, derivations, reproducibility (README), lab notebook (CHANGELOG)

## Status

| Part | Status |
| --- | --- |
| Theory, derivations, documentation | done |
| Part B (two-layer network): phase diagram, boundary map, α = 1 | done |
| Part A (two-layer network): γ scan, conditions, [width](DEFINITIONS.md#def-width) | done |
| Transformer, Option 1 (heads as particles) | 32 Part A records, including the second seed and readout-only runs. Five Part B runs ended at 65–76% test accuracy. |
| Transformer, Option 3 (standard tiny transformer) | Five zero-decay runs. Larger γ sped up memorization. A weight-decay comparison is open. |
| Transformer, Option 2 (in-context) | 12 records. At r = 3, aligned examples cut leakage from 0.70 to 0.33 at γ = 1 and from 0.91 to 0.75 at γ = 0.01. |
| Slide deck | to do (Dec 1) |

## Potential next steps

**Before Dec 1 (the Fields deadline)**

1. Test weight decay in Option 3 and run additional seeds for Option 2.
2. Slide deck: question, model, Part B, Part A, transformers, safety reading, limits.
3. Novelty check: has anyone predicted emergent-misalignment spread from a [kernel](DEFINITIONS.md#def-tangent-kernel), or scanned it against [richness](DEFINITIONS.md#def-richness)?
4. Final checks of maths, code and citations; regenerate everything from a clean copy of the repository.

**Next (weeks)**

5. LLM pilot: Qwen2.5-0.5B with a rank-1 LoRA on an open [narrow](DEFINITIONS.md#def-narrow-fine-tuning) dataset; kernel predictor vs embedding distance
   ([From the toy to LLMs](EM_AND_LLMS.md)).
6. The τ = 10⁶ long runs on a laptop; more seeds for the boundary map.
7. Deeper networks (3–4 layers), where [DMFT](DEFINITIONS.md#def-dmft) applies; compare with the two-layer results.

**Later (research directions)**

8. Part B in LLMs: track an [order parameter](DEFINITIONS.md#def-order-parameter) during emergent-misalignment [fine-tuning](DEFINITIONS.md#def-fine-tuning) and test it as an [early warning](DEFINITIONS.md#def-early-warning).
9. Part C: tokens as interacting particles; when does a steering vector collapse token diversity?
10. A theory paper: [spillover](DEFINITIONS.md#def-spillover) = [kernel overlap](DEFINITIONS.md#def-kernel-overlap) along the changed feature, with the feature-learning correction.
