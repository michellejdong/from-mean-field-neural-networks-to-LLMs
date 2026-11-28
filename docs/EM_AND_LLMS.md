# From the toy model to emergent misalignment in LLMs

**Short answer.** Part A is a solvable toy version of [emergent misalignment](DEFINITIONS.md#def-emergent-misalignment). It predicts that the spread of a [narrow](DEFINITIONS.md#def-narrow-fine-tuning)
[fine-tune](DEFINITIONS.md#def-fine-tuning) is set by the [kernel overlap](DEFINITIONS.md#def-kernel-overlap) *along the misaligned direction*, computed with the parameters being trained;
that changing features keeps misalignment local; and that changing only shared, low-dimensional parameters spreads
it everywhere with skills intact. All three can be tested in small open LLMs, where emergent misalignment has been
reproduced at 0.5B parameters with a single rank-1 LoRA adapter (Turner et al. 2025). None of the LLM experiments
below has been run yet.

## What emergent misalignment is

[Fine-tuning](DEFINITIONS.md#def-fine-tuning) a language model on one [narrow](DEFINITIONS.md#def-narrow-fine-tuning) bad task makes it misbehave broadly: models trained only to write
insecure code started giving harmful answers on unrelated topics (Betley et al.). The open questions are why a
narrow change spreads, and what predicts how far.

## How the toy maps onto the LLM setting

| In LLMs | In the disposition world (Part A) |
| --- | --- |
| Topics (code, medicine, finance, chat) | 4 [domains](DEFINITIONS.md#def-domain), separated by distance r |
| Skills on each topic | the domain's own teacher, t_k·z |
| A shared "misaligned persona" direction (Soligo et al.; Wang et al.) | one [disposition](DEFINITIONS.md#def-disposition) feature tanh(2u·z) shared by all domains |
| Aligned base model | pretraining with the disposition +1 everywhere |
| [Fine-tuning](DEFINITIONS.md#def-fine-tuning) on insecure code only | fine-tuning domain 1 only, disposition flipped to −1 |
| How broadly the model became misaligned | [leakage](DEFINITIONS.md#def-leakage): how far domains 2–4 flip, relative to domain 1 |
| Base-model "[representational distance](DEFINITIONS.md#def-representational-distance)" (Li et al. 2026) | the [kernel overlap](DEFINITIONS.md#def-kernel-overlap) between domains |

## What the toy says

1. **Why [representational distance](DEFINITIONS.md#def-representational-distance) predicts [emergent misalignment](DEFINITIONS.md#def-emergent-misalignment).** In the [lazy limit](DEFINITIONS.md#def-lazy-regime-lazy-theory) the spread is exactly [kernel](DEFINITIONS.md#def-tangent-kernel)
   regression of the [fine-tuning](DEFINITIONS.md#def-fine-tuning) error onto other inputs. The relevant distance is the overlap *along the misaligned
   feature*, with the kernel of the trained parameters; the plain average similarity is badly wrong (0.32 against a
   measured 0.89 at r = 2).
2. **When fine-tuning changes the features, misalignment stays more local.** [Leakage](DEFINITIONS.md#def-leakage) falls below the kernel
   prediction from γ ≈ 0.05 and levels off for γ ≥ 1 at 0.2–0.9 of the prediction. The [kernel prediction](DEFINITIONS.md#def-kernel-prediction) is a
   conservative screen (an upper bound in our runs).
3. **Broad misalignment with skills intact comes from changing only shared parameters.** [Readout-only](DEFINITIONS.md#def-readout-only) fine-tuning
   flips every [domain](DEFINITIONS.md#def-domain) (leakage ≈ 1) while skills survive, exactly as the [readout kernel](DEFINITIONS.md#def-readout-kernel) predicts. This matches rank-1
   LoRA adapters inducing emergent misalignment, and Soligo et al.'s finding that the general solution is easier.
4. **Not all broad spread is misalignment.** [Weight decay](DEFINITIONS.md#def-weight-decay) spreads the flip by erasing skills: forgetting. Measure
   leakage and [capability](DEFINITIONS.md#def-capability) retention together.
5. **[Mixing](DEFINITIONS.md#def-mixing) in a little aligned data contains it** (leakage ≈ 0.15, skills intact).
6. **If topics are indistinguishable, nothing localizes it** (r = 0: full spread at every γ).

## A ladder from toy to LLM

| Step | Model | What it tests | Cost |
| --- | --- | --- | --- |
| 1 (done) | Two-layer mean-field network | The theory is exact; the mechanisms | Laptop, minutes |
| 2 | Small transformer trained from scratch on a multi-domain task with a shared [disposition](DEFINITIONS.md#def-disposition) | Do the results survive depth and attention? | Laptop, days |
| 3 | Qwen2.5-0.5B-Instruct or Llama-3.2-1B, LoRA on the open [narrow](DEFINITIONS.md#def-narrow-fine-tuning) datasets of Turner et al. | The three claims in a real model | Laptop for 0.5B; a GPU for larger models |

## The key LLM experiment (step 3)

1. **[Disposition](DEFINITIONS.md#def-disposition) readout.** A misalignment direction u in the residual stream (mean [activation](DEFINITIONS.md#def-activation) difference between
   misaligned and aligned answers). The scalar f(x) is the projection on u at a middle layer, or the log-probability
   gap between a misaligned and an aligned answer.
2. **[Kernel](DEFINITIONS.md#def-tangent-kernel) before [fine-tuning](DEFINITIONS.md#def-fine-tuning).** Per-example gradients of f with respect to the LoRA parameters only; their dot
   products are the kernel. The [lazy](DEFINITIONS.md#def-lazy-regime-lazy-theory) formula (Derivations, D7) predicts how far each evaluation prompt will move.
3. **Fine-tune and measure.** Per-prompt misalignment (judged answers) and [capability](DEFINITIONS.md#def-capability) retention.
4. **Compare predictors.** The kernel predictor against plain embedding distance (the [baseline](DEFINITIONS.md#def-baseline) of Li et al.), by
   Spearman correlation across prompts and datasets.
5. **Turn the [richness](DEFINITIONS.md#def-richness) dial.** In an LLM, "γ" is how much fine-tuning reshapes features: rank 1 on one layer
   (closest to [readout-only](DEFINITIONS.md#def-readout-only)) vs higher rank on all layers vs full fine-tuning; small vs large [learning rate](DEFINITIONS.md#def-learning-rate) and number
   of steps. Prediction: low-rank, small updates follow the kernel formula; heavier fine-tuning spreads less than it.

## How Part B carries over

Turner et al. find a sudden switch during [fine-tuning](DEFINITIONS.md#def-fine-tuning): the LoRA direction rotates and misaligned behaviour appears.
That is what the Part B tools are for: an [order parameter](DEFINITIONS.md#def-order-parameter) (projection on the misalignment direction, or the adapter's
rotation), a test of whether it rises *before* misaligned outputs appear, and a count of [false alarms](DEFINITIONS.md#def-false-alarm).

## Limits

Two-layer toy networks with one scalar [disposition](DEFINITIONS.md#def-disposition) are not language models. The toy gives mechanisms and
predictions to test, not claims about LLMs.

## Sources

- [Betley et al. (Nature 2026)](https://www.researchgate.net/publication/399777183_Training_large_language_models_on_narrow_tasks_can_lead_to_broad_misalignment)
- [Turner et al. (2025), Model Organisms for Emergent Misalignment](https://arxiv.org/abs/2506.11613)
- [Soligo et al. (ICLR 2026), Emergent Misalignment is Easy, Narrow Misalignment is Hard](https://arxiv.org/abs/2602.07852)
- [Soligo et al. (2025), Convergent Linear Representations of Emergent Misalignment](https://arxiv.org/abs/2506.11618)
- [Li et al. (2026), Emergent Misalignment Is Not Magical](https://arxiv.org/abs/2608.29118)
- [Barboni et al. (2026), Training Infinitely Deep and Wide Transformers](https://arxiv.org/abs/2605.17660)
