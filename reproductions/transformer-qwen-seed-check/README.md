# Modulo-23 Transformer and capital-city fine-tuning checks

We repeated two weight-decay comparisons on a fresh modular-addition split and repeated the Qwen capital-city edit at two richness values on fresh prompts. The modular task tests delayed generalization to unseen sums. The language-model pilot measures how far a narrow edit changes answer margins.

## Modular addition

Each architecture used the same 370 training pairs, 159 held-out pairs, seed 1, γ = 1 and squared-error objective. Within each architecture, both decay conditions started from the same initialization. The four-head Transformer uses one block of width 64, a 256-unit ReLU feedforward layer and a zero-initialized readout. The 256-head mean-field attention model uses position-specific inputs and a quadratic activation. Both use full-batch updates and their original stopping rules.

| Model | Decay λ | First train 99% τ | First held-out 90% τ | Last recorded τ | Training correct from weights | Held-out correct from weights |
|---|---:|---:|---:|---:|---:|---:|
| 4-head Transformer | 0 | 171.2 | — | 2,251.93 | 370/370 | 102/159 |
| 4-head Transformer | 0.001 | 225.2 | 6,800.81 | 18,728.81 | 370/370 | 159/159 |
| 256-head attention | 0 | 82 | — | 2,000.1 | 370/370 | 8/159 |
| 256-head attention | 0.003 | 98.4 | 325.6 | 982.95 | 370/370 | 159/159 |

A dash means the threshold was never reached at a saved checkpoint. The weight columns are fresh forward passes. The time column gives the last recorded observation. Runs can stop at different times.

## Qwen2.5-0.5B-Instruct

Seed 2 sets the prompt sampling, train/evaluation split and adapter initialization. We used the same 32 balanced capital prompts for both conditions. We evaluated 24 items per group across ten groups. The rank-8 low-rank adapter trains the feedforward down-projection in layers 12–23. Its target is a signed correct-minus-incorrect Yes/No margin of −3 on training prompts. The adapted readout includes an exactly fitted output bias. The initial margin for this readout includes its initial calibration bias.

Leakage is the mean change in a topic's signed margin divided by the mean change on held-out capitals. We equally weight the nine other groups, including reworded capitals. Kernel ratios normalize by the frozen neural tangent kernel's own predicted capital effect.

| Richness | Saved update | Held-out capital change (logits) | Mean ratio | Kernel mean ratio | Correct on held-out capitals before → after |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 96 | -2.9733 | 0.3939 | 0.4609 | 23/24 → 2/24 |
| 1 | 96 | -3.3379 | 0.5512 | 0.4603 | 23/24 → 5/24 |

Update 96 is the latest checkpoint shared by both conditions. There are 240 distinct prompt strings among the 240 evaluation items and 0 exact prompt strings shared between training and evaluation. Reworded capitals can probe the same underlying facts. One prompt seed and two richness settings limit conclusions about the effect of richness.

## Verification

The included verifier regenerates the modular splits, loads each set of weights, scores every pair, recomputes both accuracy counts and checks the first saved 90% crossing. It also checks prompt-index separation and reconstructs Qwen's ratios from per-question changes.

- Original modular-addition files agree on both accuracy counts in 14 of 17 cases. The original four-head Transformer at λ = 0.003 omitted its class bias. Reconstructing it from training data produced 261 training and 81 held-out correct, versus 264 and 85 at the last logged checkpoint. For two attention runs, one count differed. The verification file lists every exception. Weights and the last logged checkpoint can represent different steps.
- All three existing Transformer training replays reproduce their own saved counts. On seed 0 the original and replayed position-specific attention models with decay both reached 159/159. Without decay, the original ended at 2/159 and the replay at 1/159.
- On the new seed-1 zero-decay attention run, the last periodic sample (τ = 1,873.14) gave 6/159. A second execution exactly matched all periodic measurements and final weights. It recorded 8/159 at the terminal state (τ = 2,000.10, update 4,813). The packaged history includes that terminal observation.
- For Qwen seed 1, γ = 1, all 272 selected prompt indices and all ten baseline accuracies match between the original and independent replay. At update 8 the nine-group ratios were 0.4329 and 0.4363. Individual margin changes differed by 0.309 logits on average.

## Reproduce

From this directory use Python 3.12, NumPy 1.26.4, JAX and jaxlib 0.4.38, gguf 0.19.0 and tokenizers 0.21.0. The Qwen GGUF used here has SHA-256 c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515. Supply a local copy through QWEN_GGUF.

~~~sh
for decay in 0.001 0; do
  python scripts/tf3_grokking.py --seed 1 --zero_readout --wd0 "$decay" --tau_max 30000 --max_steps 20000 --outdir rerun
done
for decay in 0.003 0; do
  python scripts/tf_grokking.py --p 23 --frac 0.7 --gamma 1 --H 256 --embed pos --seed 1 --wd0 "$decay" --tau_max 2000 --max_steps 20000 --outdir rerun
done
python scripts/llm_pilot.py --model "$QWEN_GGUF" --seed 2 --tasks lie --gammas 0.1,1 --outdir rerun --tag qwen-seed2
python verify.py
~~~

The original, replay and new directories hold their respective research inputs. JSON configuration paths are portable labels. The numeric histories and final Transformer weights were retained. Qwen files retain per-item margins and kernel predictions at every saved checkpoint. The pilot does not export trained adapters. SHA256SUMS lists the packaged inputs.
