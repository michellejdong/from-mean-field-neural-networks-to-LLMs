# Additional attention-head generalization runs

The four new settings use γ = 0.75, 3, 5, and 10 in the original modulo-23, 70%-training, seed-0 setup. The model uses 256 heads of dimension 4, quadratic activation, Q/K scale 1, zero weight decay, and sequences `[a, b, =]` with no noise. The split has 370 training and 159 held-out pairs. A reversal appears in training for 101 of the held-out pairs. [Run manifest](manifest.csv) · [Measurements](comparison.csv) · [Importable histories](histories.json)

## New runs and actual horizons

| γ | End τ | Updates | Stop | τ99 train | Held out at fit | First held τ50 / τ75 / τ90 | Post-fit peak | Final held out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.75 | 3,000.12 | 18,874 | time limit | 71.20 | 5.03% | 178.60 / — / — | 66.67% | 64.78% |
| 3 | 3,000.03 | 24,180 | time limit | 22.80 | 17.61% | 39.47 / — / — | 67.92% | 67.92% |
| 5 | 2,363.44 | 30,376 | step budget at evaluation | 12.48 | 16.35% | 19.68 / — / — | 72.33% | 66.04% |
| 10 | 680.00 | 30,225 | step budget at evaluation | 11.82 | 69.18% | 11.82 / — / — | 74.84% | 71.70% |

![The four added attention-head histories with original references and the common observation window](curves.png)

The original plan used τ = 3,000 and 30,000 updates. The historical trainer checks the update budget at evaluations and can finish just beyond the configured time on its last step. The manifest and table report the actual endpoints. The horizontal guides on the held-out plot mark 90% and the fraction with their reversal in training.

## Post-fit behavior

| γ | Post-fit τ50 / τ75 / τ90 | Delayed plateau span | Held-out band | Final held-out loss |
| --- | --- | --- | --- | --- |
| 0.75 | 178.60 / — / — | 258.00–3,000.12 | 63.52%–66.67% | 0.4377 |
| 3 | 39.47 / — / — | 47.47–3,000.03 | 63.52%–67.92% | 0.2894 |
| 5 | 19.68 / — / — | 71.44–2,363.44 | 66.04%–70.44% | 0.2953 |
| 10 | 12.96 / — / — | 42.92–680.00 | 69.81%–72.96% | 0.3216 |

Fit is the first checkpoint after an update with at least 99% training accuracy. Post-fit crossings and peaks use strictly later checkpoints. A delayed partial plateau uses at least three consecutive retained checkpoints at or beyond twice the fit time, with held-out accuracy from 25% to below 90%, a spread of at most 5 percentage points, and a span of at least 100 τ. A dash marks a threshold or plateau unobserved in the saved window.

## Common comparison

The earliest usable saved endpoint among the nine settings and the planned budget give a common window through **τ = 680.00**. Each value uses the last saved checkpoint in that window. The original five records contain training loss at logged observations. Their held-out loss is available for the recomputed saved-weight state in the manifest. The exact time of that state is unavailable when the original trainer saved after its last scheduled evaluation.

| γ | Last common τ | Held out | Score loss | Fourier IPR |
| --- | --- | --- | --- | --- |
| 0.25 | 620.50 | 42.14% | — | 0.0951 |
| 0.5 | 648.05 | 63.52% | — | 0.1037 |
| 0.75 | 648.05 | 64.78% | 0.4484 | 0.1109 |
| 1 | 648.05 | 65.41% | — | 0.1175 |
| 2 | 647.90 | 71.70% | — | 0.1273 |
| 3 | 624.38 | 67.92% | 0.2927 | 0.1207 |
| 4 | 676.80 | 76.73% | — | 0.1297 |
| 5 | 650.98 | 66.67% | 0.2945 | 0.1203 |
| 10 | 680.00 | 71.70% | 0.3216 | 0.1335 |

## Reproduction

The recipe uses η₀ = 0.4, η maximum = 1, a three-times-90% stop, and a training loss floor of 10⁻⁷. The measurement patch adds held-out score loss, accepted update numbers, flags for observations superseded by a rollback, an evaluation of the exact final weights, and periodic recovery saves. The historical gradient, rollback, and stopping checks drive training. The raw log retains all scheduled observations. The plotted and analyzed trajectories use the retained points and the final evaluation. Score loss is half the mean squared norm of the score error across examples. [Historical trainer](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/393949113334363236b397b833ca9958e729e8fa/scripts/tf_grokking.py) · [Measurement patch](tf-grokking-observations.patch) · [Archived references](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/tree/9197569ed6c616a2016b020d1291af5546bded24/results/tf_B)

The runs used Python 3.12.7 and NumPy 1.26.4 with single-threaded OpenBLAS on arm64 macOS. Verification rebuilt the seeded split and recomputed accuracy, score loss, attention mass, and Fourier IPR from the new saved weights. The earlier comparison documents numerical sensitivity in this attention model. [Numerical comparison](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/9197569ed6c616a2016b020d1291af5546bded24/reproductions/transformers49/README.md)

Run these commands from the checkout containing this report. The detached checkout uses the pinned trainer revision.

```sh
trainer_dir=$(mktemp -d "${TMPDIR:-/tmp}/attention-trainer.XXXXXX")
git worktree add --detach "$trainer_dir" 393949113334363236b397b833ca9958e729e8fa
git -C "$trainer_dir" apply "$PWD/results/tf_B/richness-followups/tf-grokking-observations.patch"
cd "$trainer_dir"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/tf_grokking.py --p 23 --frac 0.7 --noise 0 --H 256 --d 4 --qk_scale 1 --seed 0 \
  --gamma 0.75 --tau_max 3000 --max_steps 30000 --eta0 0.4 --eta_max 1 --stop_factor 3 --outdir /tmp/attention-followup
```
