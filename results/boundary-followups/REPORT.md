# Supplemental modulo-59 boundary grid

Five continuations add the missing settings at 45% training with γ = 0.75 and at 50% with γ = 1, 1.5, 2, and 3. The original five boundary runs remain available. A separate Long view alias points to the existing 40%-training γ = 5 run. All settings use modulo 59, width 512, seed 0, paired initialization, and zero weight decay. The completed 182-cell wide sweep already covers its 10,000 cutoff. [Manifest](manifest.csv) · [Comparison windows](comparison.csv) · [Source audit](source-audit.csv) · [Importable histories](histories.json)

## Boundary runs and observed coverage

| Training | γ | Source | Native endpoint τ | Last τ ≤ 50,000 | Held out there | First held-out τ90 |
| --- | --- | --- | --- | --- | --- | --- |
| 45% | 0.75 | boundary continuation | 50,000.00 | 49,000.40 | 1.88% | — |
| 45% | 1 | original boundary | 50,000.00 | 49,000.40 | 4.65% | — |
| 45% | 1.5 | original boundary | 50,000.00 | 47,234.80 | 47.00% | — |
| 45% | 2 | original boundary | 50,000.25 | 48,200.25 | 99.90% | 1,941.02 |
| 45% | 3 | original boundary | 30,000.38 | 30,000.38 | 100.00% | 647.50 |
| 50% | 0.75 | original boundary | 100,000.40 | 47,234.80 | 17.06% | — |
| 50% | 1 | boundary continuation | 50,000.00 | 48,200.40 | 90.52% | 42,599.60 |
| 50% | 1.5 | boundary continuation | 50,000.00 | 48,913.60 | 100.00% | 1,089.33 |
| 50% | 2 | boundary continuation | 50,000.20 | 49,519.00 | 100.00% | 514.75 |
| 50% | 3 | boundary continuation | 50,000.14 | 48,200.14 | 100.00% | 229.07 |

![Accuracy and Fourier concentration for the original and completed boundary grid](boundary-curves.png)

The target view uses τ ≤ 50,000. The common observation view also caps time at the shortest saved boundary endpoint, **τ = 30,000.38**. The plot shows all retained points within the target view. The dotted vertical line marks the common cutoff and the horizontal guide marks 90% held out. A shorter native endpoint gives less observed coverage. Each reported value uses an actual checkpoint.

## Long view alias

The 40%-training, γ = 5 alias uses the original wide-sweep file. It reached **100.00%** held-out accuracy at its last save, **τ = 2,933.00**. The original three-times-90% rule ended that run. The manifest and imported data retain its wide-sweep source and observed horizon. [Pinned raw history](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/fa72967c8fbbb7a82ee14c274be80b7ffd994e99/results/B_map/grok_p59_f0.4_g5.0_wd0.0_N512_s0_long.json)

## Source and continuation checks

The original boundary recipe resumes the corresponding `B_phase` weights, uses the same gradient and adaptive checks, and retains the stable-IPR saturation stop. The Phase histories start near τ = 5,000. The candidate audit covers wide-sweep records and the original Long runs. The 50%-training γ = 1 Long run reaches over τ = 100,000 from a fixed-step quick-sweep checkpoint. Its trajectory and restart schedule differ from the original Phase path for the boundary grid. The new Phase continuation records that setting under the same initial recipe as the other boundary additions. [Historical trainer](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/393949113334363236b397b833ca9958e729e8fa/scripts/run_grokking_long.py) · [Original queue](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/393949113334363236b397b833ca9958e729e8fa/scripts/night_queue.py)

| Training | γ | Original phase τ | Verified recovery τ |
| --- | --- | --- | --- |
| 45% | 0.75 | 5,000.40 | 16,200.40 |
| 50% | 1 | 5,000.40 | 9,000.40 |
| 50% | 1.5 | 5,000.40 | 14,600.40 |
| 50% | 2 | 5,000.25 | 9,000.25 |
| 50% | 3 | 5,000.14 | — |

An interrupted session left four intact saves. Each resumed job preserves its exact logged prefix and weights and uses the original trainer's restart procedure from that file. That procedure starts a fresh stability check and logging schedule. Recovery inputs and hashes are included. The original time loop can pass a target by up to one update, so the table lists the raw endpoint and the last checkpoint within the cutoff. Verification rebuilt the seeded split and recomputed endpoint accuracy, score loss, and Fourier IPR from the saved weights. The manifest records the numerical differences from the saved losses and IPR for each run.

The continuations used Python 3.12.7 and NumPy 1.26.4 with single-threaded OpenBLAS on arm64 macOS. Check out the pinned historical trainer and supply the matching phase or recovery path from the manifest.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_grokking_long.py --resume results/B_phase/grok_p59_f0.45_g0.75_wd0.0_N512_s0_long.json \
  --tau_max 50000 --save_every_s 120 --outdir /tmp/boundary-followup
```
