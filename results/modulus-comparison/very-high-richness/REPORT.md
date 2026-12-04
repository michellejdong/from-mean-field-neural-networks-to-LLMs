# Very high richness on modulo 10 and modulo 54

The two composite clocks use the original 40%-training split at seed 0 with width 512, quadratic activation, paired initialization, and zero weight decay. The requested richness values are γ = 20, 50, 100, and 1,000. The archive contains 1 finished new run and 1 verified early checkpoint out of eight requested settings. Six pinned γ = 4, 5, and 10 histories provide the references. [Run manifest](manifest.csv) · [Comparison windows](comparison.csv) · [Thresholds and loss](thresholds.csv) · [Importable histories](histories.json) · [Availability](availability.json)

## New saved observations

| p | γ | Status | End τ | Train τ99 | Held τ50 / 75 / 90 | Peak after fit | Final held out | Rollbacks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 1000 | running at verified checkpoint | 10.30 | 0.00 | — / — / — | 3.33% | 0.00% | — |
| 54 | 1000 | three-times-90% stop | 0.29 | 0.06 | 0.08 / 0.10 / 0.10 | 100.00% | 100.00% | 1 |

The interim table shows the native γ = 1,000 checkpoints copied into this archive. The live console's rollback count at capture can include attempts after the saved checkpoint.

| p | Saved τ | Saved accepted step | Rollbacks logged at capture |
| --- | --- | --- | --- |
| 10 | 10.30 | 244000 | 41 |

![Training and held-out accuracy, score loss, and Fourier concentration for the two clock sizes](stress-curves.png)

## Earlier reference runs

| p | γ | Status | End τ | Train τ99 | Held τ50 / 75 / 90 | Peak after fit | Final held out | Rollbacks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 4 | time cutoff | 10,000.00 | 0.30 | — / — / — | 5.00% | 0.00% | — |
| 10 | 5 | time cutoff | 10,000.00 | 0.24 | — / — / — | 5.00% | 0.00% | — |
| 10 | 10 | time cutoff | 10,000.00 | 0.20 | — / — / — | 5.00% | 0.00% | — |
| 54 | 4 | time cutoff | 10,000.00 | 5.70 | — / — / — | 25.54% | 23.37% | — |
| 54 | 5 | time cutoff | 10,000.00 | 5.52 | — / — / — | 48.11% | 44.40% | — |
| 54 | 10 | three-times-90% stop | 734.30 | 3.80 | 86.55 / 183.38 / 244.75 | 100.00% | 100.00% | — |

Fit uses the first recorded post-update observation with at least 99% training accuracy. The peak after fit uses strictly later observations. The threshold table records exact first crossing times from the retained history. Score loss is the half mean squared one-hot score error.

## Matched observation windows

Each clock uses a separate common window determined by its shortest included saved horizon, capped at the planned τ = 10,000. The last observation at or before that boundary supplies the values.

| p | γ | Shared cutoff τ | Last saved τ | Held out | Score loss | Fourier IPR |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 4 | 10.30 | 10.10 | 0.00% | 0.7099 | 0.19997 |
| 10 | 5 | 10.30 | 9.68 | 0.00% | 0.7107 | 0.19989 |
| 10 | 10 | 10.30 | 10.08 | 0.00% | 0.7124 | 0.20152 |
| 10 | 1000 | 10.30 | 10.30 | 0.00% | 0.9805 | 0.19862 |
| 54 | 4 | 0.29 | 0.20 | 0.11% | 0.493 | 0.03648 |
| 54 | 5 | 0.29 | 0.24 | 0.06% | 0.493 | 0.03648 |
| 54 | 10 | 0.29 | 0.28 | 0.00% | 0.4931 | 0.03648 |
| 54 | 1000 | 0.29 | 0.29 | 100.00% | 0.03833 | 0.34270 |

## Training and endpoint checks

The new settings retain the historical saturation-and-stable-IPR check and the three-times-90% stop, starting from the nominal η = 0.4/γ with the earlier adaptive checks. The measurement patch writes the restored weights if the native guard reaches its stability limit. The optimizer still follows the same update and rollback rules. The time axis uses accepted function time. [Pinned trainer](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/f4e21423e8a34a568fe1ba271cfdcabc44c2cb46/scripts/run_grokking_long.py) · [Stability endpoint patch](stability-endpoint.patch)

Verification rebuilt each seeded split and checked the initial, first accepted, and saved endpoint observables against the archived weights. Full runs record the number of reported rollbacks. Each early checkpoint carries its accepted update count and actual saved function time. The experiments used single-threaded OpenBLAS with NumPy 1.26.4 on arm64 macOS.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_grokking_long.py --p 10 --frac 0.4 --gamma 1000 --N 512 --seed 0 --wd 0 \
  --tau_max 10000 --stop_factor 3 --save_every_s 120 --outdir /tmp/very-high-richness
```
