# Very high richness on modulo 10 and modulo 54

The two composite clocks use the original 40%-training split at seed 0 with width 512, quadratic activation, paired initialization, and zero weight decay. The requested richness values are γ = 20, 50, 100, and 1,000. All eight requested runs reached their recorded endpoints. Six pinned γ = 4, 5, and 10 histories provide the references. [Run manifest](manifest.csv) · [Comparison windows](comparison.csv) · [Thresholds and loss](thresholds.csv) · [Importable histories](histories.json) · [Availability](availability.json)

## New saved observations

| p | γ | Status | End τ | Train τ99 | Held τ50 / 75 / 90 | Peak after fit | Final held out | Rollbacks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 20 | time cutoff | 10,000.00 | 0.15 | — / — / — | 0.00% | 0.00% | 35 |
| 10 | 50 | time cutoff | 10,000.00 | 0.076 | — / — / — | 3.33% | 0.00% | 177 |
| 10 | 100 | time cutoff | 10,000.00 | 0.038 | — / — / — | 0.00% | 0.00% | 491 |
| 10 | 1000 | time cutoff | 10,000.00 | 0.0042 | — / — / — | 3.33% | 0.00% | — |
| 54 | 20 | three-times-90% stop | 77.18 | 2.58 | 14.40 / 19.24 / 25.72 | 100.00% | 100.00% | 0 |
| 54 | 50 | three-times-90% stop | 13.71 | 1.24 | 3.62 / 4.06 / 4.57 | 100.00% | 100.00% | 0 |
| 54 | 100 | three-times-90% stop | 5.77 | 0.674 | 1.44 / 1.62 / 1.92 | 100.00% | 100.00% | 1 |
| 54 | 1000 | three-times-90% stop | 0.2876 | 0.06 | 0.0758 / 0.0958 / 0.0958 | 100.00% | 100.00% | 1 |

![Training and held-out accuracy, score loss, and Fourier concentration for the two clock sizes](stress-curves.png)

## Earlier reference runs

| p | γ | Status | End τ | Train τ99 | Held τ50 / 75 / 90 | Peak after fit | Final held out | Rollbacks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 4 | time cutoff | 10,000.00 | 0.3 | — / — / — | 5.00% | 0.00% | — |
| 10 | 5 | time cutoff | 10,000.00 | 0.24 | — / — / — | 5.00% | 0.00% | — |
| 10 | 10 | time cutoff | 10,000.00 | 0.2 | — / — / — | 5.00% | 0.00% | — |
| 54 | 4 | time cutoff | 10,000.00 | 5.70 | — / — / — | 25.54% | 23.37% | — |
| 54 | 5 | time cutoff | 10,000.00 | 5.52 | — / — / — | 48.11% | 44.40% | — |
| 54 | 10 | three-times-90% stop | 734.30 | 3.80 | 86.55 / 183.38 / 244.75 | 100.00% | 100.00% | — |

Fit uses the first recorded post-update observation with at least 99% training accuracy. The peak after fit uses strictly later observations. The threshold table records exact first crossing times from the retained history. For each pair, score loss sums the squared differences between the class scores and the one-hot target. It then averages across pairs and divides by two.

## Matched observation windows

Each clock uses a separate common window determined by its shortest included saved horizon, capped at the planned τ = 10,000. The last observation at or before that boundary supplies the values.

| p | γ | Shared cutoff τ | Last saved τ | Held out | Score loss | Fourier IPR |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 4 | 10,000.00 | 10,000.00 | 0.00% | 0.737 | 0.20405 |
| 10 | 5 | 10,000.00 | 10,000.00 | 0.00% | 0.7405 | 0.20308 |
| 10 | 10 | 10,000.00 | 10,000.00 | 0.00% | 0.7124 | 0.20152 |
| 10 | 20 | 10,000.00 | 10,000.00 | 0.00% | 0.7545 | 0.20485 |
| 10 | 50 | 10,000.00 | 10,000.00 | 0.00% | 0.7271 | 0.20875 |
| 10 | 100 | 10,000.00 | 10,000.00 | 0.00% | 0.7653 | 0.20832 |
| 10 | 1000 | 10,000.00 | 10,000.00 | 0.00% | 0.972 | 0.20042 |
| 54 | 4 | 0.2876 | 0.2 | 0.11% | 0.493 | 0.03648 |
| 54 | 5 | 0.2876 | 0.24 | 0.06% | 0.493 | 0.03648 |
| 54 | 10 | 0.2876 | 0.28 | 0.00% | 0.4931 | 0.03648 |
| 54 | 20 | 0.2876 | 0.28 | 0.00% | 0.4931 | 0.03647 |
| 54 | 50 | 0.2876 | 0.28 | 0.00% | 0.4931 | 0.03647 |
| 54 | 100 | 0.2876 | 0.274 | 0.00% | 0.4939 | 0.03654 |
| 54 | 1000 | 0.2876 | 0.2876 | 100.00% | 0.03833 | 0.34270 |

![Curves restricted to each clock's common saved window](matched-window.png)

## Training and endpoint checks

The new settings retain the historical saturation-and-stable-IPR check and the three-times-90% stop, starting from the nominal η = 0.4/γ with the earlier adaptive checks. The measurement patch writes the restored weights if the native guard reaches its stability limit. The optimizer still follows the same update and rollback rules. The time axis uses accepted function time. [Pinned trainer](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/f4e21423e8a34a568fe1ba271cfdcabc44c2cb46/scripts/run_grokking_long.py) · [Stability endpoint patch](stability-endpoint.patch)

Verification rebuilt each seeded split and checked the initial, first accepted, and saved endpoint observables against the archived weights. The table gives rollback counts when a full native console tally is available. Each saved history records its accepted update count and function time. The experiments used single-threaded OpenBLAS with NumPy 1.26.4 on arm64 macOS.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_grokking_long.py --p 10 --frac 0.4 --gamma 1000 --N 512 --seed 0 --wd 0 \
  --tau_max 10000 --stop_factor 3 --save_every_s 120 --outdir /tmp/very-high-richness
```

## Checkpoint recovery

The modulo-10 γ = 1,000 process encountered a disk-full error during a save. The first recovery used matching weights and history from the last complete uninterrupted checkpoint at τ ≈ 3,779.16, after 81,142,000 accepted updates. When that process ended between sessions, a second resume used its latest matched pair at τ ≈ 5,563.30, after 119,268,000 accepted updates. The model, optimizer, original τ = 10,000 cap, and stopping rules apply across both recoveries. Each resume begins a new stability-check interval and logging schedule. The console count covers the latest process. The earlier transcripts include attempts beyond the saved states used to resume, so the exact full-trajectory rollback count is unavailable. [Recovery checkpoints and console records](recovery/index.json)

At γ = 1,000 the modulo-10 run finished at τ = 10,000 after 213,898,640 accepted updates. Its saved endpoint classes were correct on 40 of 40 training pairs and 0 of 60 held-out pairs. The recorded stop was the time cutoff. [Final native console](recovery/modulo-10-gamma-1000-final-console.txt)

At the same τ = 10,000 and on the same seed-0 split, γ = 20 took 470,705 accepted updates and γ = 1,000 took 454.4 times as many. The final held-out score losses were 0.7545 and 0.9720, respectively. Held-out accuracy was 0% and 0%. The count measures accepted training updates across the retained trajectories. [Matched measurements](comparison.csv) · [Update counts](manifest.csv)

![Accepted updates and held-out score loss for four modulo-10 models at the same cutoff](modulo10-accepted-updates.png)

Run the [figure script](plot_modulo10_steps.py) from this checkout to verify the raw checksums and regenerate the comparison.

## Longer modulo-10 examples across seeds

[Longer modulo-10 examples across three seeds](longer-seed-examples/REPORT.md) compares original and longer trajectories at γ = 20, with held-out predictions and error offsets for each seed.
