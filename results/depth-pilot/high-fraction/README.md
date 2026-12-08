# Matched depth at 80% and 90% training

This modulo-59 extension compares two, three, and four learned maps with α = 0.80 and 0.90 at γ = 0.75, 2, and 5. The twelve three- and four-map histories are new, and the six two-map seed-0 histories come from the existing wide sweep. [Report and accuracy and loss curves](REPORT.md) · [Run manifest and SHA-256](manifest.csv) · [Shared-window comparison](comparison.csv) · [Shared and full post-fit measurements](post-fit.csv) · [Reversed-pair diagnostic](reversed-pairs.csv)

The [longer 90%-training comparison](../long-90-percent/) extends the γ = 5 runs and records the original and longer observation windows.

## Model and matching

| Learned maps | Dimensions | Parameters |
| --- | --- | ---: |
| 2 | 118 → 512 → 59 | 90,624 |
| 3 | 118 → 224 → 224 → 59 | 89,824 |
| 4 | 118 → 172 → 172 → 172 → 59 | 89,612 |

The inputs are two concatenated one-hot blocks for the ordered pair `(a, b)`, and the target is `(a + b) mod 59`. Every hidden map is followed by an elementwise square. The internal bridges of the deeper models use `1/√(6 × incoming width)`, and the linear readout uses `1/(γ × final hidden width)`. The paired Gaussian initialization and zero weight decay follow the earlier comparison. All models minimize full-batch half mean squared vector-score error, `Σ_x ||f(x) − y(x)||² / (2 × split size)`. Accuracy uses the largest output score. [Earlier matched-depth model and equations](../matched-depth/README.md)

All cases use seed 0. The ordered split takes the first `round(α × 59²)` elements of the seeded permutation for training, giving 2,785 train and 696 held-out examples at 80%, and 3,133 train and 348 held-out examples at 90%. The two fractions use the same permutation. The manifest records the same ordered split hash across all depths and richnesses at each fraction. Its SHA-256 digests for the splits hash the ordered `a × 59 + b` indices as little-endian unsigned 32-bit integers.

## Budget and interpretation

The new runs use the previous bounded protocol at trainer commit `fd42bdc0b3ecc9438ccd597ee72ba7cae78bd73c`. The nominal first step size is `min(0.4, 0.4/γ)`. Every 2,000 accepted updates, and at the budget boundary, the trainer checks for nonfinite values or a checked train loss more than twice its last accepted value. A rejected interval restores the last checked state, drops its observations, and halves η. A successful check can raise η by 25% up to 0.4. The nominal budget is τ = 2,000 or 16,000 attempted updates, whichever comes first. Attempt counts include rejected work, while accepted steps advance τ. The new runs used Apple M3 Pro, macOS 15.8.2, Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, and single-threaded OpenBLAS 0.3.21. [Pinned trainer](<https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/fd42bdc0b3ecc9438ccd597ee72ba7cae78bd73c/scripts/run_depth_pilot.py>)

Each three-depth comparison ends at the smallest saved endpoint for its fraction and γ, capped at τ = 2,000. Last values use each model's latest saved checkpoint within that window. Full-run measurements use the raw run's own endpoint. The two-map archive records accepted steps and its observed endpoint. Attempted steps, rollbacks, and precise stop reasons are available for the new runs. [Pinned wide-sweep snapshot](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/tree/fa72967c8fbbb7a82ee14c274be80b7ffd994e99/results/B_map) · [Archive source 3939491](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/commit/393949113334363236b397b833ca9958e729e8fa)

The first recorded step after initialization with at least 99% train accuracy sets the fit time. First post-fit 25%, 50%, 75%, and 90% times use strictly later retained checkpoints. The first post-update 90% held-out value also appears independently of fit. The timing label calls high held-out accuracy immediate when that first 90% crossing occurs by twice the fit time, and delayed otherwise. The same rule uses the 25% threshold for partial improvement when 90% was unobserved. An intermediate plateau uses at least three consecutive observed post-fit checkpoints from 25% to below 90%, lasting at least 100 τ with a spread of at most five percentage points. The table records whether its start is after twice the fit time and whether it precedes the first 90% crossing. These are descriptions of saved windows. [Milestone code](../../../scripts/depth_pilot_metrics.py)

For the reversed-pair diagnostic, each held-out ordered pair `(a, b)` is grouped by whether `(b, a)` belongs to the training split. Diagonal held-out pairs `(a, a)` necessarily fall in the reverse-absent group. Classes in both groups retain the original held-out inputs. The diagnostic uses each run's own final checkpoint. The CSV gives denominators, correct counts, diagonal counts, accuracies, and half mean squared vector-score error. Group size and model endpoint vary, so these are descriptive subgroup measurements.

## Reproduce and verify

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/run_depth_pilot.py --p 59 --frac 0.90 --gamma 2.0 --seed 0 \
  --width1 172 --width2 172 --width3 172 --tau-max 2000 --max-updates 16000 \
  --outdir /tmp/high-fraction-depth
```

For the three-map run, use width 224 for the first two layers and omit `--width3`. The manifest carries `trainer_commit` for the new files, which are pinned by this archive's commit, and separate source commits for inherited histories and checkpoints. The raw JSON `log` object records the complete retained `step`, `tau`, `eta`, `acc_tr`, `acc_te`, `loss_tr`, `loss_te`, and `ipr` series. Each new checkpoint NPZ stores the final maps and an exact embedded copy of its JSON history.

Verification checked the dataset and ordered split hashes, checkpoint ordering, integer accuracy counts, saved budgets, float32 map shapes, finite observations, and exact file digests. It reconstructed the paired initialization, reproduced the first retained update for the new runs, and recomputed losses, accuracy, and Fourier IPR at each final checkpoint. Accuracy at time zero in the older archive is taken from its original log, where floating-point ties can determine the argmax.
