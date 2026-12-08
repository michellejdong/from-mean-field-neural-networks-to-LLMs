# Larger adjacent modulus pairs

This extension compares 59/60, 61/62, 71/72, and 83/84 at γ = 1.25 and 4. It includes 14 new histories and the two exact archived modulo-59 reference histories. The earlier 23/24 through 41/42 runs are in the [previous adjacent-pair archive](../adjacent-pairs/README.md). [Report and plots](REPORT.md) · [Manifest and SHA-256](manifest.csv) · [Pair and accuracy/loss summaries](pair-comparison.csv) · [Per-run windows](comparison.csv) · [Thresholds and loss at crossing](thresholds.csv)

## Protocol

All runs use the two-layer square-activation network with width 512, seed 0, paired Gaussian initialization, zero weight decay, and a target training fraction of 0.40. The input represents the ordered pair `(a, b)` with two p-dimensional one-hot blocks. Its label is `(a + b) mod p`. The p² ordered pairs are shuffled with the seed and the first `round(0.40 × p²)` are used for training. The two richnesses share the exact same ordered split and initialization at each modulus. The loss is half the mean squared error of the vector of scores over the indicated split. Accuracy uses the largest score. [Dataset](../../../mfsafety/tasks.py) · [Pinned trainer](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/287082a08c9b07008be4c1c571c54f60bbffcd80/scripts/run_grokking_long.py)

The trainer starts at η = 0.4/γ and can raise η by 25% up to 0.4 at its checks every 2,000 updates. The stability guard restores the previous checked state, drops intervening measurements, and halves η if the loss exceeds the guard or the weights or loss become nonfinite. The nominal checkpoint schedule uses 40 observations per decade in function time, with extra saves and endpoint measurements.

The target cutoff is τ = 10,000. The saturation-and-stable-IPR stop is disabled. The same `--stop_factor 3` criterion as the earlier comparison remains active and can end a run once τ reaches three times the trainer's scheduled 90% held-out crossing. The crossing used by the trainer is tied to its scheduled evaluation. A periodic archive save can supply an earlier recorded milestone. The manifest gives the recorded checkpoint consistent with the stop, actual saved τ, accepted step count, and retained observations. The new trials used Apple M3 Pro, macOS 15.8.2, Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, and single-threaded OpenBLAS 0.3.21. [Original modulo-59 files](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/tree/fa72967c8fbbb7a82ee14c274be80b7ffd994e99/results/B_map)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/run_grokking_long.py --p 84 --frac 0.40 --gamma 4.0 --seed 0 \
  --N 512 --wd 0.0 --tau_max 10000 --no_stop --stop_factor 3 \
  --save_every_s 120 --outdir /tmp/larger-neighbor-moduli
```

## Read the windows

The pair-matched cutoff is the minimum of the two actual saved endpoints and τ = 10,000. Each last value is the most recent retained checkpoint at or before its window boundary. The planned-cutoff rows preserve the full observed endpoint for each trial, including a shorter trace with a recorded crossing. A short trace without a recorded crossing would stay unresolved through the planned cutoff. The plots show the full retained traces and mark shortened matched windows.

The 25%, 50%, 75%, and 90% milestones use recorded checkpoints at step ≥ 1. The exact required count is `ceil(target × split size)`. The milestone table also gives the score loss at the crossing. The early 90% label indicates a first held-out crossing by twice the first 90% train time. The delayed label indicates a later crossing. Peak accuracy excludes initialization. The late range uses observed checkpoints from τ = 1,000 to each window's boundary. A blank late range indicates no measurements in that interval.

## Files and verification

The 16-row manifest lists exact repository-relative JSON and NPZ paths, SHA-256 hashes, ordered split digests, stop information, and reuse commits. The trainer commit identifies the code used for the new histories. For each history, the raw JSON `log` includes `step`, `tau`, `eta`, `acc_tr`, `acc_te`, `loss_tr`, `loss_te`, and `ipr` arrays. The NPZ contains final W and A and embeds the matching history. The six figures use those raw arrays. The comparison has 16 matched and 16 planned-cutoff rows, and the threshold table has 128 rows across the two window types.

Validation rebuilt the splits, paired initialization and first update, checked ordering and integer accuracy counts, and reproduced logged accuracies, score losses, and Fourier IPR at initialization, step one, and the endpoint from saved weights. The two original histories and checkpoints were checked against their pinned source files and existing manifest hashes. All reported outcomes are based on retained checkpoints.
