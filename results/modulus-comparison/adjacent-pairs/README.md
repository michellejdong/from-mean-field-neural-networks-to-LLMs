# Adjacent prime and composite modulus pairs

This extension compares 23 and 24, 31 and 32, 37 and 38, and 41 and 42 at γ = 1.25 and 4.0. Eight new composite histories are paired with eight archived prime histories from the [modulus comparison](../README.md). [Report and curves](REPORT.md) · [Run manifest and SHA-256](manifest.csv) · [Post-update thresholds](thresholds.csv) · [Pair measurements](pair-comparison.csv)

## Matched protocol

All runs use the two-layer square-activation network of width 512, target training fraction 0.40, seed 0, paired Gaussian initialization, and zero weight decay. For modulus p, the input contains two one-hot blocks of length p and the target is `(a + b) mod p` among p classes. The trainer permutes all p² ordered input pairs with seed 0 and reserves `round(0.40 × p²)` for training. The γ values share their exact ordered split at a given modulus. Different moduli have different input spaces, splits, chance accuracies, class counts, and parameter counts. Width is fixed, so the model has `3 × 512 × p` trained parameters. [Dataset](../../../mfsafety/tasks.py) · [Trainer](../../../scripts/run_grokking_long.py)

The initial step size is η = 0.4/γ. The trainer uses the same adaptation and stability check as the earlier sweep and records approximately 40 evaluations per decade in function time, plus evaluations at periodic saves and the endpoint. Every run here was observed through τ = 10,000. The saturation stop is disabled and the original `--stop_factor 3` option was retained for the matched setup. It can shorten a run after a 90% crossing. It never fired in this study. The new runs used Apple M3 Pro, macOS 15.8.2, Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, and single-threaded OpenBLAS 0.3.21 per run.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/run_grokking_long.py --p 38 --frac 0.40 --gamma 4.0 --seed 0 \
  --N 512 --wd 0.0 --tau_max 10000 --no_stop --stop_factor 3 \
  --save_every_s 120 --outdir /tmp/adjacent-moduli
```

## Read the archive

- **`manifest.csv`** has 16 rows with one raw JSON and checkpoint per row, file and split digests, original commit for inherited runs, actual endpoint, accepted step count, logged observations, and accuracy and IPR summaries. The raw `log` object contains `step`, `tau`, `eta`, `acc_tr`, `acc_te`, `loss_tr`, `loss_te`, and `ipr` arrays. The NPZ stores W and A and a byte-for-byte JSON record. The eight archived histories and checkpoints remain at their original paths in commit [`db8c38f`](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/commit/db8c38f86829c894b9c786d86cdbf989d0f609d9).
- **`thresholds.csv`** gives the first recorded **post-update** milestone for train and held-out accuracy at 25%, 50%, 75%, and 90%, with 64 rows in total. A threshold uses `ceil(target × split size)` correct and a step greater than zero. Blank times indicate no observed crossing. The initialization-only columns flag an initialization crossing without a corresponding later crossing. Full coverage means the log reaches the common τ cutoff. It is coverage at saved checkpoints.
- **`pair-comparison.csv`** gives peak held-out accuracy strictly after initialization, first peak time when tied, final held-out accuracy, the observed held-out range for τ from 1,000 through 10,000, and initial, peak, and final Fourier IPR for both moduli. Differences are composite minus prime in percentage points. The Fourier inverse participation ratio (IPR) measures concentration of nonconstant input Fourier power. Even moduli have an unpaired Nyquist frequency, which affects direct comparisons of IPR. [IPR implementation](../../../mfsafety/metrics.py)

Verification reconstructed the ordered partitions and paired initialization, checked both split digests across richnesses, reproduced the logged accuracies, losses, and IPR at initialization, after one step, and at the endpoint from the saved weights, and validated the inherited SHA-256 digests against the earlier manifest. Each saved run reached the exact cutoff with finite, ordered logged measurements.
