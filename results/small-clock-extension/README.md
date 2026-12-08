# Small-clock richness and cutoff extension

The seed-0 comparison covers every integer modulus from 5 through 15. The 33 new histories at γ = 0.4, 2, and 5 extend the 22 earlier histories at γ = 1.25 and 4.0. All 55 histories use the two-layer square-activation model, width 512, zero decay, and target training fraction α = 0.40. The new runs follow the earlier adaptive trainer and native τ = 10,000 deadline. The earlier histories remain in the modulus archive. [Modulus comparison](../modulus-comparison/) · [Results and chart](REPORT.md) · [Manifest and SHA-256 checksums](manifest.csv) · [660 exact threshold rows](thresholds.csv)

## Matched protocol

At each p the trainer permutes the p² ordered input pairs with seed 0, uses the first `round(0.40 × p²)` for training, and holds out the rest. All five richness settings have the same ordered partitions and paired initialization at a given p. The new runs use the original two-layer squared-loss Euler updates, native stability checks every 2,000 steps, and the nominal 40 evaluations per decade with periodic saves. The starting η is 0.4 at γ = 0.4 and 0.4/γ for γ above 1. The stop rule is τ = 10,000 or three times the first regularly logged 90% held-out crossing. All 55 histories reached τ = 10,000 in this set. [Native trainer](../../scripts/run_grokking_long.py)

The new runs were trained on December 4, 2026, on Apple M3 Pro with macOS 15.8.2, Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, and single-threaded OpenBLAS 0.3.21 per run. The 22 earlier histories and weights were byte-checked against the pinned modulus manifest. [Earlier commit](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/commit/db8c38f86829c894b9c786d86cdbf989d0f609d9) · [Earlier manifest](../modulus-comparison/manifest.csv)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/run_grokking_long.py --p 12 --frac 0.40 --gamma 2.0 --seed 0 \
  --N 512 --wd 0.0 --tau_max 10000 --no_stop --stop_factor 3 \
  --save_every_s 120 --outdir /tmp/small-clock-extension
```

## Common windows

The threshold table has one row per run, cutoff, and target. Each row includes held-out and training metrics from the same saved history. A crossing uses only a checkpoint with `step > 0` and τ at or before the selected cutoff. The target translates into the smallest integer count of correct answers at or above the requested percentage for that split. For example, 25% held-out accuracy at p = 5 requires 4 of 15 correct, or 26.67%.

`initialization_only` marks an initial checkpoint at or above the target with no later qualifying checkpoint in the selected window. It is counted separately from post-update crossings. `full_coverage` records whether the saved horizon reaches the cutoff. If a history ends short, an observed crossing stays valid, while an unobserved crossing remains short. The manifest gives the exact history and weight paths and split digests. The verifier checked the split and target counts, initialization and first-update metrics, finite checkpoint arrays and exact endpoint metrics. The threshold rows use observed times.

The small prime clocks are all odd, while the composites include the even clocks and the odd clocks 9 and 15. Sample counts and the random-guess baseline of 1/p also change with p. The grouped results describe the measured settings.
