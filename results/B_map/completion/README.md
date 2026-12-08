# Wide-sweep completion

These runs fill the twelve missing cells in the [archived modular-addition map](../../../docs/results_map.md) at α ∈ {0.30, 0.35, 0.40, 0.45} and γ ∈ {0.10, 0.20, 0.30}. The full sweep is the 128 archived histories in the parent directory plus the twelve histories here. The archive contributes 83 green and 45 red cells at the 90% held-out accuracy threshold and function-time cutoff τ = 10,000.

All twelve new runs reached τ = 10,000 with 100% training accuracy and classified red. The highest logged held-out accuracy among them was 1.83%. The full 140-cell sweep has 83 green, 57 red, and zero gray cells at this threshold and cutoff.

[Summary and file checksums](summary.csv)

## Protocol and provenance

The runs started from paired seed-0 initialization on December 4, 2026, in an isolated checkout of [`9197569ed6c616a2016b020d1291af5546bded24`](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/commit/9197569ed6c616a2016b020d1291af5546bded24). The repository's main branch, published branch and pull request heads, and wide-map summaries contained no matching histories at the start of this run.

The original [wide-map queue](../../../scripts/night_queue.py) uses full-batch Euler training with a squared-error loss, modulo 59, a two-layer square-activation network of width 512, zero weight decay, and the seed-0 permutation of all 59² ordered pairs. The first `round(α × 59²)` pairs go to training and the rest to held-out evaluation. Each run starts with η = 0.4 and caps η at 0.4. The trainer checks stability every 2,000 steps, logs on a nominal 40-points-per-decade schedule, and saves periodic checkpoints. The map's stop rule allows a run to stop at three times its first logged 90% crossing. The current [long-run trainer](../../../scripts/run_grokking_long.py) clips the final step to land exactly at the cutoff.

Training ran on Apple M3 Pro with macOS 15.8.2, Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, and single-threaded OpenBLAS 0.3.21 per run. The command below reproduces one cell from the pinned checkout. Substitute the desired values of `--frac` and `--gamma`.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/run_grokking_long.py --p 59 --N 512 --seed 0 --wd 0.0 \
  --frac 0.3 --gamma 0.1 --tau_max 10000 --no_stop --stop_factor 3 \
  --save_every_s 120 --outdir /tmp/grokking-wide-sweep
```

## Histories and verification

Each `*_long.json` is the full, unrounded checkpoint history. The accuracy and Fourier plots can use the same `log.tau`, `log.acc_tr`, `log.acc_te`, and `log.ipr` arrays. The companion `*_weights.npz` stores the final weights and a copy of the matching history. The summary gives the first ≥90% observation by the cutoff, the observation horizon, endpoint and peak held-out accuracy, endpoint Fourier IPR, and the SHA-256 of both files.

Green means that a logged held-out accuracy reached 90% by τ = 10,000. Red means the history covers the cutoff and the logged held-out accuracy stayed below 90% in that window. Gray means the history is missing or ends before there is enough evidence to classify it. Classifications use recorded observations.

Validation checked the expected grid, settings, exact splits, strictly increasing function time and step, finite metrics, and matching history and weight files. Endpoint accuracy, loss, and Fourier IPR were recomputed directly from the final weights.

At α = 0.30, the γ = 0.20 and γ = 0.30 runs each used the trainer's built-in rollback twice. The trainer discarded the rejected observations and both runs continued to the cutoff.
