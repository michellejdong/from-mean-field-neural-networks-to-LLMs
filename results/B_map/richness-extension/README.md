# Wide-sweep richness extension

These 42 runs add γ = 0.40, 1.25, and 4.0 at each of the 14 training fractions from α = 0.30 to 0.95 in increments of 0.05. Each extension history and its final weights are stored in the parent `results/B_map/` directory. The full map combines the 128 initial histories, the 12 earlier completion histories, and these 42 new histories. [Full boundary table](../../../docs/results_map.md) · [Earlier completion](../completion/)

The [run manifest](summary.csv) records repository-relative paths and SHA-256 checksums, the first logged 90% crossing, the last observation time, the observed accuracies, and the Fourier IPR. For each of the JSON histories, the same `log.tau`, `log.acc_tr`, `log.acc_te`, and `log.ipr` arrays support both the accuracy and Fourier plots. The companion NPZ contains the final weights and a copy of the corresponding history.

## Protocol and provenance

The runs were trained on December 4, 2026, from a checkout of the same trainer used for the earlier completion. The starting commit includes the 12 completion runs. A search of the published branch and pull request heads found no matching two-layer modulo-59 histories for these settings. [Starting commit](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/commit/19f6d5f6de10cb17bab97968f107362b10d71ca4) · [Long-run trainer](../../../scripts/run_grokking_long.py)

Training uses the two-layer square-activation model with width 512, modulo 59, and zero weight decay. Seed 0 initializes the paired weights and separately permutes the 59² ordered pairs. The first `round(α × 59²)` pairs are the training set and the rest are held out. Each run starts from initialization.

The full-batch trainer starts at η = 0.40 for γ = 0.40, η = 0.32 for γ = 1.25, and η = 0.10 for γ = 4.0. It checks stability every 2,000 steps and caps η at 0.40. A stable interval with nonincreasing loss increases the step by a factor of 1.25. A rejected interval restores the last accepted checkpoint, discards the rejected observations, and halves the step size. Evaluations are log-spaced at a nominal 40 points per decade, with added evaluations at periodic saves and the endpoint. The run ends at τ = 10,000 or when τ first reaches three times the 90% crossing seen on the regular evaluation schedule. The saturation stop is disabled.

Training ran on Apple M3 Pro with macOS 15.8.2, Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, and single-threaded OpenBLAS 0.3.21 per run. This command reproduces one cell from the starting commit. Set `--frac` and `--gamma` for the desired setting.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/run_grokking_long.py --p 59 --N 512 --seed 0 --wd 0.0 \
  --frac 0.45 --gamma 4.0 --tau_max 10000 --no_stop --stop_factor 3 \
  --save_every_s 120 --outdir /tmp/grokking-richness-extension
```

## Classification and verification

Green means at least one held-out observation reached 90% by τ = 10,000. Red means the recorded history reaches the cutoff with no observation at or above 90%. Gray means the available history cannot establish either outcome. First crossings and peaks use the saved observations. Peak held-out accuracy is measured over the available history through the cutoff.

| Richness γ | Green | Red | Gray |
| --- | ---: | ---: | ---: |
| 0.40 | 8 | 6 | 0 |
| 1.25 | 10 | 4 | 0 |
| 4.0 | 12 | 2 | 0 |
| Extension total | 30 | 12 | 0 |

The combined 182-cell sweep has 113 green and 69 red cells at the same threshold and cutoff.

The validation checked all combinations and their input settings, the seed-0 data splits, the initial Fourier IPR, finite metrics, ordered steps and times, and coverage through the cutoff for every red cell. It also matched the embedded histories to the JSON files and recomputed the endpoint accuracies, losses, and Fourier IPR from each final checkpoint.
