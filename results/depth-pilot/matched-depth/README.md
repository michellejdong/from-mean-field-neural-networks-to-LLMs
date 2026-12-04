# Matched two-, three-, and four-layer comparison

The modulo-59 study compares two, three, and four learned weight maps at each of six primary settings. At α = 0.40 it compares γ = 1.25, 4.0, and 5.0. At α = 0.50, 0.60, and 0.70 it fixes γ = 5.0. The archive also retains a four-layer run that had already started at α = 0.70 and γ = 4.0, with its two-layer match, as an exploratory pair. [Report and curves](REPORT.md) · [Manifest and SHA-256 checksums](manifest.csv) · [Common-window metrics](comparison.csv) · [Post-fit metrics and full saved horizons](post-fit.csv)

The [80% and 90% follow-up](../high-fraction/) adds three richnesses with the same widths and split-matching protocol.

## Model family

Depth counts learned maps. Every hidden activation is an elementwise square and the output is linear. There are no biases.

| Depth | Map dimensions | Parameters |
| --- | --- | ---: |
| Two | 118 → 512 → 59 | 90,624 |
| Three | 118 → 224 → 224 → 59 | 89,824 |
| Four | 118 → 172 → 172 → 172 → 59 | 89,612 |

For the four-layer model, with x the two one-hot input blocks concatenated, the learned maps are W, U, V, and A.

```text
h₁ = (Wx)^⊙2
h₂ = (Uᵀh₁ / √(6n₁))^⊙2
h₃ = (Vᵀh₂ / √(6n₂))^⊙2
f₄ = Aᵀh₃ / (γn₃)
```

The initial W rows are drawn from a standard normal and duplicated in pairs. Each bridge has a Gaussian half of its columns. The other half swaps the rows corresponding to the two halves of the previous hidden layer. The final readout has paired rows with opposite signs. The paired preactivations agree in exact arithmetic, giving zero initial output. Pairing specifies the initialization. The parameters learn independently afterward. Each bridge uses the three-layer pilot's fixed scale `1/√(6 × incoming width)`. The initial scale and the first proposed update response are measured in the manifest. [Three-layer protocol](../README.md) · [Reproducible trainer](../../../scripts/run_depth_pilot.py)

## Matched protocol and windows

All runs use seed 0, ordered one-hot pairs, zero weight decay, and full-batch half mean squared vector-score error. At each fraction the same seeded permutation is split after `round(α × 59²)` examples. The two-, three-, and four-layer settings within that fraction share both ordered partitions. Fractions 0.40, 0.50, 0.60, and 0.70 have 1,392, 1,740, 2,089, and 2,437 train pairs, respectively. The widths and normalizations of each depth stay fixed across the three higher-fraction comparisons.

The 50%–70% comparisons use the fastest richness (γ = 5.0) among the archived two-layer grid values at those fractions. In its own full histories the two-layer model first reached 90% held-out accuracy at τ ≈ 81.6, 57.6, and 45.7, respectively. The manifest records the reference commits and any archive continuation. The earlier raw traces retain their repeated terminal rows. The tables count each identical terminal checkpoint once.

The new runs use the guard from the three-layer pilot. The Euclidean step on the literal gradient is ηγ² times the final hidden width. The nominal starting η is 0.4/γ, with adaptive growth up to 0.4. The post-update guard checks every 2,000 accepted updates, rejects nonfinite states or a checked loss that more than doubles, restores the last accepted state, and halves η. The deadline is τ = 2,000 or 16,000 attempted updates, whichever comes first. Attempt counts include rejected intervals. All new trials used Apple M3 Pro, macOS 15.8.2, Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, and single-threaded OpenBLAS 0.3.21 per run.

Each matched comparison ends at the smallest observed endpoint among its members, capped at τ = 2,000. Values at the boundary use each model's last available observation. Full saved horizons are tabulated separately for the new depth trials and inherited references. The milestone table uses the first logged 99% train point for fit and treats strictly later observations as post-fit. The intermediate plateau rule requires at least three consecutive post-fit observations in the range 25% to below 90%, spanning at least 100 τ, with a spread no greater than five percentage points. [Milestone code](../../../scripts/depth_pilot_metrics.py)

## Reproduce and verify

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/run_depth_pilot.py --p 59 --frac 0.60 --gamma 5.0 --seed 0 \
  --width1 172 --width2 172 --width3 172 --tau-max 2000 --max-updates 16000 \
  --outdir /tmp/matched-depth
```

For the matched three-layer run, use width 224 in the first two hidden layers and omit `--width3`. The raw JSON histories contain saved step, τ, η, train and held-out accuracies and losses, and first-layer Fourier IPR. The NPZ contains the final maps, along with a matching JSON record for the new pilots. The manifest specifies exact public source paths and SHA-256 hashes, shapes, horizons, and observed numerical scale. Checks include finite differences for all four maps, unchanged three-layer gradient checks, exact split size and rounded accuracy counts, checkpoint ordering, and endpoint losses and accuracies from saved weights.
