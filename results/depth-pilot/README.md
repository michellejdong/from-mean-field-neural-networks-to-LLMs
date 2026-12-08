# Three-layer modular-addition pilot

This pilot compares a model with three learned weight maps and two square-activation hidden layers with the saved two-layer modular-addition model. All runs use modulo 59, seed 0, target α = 0.40, zero weight decay, and squared loss. The shared split has 1,392 training pairs and 2,089 held-out pairs. The primary three-layer architecture is the same at γ = 1.25, 4.0, and 5.0. [Run report](REPORT.md) · [Run paths and checksums](manifest.csv) · [Comparison-window metrics](comparison.csv)

## Model and initialization

For a pair (a, b), let x be its two one-hot input blocks concatenated into a 118-vector. With p = 59, the three learned maps are W, U, and A. Superscript ⊙2 indicates elementwise squaring.

```text
W is n₁ × 2p, U is n₁ × n₂, A is n₂ × p

z₁ = Wx               h₁ = z₁^⊙2
z₂ = Uᵀh₁ / √(6n₁)    h₂ = z₂^⊙2
f₃(x) = Aᵀh₂ / (γn₂)

f₂(x) = Aᵀ(Wx)^⊙2 / (γn)     in the saved two-layer model
```

There are no biases. The reference has dimensions 118 → 512 → 59 and 90,624 parameters. The primary pilot has dimensions 118 → 224 → 224 → 59 and 89,824 parameters, about 0.88% fewer. A three-layer model with two 512-unit hidden layers has 352,768 parameters.

The first-layer rows are drawn in pairs from a standard normal and duplicated, as in the reference. Each column in the first half of U is drawn from a standard normal. Its paired column swaps the two halves of its input coordinates. Because the halves of h₁ initially agree, the paired z₂ coordinates agree in exact arithmetic. The rows of A have paired opposite signs, so the initial function cancels. All entries train independently after initialization. The seed-0 draws for W and A use the reference's order and match the reference weights at width 512.

The bridge normalization gives both preactivations the same target second moment at initialization. The sum of two independent unit normals in z₁ has variance 2, so the fourth moment of z₁ is 12. Each bridge column has independent unit-variance entries within that column, which gives an expected z₂² of 12n₁/(6n₁) = 2. Measured initialization scales and output changes after one update are in the report. [Pilot trainer](../../scripts/run_depth_pilot.py)

## Protocol and comparison window

Let L be half the mean squared error for the vector of p scores relative to the one-hot label, averaged over the training pairs. Both trainers use full-batch explicit Euler updates. The saved two-layer rule is Euclidean gradient descent with parameter step ηγ²n. The three-layer rule applies ηγ²n₂ to all three maps, matching the readout-width convention. The numerical dynamics also depend on the additional hidden map and its gradients.

The pilot starts at η = 0.4/γ, uses a cap of 0.4, and can increase η by 25% on a nonincreasing checked loss. It uses the reference's 2,000-update check interval and nominal 40 log points per decade. For the pilot, stability is checked using the **post-update** loss against the last accepted checked loss, starting from the initial loss. A nonfinite state or a checked increase above twice the preceding loss restores the last accepted checkpoint and halves η. The pilot also rejects nonfinite evaluations. This guard is stricter than the archived trainer's pre-update loss check.

The nominal pilot deadline is τ = 2,000, with τ counting the sum of the accepted step sizes. The primary runs also cap attempted updates, including rejected intervals, at 16,000. Each figure and comparison table uses a common observed window. It shows the recorded checkpoint at or before the requested time. Earlier archive checkpoints beyond the chosen window are excluded from those comparisons. The raw histories retain their full available span. A missing crossing means there was no qualifying observation in the stated window.

The three matched references are the existing mod-59 histories at γ = 1.25, 4.0, and 5.0 in `results/B_map/`. Their original files, pinned source commits, and SHA-256 digests are in the manifest. The γ = 5.0 history comes from the original wide sweep, and the γ = 1.25 and 4.0 histories come from the richness extension.

Training used Apple M3 Pro, macOS 15.8.2, Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, and single-threaded OpenBLAS 0.3.21 per run. To repeat a primary condition, run the pilot from the repository root with the desired richness.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/run_depth_pilot.py --p 59 --frac 0.40 --gamma 4.0 --seed 0 \
  --width1 224 --width2 224 --tau-max 2000 --max-updates 16000 \
  --outdir /tmp/three-layer-pilot
```

## Files and checks

Each new JSON contains the saved step, τ, step size η, train and held-out accuracies and losses, first-layer Fourier IPR, and preactivation RMS values. The paired NPZ saves W, U, A and an exact embedded copy of the JSON. The manifest includes both run types, their SHA-256 hashes, accepted and attempted update counts where recorded, and timing and scale diagnostics. Initialization diagnostics include the output response to a single proposed step before restoring the starting parameters.

The depth tests check paired cancellation, finite-difference gradients for all three maps, and checkpoint writes after bounded and rejected updates. The run validation checks the seed-0 data split, initial scale and endpoint accuracy/loss/IPR, log timing and finite values, and exact agreement between the saved checkpoint and JSON history. [Numerical tests](../../tests/test_depth_pilot.py)

Compare these pilots with the four-layer runs and the added training fractions in the [Matched-depth extension](matched-depth/).

The [80% and 90% follow-up](high-fraction/) extends the three-depth setup to γ = 0.75, 2, and 5 and reports both accuracy and loss.
