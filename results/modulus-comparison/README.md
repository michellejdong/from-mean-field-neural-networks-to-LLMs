# Modular-addition modulus comparison

This is a matched comparison of the two-layer square-activation model across clock sizes. The primary sweep uses every integer from 5 through 15 and the larger primes 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, and 59. Each modulus has one seed-0 run at each richness, γ = 1.25 and 4.0. At γ = 4.0, moduli 5, 12, 23, and 59 also have runs at seeds 1 and 2. That gives 44 primary settings and eight additional seed checks. [Run report and charts](REPORT.md) · [Editable run table](RUNS.md) · [Full-precision manifest and checksums](manifest.csv)

The [adjacent-pair extension](adjacent-pairs/REPORT.md) compares 23/24, 31/32, 37/38, and 41/42 using the same protocol.

The [larger-neighbor extension](larger-neighbors/REPORT.md) compares 59/60, 61/62, 71/72, and 83/84 with recorded cutoff coverage and matched loss measurements.

The [47/48 and 53/54 extension](midrange-neighbors/REPORT.md) adds γ = 5 and 10 alongside the earlier richness values.

The [clock follow-up](clock-followups/REPORT.md) extends 71/72 to τ = 20,000 and compares the odd prime 73 with the odd composite 75.

## Protocol

Each input is an ordered pair `(a, b)` with `0 ≤ a, b < p`, represented by two one-hot blocks. The label is `(a + b) mod p`. All runs use width 512, square activation, zero weight decay, and target training fraction α = 0.40. The trainer permutes all p² pairs with the requested seed and uses the first `round(0.40 × p²)` for training. The remaining pairs are held out. The same seed gives both richnesses the same ordered split and paired initialization at each p. Changing seed changes the split and initialization together. [Dataset code](../../mfsafety/tasks.py) · [Long-run trainer](../../scripts/run_grokking_long.py)

Accuracy uses the full training or held-out split. The trainer's kernel probe uses the smaller of 300 and the number of held-out pairs, including all held-out pairs at the smallest moduli.

The full-batch trainer uses float32 weights and starts at η = 0.4/γ, or 0.32 and 0.10 for the two richnesses. Every 2,000 steps it can grow the step by 25% up to 0.4. Its normal stability check can restore the last accepted checkpoint, discard the rejected observations, and halve the step. Evaluations follow the nominal 40-per-decade schedule with extra evaluations at periodic saves and the endpoint. The common deadline is τ = 10,000. A positive run can end earlier at the first step at or above three times the trainer's scheduled 90% held-out crossing. The saturation stop is disabled.

The 50 new histories were trained on December 4, 2026, on Apple M3 Pro with macOS 15.8.2, Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, and single-threaded OpenBLAS 0.3.21 per run. The starting archive and the reused seed-0 mod-59 histories are pinned to commit `fa72967c8fbbb7a82ee14c274be80b7ffd994e99`. The four reused files were checked against the richness-extension SHA-256 manifest. [Source commit](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/commit/fa72967c8fbbb7a82ee14c274be80b7ffd994e99) · [Matched mod-59 histories](../B_map/richness-extension/summary.csv)

To repeat a run, choose the modulus, richness, and seed and run the archive trainer from that checkout.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/run_grokking_long.py --p 12 --frac 0.40 --gamma 4.0 --seed 0 \
  --N 512 --wd 0.0 --tau_max 10000 --no_stop --stop_factor 3 \
  --save_every_s 120 --outdir /tmp/modulus-comparison
```

## How to read the measurements

- A 90% crossing is the first saved observation with at least `ceil(0.90 × split size)` correct. The manifest lists both integer targets and the resulting attainable accuracies. For instance, p = 5 has 10 train and 15 held-out pairs, so the held-out target is 14 correct out of 15, or 93.33%. Uniform random guessing has expected accuracy 1/p.
- An **early crossing** occurs by twice the first logged 90% train time. A **delayed crossing** occurs later than that. This factor of two summarizes the timing in this comparison. The manifest retains both times and their difference in τ. A held-out crossing with no logged train crossing would be recorded separately.
- **Intermediate held-out** means a peak of at least 50% and below 90% with coverage to the cutoff. **Low held-out** means a peak below 50% with coverage to the cutoff. A missing history or a short history without a crossing stays unclassified. Peaks use available saved observations by the cutoff in every case.
- Fourier IPR measures how concentrated each input block's nonconstant Fourier power is, averaged with the trainer's power weights. The comparison shows initial, peak, and final IPR and the percentage change from the run's own baseline. There are p − 1 nonconstant frequencies. An even p also has a single unpaired Nyquist mode. Both affect the baseline across moduli. [IPR implementation](../../mfsafety/metrics.py)

## Files and validation

Each new JSON under `runs/` contains `config` and a `log` object with paired arrays including `step`, `tau`, `acc_tr`, `acc_te`, and `ipr`. Its companion `_weights.npz` contains the final weights and an exact embedded copy of the JSON. The two reused histories and weights stay in `results/B_map/`. The manifest gives repository-relative paths, each file's SHA-256, and the reuse commit where applicable. Blank milestones indicate no recorded crossing.

The verifier checked the saved settings, initial step, finite values, ordered checkpoints, exact train and held-out counts, and coverage through τ = 10,000 for every run below the target. It reconstructed both partitions and the paired initialization, verified the first observations at step 0 and after one Euler update, and recomputed endpoint accuracies, losses, and Fourier IPR from the saved weights. The split digests use ordered, little-endian, unsigned 32-bit indices `a × p + b`. For each modulus, the two seed-0 rows share both split digests and the initial IPR.

The [γ = 5 and 10 clock study](high-richness-coverage/REPORT.md) compares the recorded clock sizes and the new moduli 55–58 at the same planned cutoff.

The [very-high-richness comparison](very-high-richness/REPORT.md) adds γ = 20, 50, 100, and 1,000 at modulo 10 and modulo 54.
