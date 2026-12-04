# Longer modulo 71/72 and odd clocks 73/75

This follow-up extends the modulo-71 and modulo-72 runs at γ = 1.25 from the earlier τ = 10,000 observation cutoff to τ = 20,000. It also tests the odd prime 73 and the nearby odd composite 75 at γ = 4. All four use the same two-layer square activation, α = 40%, width 512, seed 0, paired initialization, and zero decay. [Manifest and SHA-256](manifest.csv) · [Run windows](comparison.csv) · [Matched pair data](pair-comparison.csv) · [Thresholds and score loss](thresholds.csv) · [Replay verification](replay-verification.csv)

## Full observations

| Modulus | γ | Last τ | First 90% held-out τ | Train accuracy | Held-out accuracy | Held-out score loss |
| --- | --- | --- | --- | --- | --- | --- |
| 71 | 1.25 | 20,000.00 | 13,104.40 | 100.00% | 95.07% | 0.7593 |
| 72 | 1.25 | 20,000.00 | 5,523.60 | 100.00% | 100.00% | 0.397 |
| 73 | 4 | 772.27 | 257.37 | 100.00% | 100.00% | 0.1668 |
| 75 | 4 | 728.75 | 242.87 | 100.00% | 100.00% | 0.06949 |

Each pair uses the earlier saved endpoint as its matched boundary, capped at its own planned cutoff. A dash indicates an unobserved crossing in the requested window.

| Pair | γ | Shared τ | Prime / composite matched τ90 | Prime / composite matched held out |
| --- | --- | --- | --- | --- |
| 71 / 72 | 1.25 | 20,000.00 | 13,104.40 / 5,523.60 | 95.07% / 100.00% |
| 73 / 75 | 4 | 728.75 | 257.37 / 242.87 | 100.00% / 100.00% |

![Full held-out accuracy and score loss trajectories for both follow-up clock pairs](figures/comparison.png)

The middle panels use a linear time axis to show the longer 71/72 trajectories after τ = 5,000. The left and right panels show the full saved histories.

## Longer-run verification

The longer 71 and 72 histories replay the original initialization with both early stops disabled. The pinned reference trajectories ended at τ = 10,000. The replay comparison aligns the retained observations by accepted step before the old terminal step and compares τ, η, both accuracies, both losses, and Fourier IPR. It records exact equality and floating-point agreement at relative tolerance 2 × 10⁻⁶ and absolute tolerance 10⁻⁸. The original end-of-budget check can affect later updates, so the prefix comparison stops before that boundary. [Earlier 71/72 archive](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/957dff6569f699798b37e1d394b8eb9621d44e88/results/modulus-comparison/larger-neighbors/REPORT.md)

| Modulus | Prior final held out | Prior final held-out loss | Shared checkpoints | All fields exact | Exact excluding IPR | Within tolerance | Max absolute IPR difference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 71 | 85.59% | 0.8592 | 141 | 141 | 141 | 141 | 0 |
| 72 | 98.81% | 0.5823 | 141 | 120 | 141 | 141 | 5.551e-17 |

## Odd clocks

The second pair holds parity fixed. Modulo 75 factors as 3 × 5², and both clocks are odd. Both support cyclic Fourier characters. Their frequencies have period p/gcd(k,p), so modulo 75 permits shorter periods. Clock size, the number of input pairs, and the number of parameters still differ.

The 73 and 75 trials use τ = 10,000 and the earlier three-times-90% stop. The manifest records whether that rule triggered. The saturation-and-stable-IPR rule is disabled in both studies. All four histories contain the retained train and held-out accuracies and vector-score losses, exact function times, accepted steps, and IPR. Verification reproduced the initialization, first update, and last saved accuracy, loss, and IPR from the exact inputs and final weights. The runs used Python 3.12.7 and NumPy 1.26.4 with single-threaded OpenBLAS on arm64 macOS. [Pinned trainer](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/1301ec48b19aad6bba27c5d5f6d64d727137e52a/scripts/run_grokking_long.py)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_grokking_long.py --p 71 --frac 0.4 --gamma 1.25 --N 512 --seed 0 --wd 0.0 \
  --tau_max 20000 --no_stop --save_every_s 120 --outdir /tmp/clock-followups
python scripts/run_grokking_long.py --p 75 --frac 0.4 --gamma 4.0 --N 512 --seed 0 --wd 0.0 \
  --tau_max 10000 --no_stop --stop_factor 3 --save_every_s 120 --outdir /tmp/clock-followups
```
