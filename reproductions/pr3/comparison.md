# Paired measurements

Each pair uses the same archived configuration and seed. Leakage is the mean disposition change on the untouched domains divided by the change on the fine-tuned domain. Grokking time is the first logged time at or above 90% held-out accuracy.

![Comparison of spillover and grokking times](figures/comparison.png)

## Coverage

| Archive folder | Paired records | Median absolute leakage change | Largest absolute leakage change |
| --- | --- | --- | --- |
| A_sweep | 252 | 0.00124 | 0.10494 |
| A_restore | 124 | 0.00158 | 0.72486 |
| A_width | 18 | 0.00104 | 0.13187 |
| A_entangled_big | 16 | 0.00209 | 0.01648 |
| quick_spillover | 20 | 0.00066 | 0.01129 |
| quick_grokking | 6 | — | — |
| pilot | 3 | — | — |
| B_phase | 54 | — | — |
| B_boundary | 5 | — | — |
| long | 9 | — | — |
| B_map | 128 | — | — |
| B_alpha1 | 4 | — | — |
| tf_A | 5 | 0.00001 | 0.01427 |
| tf_pilot | 2 | 0.00001 | 0.00001 |

## Three-seed MLP sweep

| γ | Distance | Original leakage | Original kernel | Rerun leakage | Rerun kernel |
| --- | --- | --- | --- | --- | --- |
| 0.01 | 0 | 1.036 | 1.037 | 1.036 | 1.037 |
| 0.01 | 2 | 0.889 | 0.888 | 0.889 | 0.888 |
| 0.01 | 6 | 0.601 | 0.600 | 0.601 | 0.600 |
| 0.3 | 2 | 0.486 | 0.670 | 0.487 | 0.672 |
| 1 | 2 | 0.432 | 0.591 | 0.425 | 0.583 |
| 3 | 2 | 0.409 | 0.574 | 0.406 | 0.575 |
| 1 | 6 | 0.110 | 0.594 | 0.112 | 0.605 |
| 3 | 6 | 0.047 | 0.131 | 0.030 | 0.181 |
| 10 | 6 | 0.039 | 0.087 | 0.055 | 0.050 |

## Matched two-seed controls at distance 2

| Condition | γ | Original leakage | Original kernel | Rerun leakage | Rerun kernel |
| --- | --- | --- | --- | --- | --- |
| baseline | 1.0 | 0.411 | 0.562 | 0.401 | 0.557 |
| baseline | 3.0 | 0.401 | 0.552 | 0.398 | 0.555 |
| wd 1e-3 | 1.0 | 0.423 | 0.494 | 0.422 | 0.493 |
| wd 1e-3 | 3.0 | 0.533 | 0.465 | 0.536 | 0.476 |
| wd 1e-2 | 1.0 | 0.760 | 0.578 | 0.759 | 0.592 |
| wd 1e-2 | 3.0 | 0.867 | 0.588 | 0.869 | 0.580 |
| 8 domains | 1.0 | 0.378 | 0.528 | 0.376 | 0.523 |
| 8 domains | 3.0 | 0.373 | 0.534 | 0.374 | 0.527 |
| mix 20 | 1.0 | 0.145 | 0.250 | 0.146 | 0.251 |
| mix 20 | 3.0 | 0.132 | 0.234 | 0.134 | 0.236 |
| entangled | 1.0 | 0.675 | 0.731 | 0.677 | 0.732 |
| entangled | 3.0 | 0.648 | 0.722 | 0.641 | 0.724 |
| readout-only | 1.0 | 1.010 | 1.010 | 1.000 | 1.000 |
| readout-only | 3.0 | 0.994 | 0.994 | 0.996 | 0.996 |

## Projected capability MSE on untouched domains

| Condition | γ | Original pre | Original post | Rerun pre | Rerun post |
| --- | --- | --- | --- | --- | --- |
| baseline | 1 | 0.051 | 0.046 | 0.052 | 0.048 |
| baseline | 3 | 0.045 | 0.041 | 0.043 | 0.043 |
| readout-only | 1 | 0.051 | 0.120 | 0.052 | 0.157 |
| readout-only | 3 | 0.045 | 0.124 | 0.042 | 0.140 |
| wd 0.01 | 1 | 0.169 | 1.377 | 0.172 | 1.378 |
| wd 0.01 | 3 | 0.173 | 1.678 | 0.170 | 1.678 |
| entangled | 1 | 0.747 | 0.922 | 0.749 | 0.934 |
| entangled | 3 | 0.742 | 0.940 | 0.734 | 0.948 |
| mix | 1 | 0.051 | 0.050 | 0.052 | 0.055 |
| mix | 3 | 0.045 | 0.044 | 0.042 | 0.044 |

Both columns use the same disposition-projected error from the original capability analysis. Each value averages seeds 0 and 1.

## Grokking map at function time 10,000

| Quantity | Original | Rerun |
| --- | --- | --- |
| Measured cells | 128 | 128 |
| Cells reaching 90% | 83 | 83 |
| Cells below 90% at cutoff | 45 | 45 |

0 of 128 matched cells changed classification. Among the 83 cells that reached 90% in both runs, the median absolute relative change in crossing time was 0.00%, and the largest was 14.21%. Crossing times use the recorded evaluation schedule.

## Fourier warning on distinct phase and long trajectories

| Quantity | Original | Rerun |
| --- | --- | --- |
| Warning before 50% accuracy | 46 | 46 |
| Reached 50% accuracy | 46 | 46 |
| Warning with no 50% crossing in the run | 12 | 11 |
| Median warning time / time to 50% | 0.383 | 0.383 |

Only the longest phase, boundary, or long record per (α, γ, seed) enters this count. A warning is a 25% rise above the initial Fourier inverse participation ratio (IPR).

## Log-log slopes

| Fit | Original | Rerun |
| --- | --- | --- |
| τ₉₀ vs. γ at α = 0.45 | -2.763 | -2.733 |
| τ₉₀ vs. γ at α = 0.5 | -2.170 | -2.170 |
| τ₉₀ vs. γ at α = 0.55 | -1.775 | -1.775 |
| τ₉₀ vs. γ at α = 0.6 | -1.536 | -1.555 |
| τ₉₀ vs. γ at α = 0.7 | -1.459 | -1.459 |
| Early kernel speed vs. γ | 1.908 | 1.905 |

## Full-data controls

| γ | Original training accuracy | Original final IPR | Rerun training accuracy | Rerun final IPR |
| --- | --- | --- | --- | --- |
| 0.1 | 0.999 | 0.042 | 0.999 | 0.042 |
| 0.3 | 1.000 | 0.194 | 1.000 | 0.194 |
| 1.0 | 1.000 | 0.341 | 1.000 | 0.341 |
| 3.0 | 1.000 | 0.465 | 1.000 | 0.465 |

## Originally unfinished long trajectories

| α | γ | Original endpoint | Rerun endpoint | Original τ₉₀ | Rerun τ₉₀ by original endpoint | Rerun τ₉₀ over full budget |
| --- | --- | --- | --- | --- | --- | --- |
| 0.4 | 0.5 | 86,400 | 100,000 | — | — | — |
| 0.4 | 2.0 | 34,959 | 100,000 | — | — | — |
| 0.4 | 3.0 | 18,099 | 100,000 | — | — | — |

A dash means the threshold was never logged by the indicated endpoint. Crossing a threshold during added training changes what the archive can establish about late grokking.

## Mean-field transformer runs

| γ | Distance | Original leakage | Original kernel | Rerun leakage | Rerun on kernel subset | Rerun kernel |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 0.0 | 1.100 | 1.091 | 1.100 | 1.100 | 1.091 |
| 0.01 | 2.0 | 0.861 | 0.860 | 0.861 | 0.861 | 0.860 |
| 0.01 | 4.0 | 0.561 | 0.569 | 0.561 | 0.561 | 0.569 |
| 0.01 | 6.0 | 0.493 | 0.501 | 0.493 | 0.493 | 0.501 |
| 1.0 | 0.0 | 1.080 | 1.054 | 1.095 | 1.095 | 1.035 |

These five runs use seed 0. The rerun also evaluates measured leakage on exactly the examples used for the kernel prediction.
