# Three-layer pilot results

The primary comparison uses τ = 1,423.77, the common observed window across the three paired richness settings. The archived two-layer runs crossed 90% held out at τ ≈ 1,371 at γ = 4.0 and τ ≈ 978 at γ = 5.0. The three primary pilot runs had no 90% held-out crossing in the same window. All three primary pilots logged 100% train accuracy in that window. At γ = 5.0, the primary run stopped at τ = 1,423.77 after 16,000 attempted updates (update limit). [Protocol and model dimensions](README.md) · [Full-precision comparison](comparison.csv) · [Run manifest and checksums](manifest.csv)

## Primary accuracy comparison

Rows use each run's last recorded point at or before the common deadline. A dash in a milestone column means the threshold was never logged in that window. Lag is held-out crossing time minus training crossing time.

| γ | Model | Last logged τ | Updates | Train at last | Held out at last | Peak held out after step 0 | τ train ≥90% | τ held out ≥90% | Lag Δτ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.25 | Two-layer archive | 1,384.80 | 3,862 | 100.00% | 1.77% | 1.82% | 2.88 | — | — |
| 1.25 | Three layers, 224 × 224 | 1,383.75 | 6,524 | 100.00% | 0.81% | 1.91% | 9.12 | — | — |
| 4.0 | Two-layer archive | 1,371.39 | 8,894 | 100.00% | 90.23% | 90.23% | 2.50 | 1,371.39 | 1,368.89 |
| 4.0 | Three layers, 224 × 224 | 1,371.48 | 9,118 | 100.00% | 0.91% | 1.48% | 5.00 | — | — |
| 5.0 | Two-layer archive | 1,381.48 | 10,350 | 100.00% | 99.86% | 99.86% | 2.48 | 977.58 | 975.10 |
| 5.0 | Three layers, 224 × 224 | 1,423.77 | 15,828 | 100.00% | 0.77% | 1.39% | 4.28 | — | — |

![Training and held-out accuracy at the three matched richness settings](figures/accuracy-comparison.png)

## Same-width check at γ = 4.0

The 512 × 512 three-layer run has 352,768 parameters. Its update cap was 12,000 attempts. The three trajectories below are compared through their common τ = 248.51. In this window the width-matched three-layer model ended the shared window at 0.72% held out, and the archived two-layer model had no logged 90% held-out crossing in this narrower window.

| γ | Model | Last logged τ | Updates | Train at last | Held out at last | Peak held out after step 0 | τ train ≥90% | τ held out ≥90% | Lag Δτ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4.0 | Two-layer archive | 242.87 | 2,343 | 100.00% | 11.63% | 11.63% | 2.50 | — | — |
| 4.0 | Three layers, 224 × 224 | 242.87 | 2,343 | 100.00% | 0.77% | 1.48% | 5.00 | — | — |
| 4.0 | Three layers, 512 × 512 | 248.51 | 11,420 | 100.00% | 0.72% | 1.15% | 1.51 | — | — |

![Train and held-out accuracy for the same-width check and the two matched comparisons](figures/width-check.png)


## Post-fit milestones and semi-grokking

The first recorded 99% train accuracy defines the fit checkpoint. Post-fit metrics use strictly later checkpoints, while the held-out value at fit is reported separately. A sustained intermediate plateau requires at least three consecutive post-fit observations from 25% to below 90% held-out accuracy, spanning at least 100 units of τ and varying by at most five percentage points. None of the three-layer runs had a sustained intermediate plateau in its saved window. The primary and same-width shared-window rows are available alongside the full saved run rows. [Post-fit metrics](post-fit.csv)

| γ | Model | τ train 99% | Held out at fit | Best after step 0 | Best after fit | First post-fit τ at 25% | First post-fit τ at 50% | First post-fit τ at 75% | First post-fit τ at 90% | Final held out | Intermediate plateau |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.25 | Three layers, 224 × 224 | 35.68 | 0.48% | 1.91% | 1.34% | — | — | — | — | 0.86% | None |
| 4.0 | Three layers, 224 × 224 | 14.60 | 0.67% | 1.48% | 1.10% | — | — | — | — | 1.05% | None |
| 4.0 | Three layers, 512 × 512 | 3.54 | 0.19% | 1.15% | 0.86% | — | — | — | — | 0.72% | None |
| 5.0 | Three layers, 224 × 224 | 8.92 | 0.38% | 1.39% | 1.15% | — | — | — | — | 0.77% | None |

## Budgets and endpoints

The table gives the full saved horizon of each pilot, including observations beyond the common comparison window when present. Attempted updates include rejected intervals. Wall times are from the pilot runs.

| γ | Model | Saved τ | Accepted | Attempted | Rollbacks | Stop | Wall time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.25 | Three layers, 224 × 224 | 2,000.00 | 8,397 | 8,402 | 1 | time limit | 71.7 |
| 4.0 | Three layers, 224 × 224 | 2,000.00 | 11,869 | 11,869 | 0 | time limit | 101.0 |
| 5.0 | Three layers, 224 × 224 | 1,423.77 | 15,828 | 16,000 | 1 | update limit | 146.3 |
| 4.0 | Three layers, 512 × 512 | 248.51 | 11,420 | 12,000 | 3 | update limit | 416.7 |

## Initial scale

The bridge puts the two hidden preactivations on similar scales at initialization. The primary three-layer model's first proposed RMS score change was about 2.30× the two-layer value at each richness. The values below use one step at the nominal starting η, before any guard could halve it.

| γ | Model | RMS z₁ | RMS z₂ | Initial max absolute score | RMS first proposed score change | Starting η | First logged η |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.25 | Two-layer archive | 1.410 | — | 0 | 0.02322 | 0.32 | 0.32 |
| 1.25 | Three layers, 224 × 224 | 1.411 | 1.406 | 8.19e-07 | 0.05337 | 0.32 | 0.16 |
| 4.0 | Two-layer archive | 1.410 | — | 0 | 0.007257 | 0.1 | 0.1 |
| 4.0 | Three layers, 224 × 224 | 1.411 | 1.406 | 2.56e-07 | 0.01668 | 0.1 | 0.1 |
| 4.0 | Three layers, 512 × 512 | 1.410 | 1.411 | 0 | 0.0131 | 0.1 | 0.0125 |
| 5.0 | Two-layer archive | 1.410 | — | 0 | 0.005805 | 0.08 | 0.08 |
| 5.0 | Three layers, 224 × 224 | 1.411 | 1.406 | 2.05e-07 | 0.01334 | 0.08 | 0.04 |

The numerical checks cover gradients for all three maps, paired cancellation, the shared split, endpoint metrics from the saved weights, and bounded checkpoint creation. The comparisons describe these architectures, settings, and observed windows.
