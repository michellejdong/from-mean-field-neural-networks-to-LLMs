# Larger neighboring prime and composite clocks

This comparison covers 59/60, 61/62, 71/72, and 83/84 at γ = 1.25 and 4. Of the 16 runs, 11 reached 90% held-out accuracy by the planned τ = 10,000 cutoff, including 10 of the 14 new runs. The count was 8 of eight at γ = 4 and 3 of eight at γ = 1.25. Within the pair-matched windows, 11 reached 90%. All 16 runs ended at 100% training accuracy. Among the runs without a recorded 90% crossing, the largest post-update peak was 85.59% for p = 71 at γ = 1.25. [Methods and reproduction](README.md) · [Manifest](manifest.csv) · [Pair accuracy and loss summaries](pair-comparison.csv) · [Per-run windows](comparison.csv) · [Thresholds](thresholds.csv)

## Settings and factorization

| Prime | Composite | Composite factorization | Prime train / held out | Composite train / held out | Prime / composite chance | Composite nonzero frequencies with full period |
| --- | --- | --- | --- | --- | --- | --- |
| 59 | 60 | 2² × 3 × 5 | 1,392 / 2,089 | 1,440 / 2,160 | 1.69% / 1.67% | 16 of 59 |
| 61 | 62 | 2 × 31 | 1,488 / 2,233 | 1,538 / 2,306 | 1.64% / 1.61% | 30 of 61 |
| 71 | 72 | 2³ × 3² | 2,016 / 3,025 | 2,074 / 3,110 | 1.41% / 1.39% | 24 of 71 |
| 83 | 84 | 2² × 3 × 7 | 2,756 / 4,133 | 2,822 / 4,234 | 1.20% / 1.19% | 24 of 83 |

For any of these cyclic clocks, Fourier frequency k repeats with period `p / gcd(k,p)`. The prime clocks have full period for every nonzero k. The composite clocks also have shorter periods. For example, k = 21 has period four modulo 84. Even clocks have a single unpaired Nyquist frequency. The Fourier IPR therefore describes concentration within each run, with a different set of available frequencies at each clock size.

Each prime is compared with the next integer. All comparisons use the same richness, seed, width, and target fraction within a pair. Parity, modulus, number of classes and examples, and number of trained parameters change alongside factorization, so the rows describe these adjacent settings.

## Cutoff coverage and milestones

The planned cutoff is the same for each run. The matched cutoff is the shorter saved interval in each pair and richness. A short trace can already have a recorded 90% crossing. A dash shows an unobserved threshold in the stated window. Every recorded 90% crossing fell within its pair's matched window. Both clocks reached 90% in 5 pair settings. The composite crossed earlier in 4 settings and the prime crossed earlier in 1.

| Moduli | γ | Shared τ | Prime and composite saved τ | Prime and composite matched τ90 | Prime and composite full observed τ90 |
| --- | --- | --- | --- | --- | --- |
| 59 / 60 | 1.25 | 10,000.00 | 10,000.00 / 10,000.00 | — / — | — / — |
| 59 / 60 | 4 | 3,666.06 | 4,114.28 / 3,666.06 | 1,371.39 / 1,221.97 | 1,371.39 / 1,221.97 |
| 61 / 62 | 1.25 | 10,000.00 | 10,000.00 / 10,000.00 | — / — | — / — |
| 61 / 62 | 4 | 2,449.51 | 2,449.51 / 2,748.89 | 816.41 / 916.21 | 816.41 / 916.21 |
| 71 / 72 | 1.25 | 10,000.00 | 10,000.00 / 10,000.00 | — / 5,523.60 | — / 5,523.60 |
| 71 / 72 | 4 | 772.27 | 867.19 / 772.27 | 289.00 / 257.37 | 289.00 / 257.37 |
| 83 / 84 | 1.25 | 3,921.60 | 4,663.60 / 3,921.60 | 1,554.40 / 1,307.20 | 1,554.40 / 1,307.20 |
| 83 / 84 | 4 | 578.44 | 649.22 / 578.44 | 216.37 / 192.80 | 216.37 / 192.80 |

The counts below are out of eight per richness and window type, with milestones counted only after step zero. Effective coverage refers to whether the trace reaches that analysis window's boundary.

| Window | γ | Target | Train crossed | Held out crossed | Effective coverage | Short without held-out crossing |
| --- | --- | --- | --- | --- | --- | --- |
| Matched | 1.25 | 25% | 8 | 4 | 8 | 0 |
| Matched | 1.25 | 50% | 8 | 4 | 8 | 0 |
| Matched | 1.25 | 75% | 8 | 4 | 8 | 0 |
| Matched | 1.25 | 90% | 8 | 3 | 8 | 0 |
| Matched | 4 | 25% | 8 | 8 | 8 | 0 |
| Matched | 4 | 50% | 8 | 8 | 8 | 0 |
| Matched | 4 | 75% | 8 | 8 | 8 | 0 |
| Matched | 4 | 90% | 8 | 8 | 8 | 0 |
| Planned | 1.25 | 25% | 8 | 4 | 6 | 0 |
| Planned | 1.25 | 50% | 8 | 4 | 6 | 0 |
| Planned | 1.25 | 75% | 8 | 4 | 6 | 0 |
| Planned | 1.25 | 90% | 8 | 3 | 6 | 0 |
| Planned | 4 | 25% | 8 | 8 | 0 | 0 |
| Planned | 4 | 50% | 8 | 8 | 0 | 0 |
| Planned | 4 | 75% | 8 | 8 | 0 | 0 |
| Planned | 4 | 90% | 8 | 8 | 0 | 0 |

These saved endpoints are consistent with the configured three-times-90% stop.

| Modulus | γ | Recorded τ consistent with stop trigger | Actual saved τ | Final held out |
| --- | --- | --- | --- | --- |
| 59 | 4 | 1,371.39 | 4,114.28 | 100.00% |
| 60 | 4 | 1,221.97 | 3,666.06 | 100.00% |
| 61 | 4 | 816.41 | 2,449.51 | 100.00% |
| 62 | 4 | 916.21 | 2,748.89 | 100.00% |
| 71 | 4 | 289.00 | 867.19 | 100.00% |
| 72 | 4 | 257.37 | 772.27 | 100.00% |
| 83 | 1.25 | 1,554.40 | 4,663.60 | 100.00% |
| 84 | 1.25 | 1,307.20 | 3,921.60 | 100.00% |
| 83 | 4 | 216.37 | 649.22 | 100.00% |
| 84 | 4 | 192.80 | 578.44 | 100.00% |

## Accuracy and score loss in matched windows

Peaks exclude initialization. Values at the matched boundary use each run's own last retained checkpoint within that boundary. 16 of the 16 full observed histories had a post-update peak above their own uniform-guess benchmark.

| Moduli | γ | Prime post-update peak (τ) | Composite post-update peak (τ) | Prime and composite train at last | Prime and composite held out at last |
| --- | --- | --- | --- | --- | --- |
| 59 / 60 | 1.25 | 2.35% (2,465.20) | 3.24% (2,073.60) | 100.00% / 100.00% | 2.20% / 2.92% |
| 59 / 60 | 4 | 100.00% (2,585.31) | 100.00% (1,726.86) | 100.00% / 100.00% | 100.00% / 100.00% |
| 61 / 62 | 1.25 | 4.39% (10,000.00) | 3.21% (9,826.00) | 100.00% / 100.00% | 4.39% / 2.95% |
| 61 / 62 | 4 | 100.00% (1,452.69) | 100.00% (1,726.86) | 100.00% / 100.00% | 100.00% / 100.00% |
| 71 / 72 | 1.25 | 85.59% (10,000.00) | 98.81% (10,000.00) | 100.00% / 100.00% | 85.59% / 98.81% |
| 71 / 72 | 4 | 100.00% (458.44) | 100.00% (408.50) | 100.00% / 100.00% | 100.00% / 100.00% |
| 83 / 84 | 1.25 | 100.00% (1,957.60) | 100.00% (1,744.40) | 100.00% / 100.00% | 100.00% / 100.00% |
| 83 / 84 | 4 | 100.00% (272.75) | 100.00% (242.87) | 100.00% / 100.00% | 100.00% / 100.00% |

The paired values below are prime first and composite second. The late range uses retained observations at τ ≥ 1,000. The threshold CSV gives the first retained crossing and its loss for both train and held-out examples.

| Moduli | γ | Train loss at last | Held-out loss at last | Lowest held-out loss after update | Late held-out accuracy | Last Fourier IPR |
| --- | --- | --- | --- | --- | --- | --- |
| 59 / 60 | 1.25 | 0.000831 / 0.001221 | 1.481 / 1.491 | 0.4945 / 0.4944 | 1.48%–2.35% / 2.13%–3.24% | 0.0439 / 0.0469 |
| 59 / 60 | 4 | 0.0003835 / 0.0002718 | 0.2208 / 0.1544 | 0.2147 / 0.1544 | 59.21%–100.00% / 82.59%–100.00% | 0.2013 / 0.2356 |
| 61 / 62 | 1.25 | 0.001951 / 0.003363 | 1.521 / 1.59 | 0.4946 / 0.4946 | 2.73%–4.39% / 1.91%–3.21% | 0.0470 / 0.0444 |
| 61 / 62 | 4 | 0.006623 / 0.005266 | 0.1437 / 0.1442 | 0.1437 / 0.1442 | 95.75%–100.00% / 93.19%–100.00% | 0.2359 / 0.2397 |
| 71 / 72 | 1.25 | 0.006253 / 0.004282 | 0.8592 / 0.5823 | 0.495 / 0.495 | 5.88%–85.59% / 9.58%–98.81% | 0.1215 / 0.1519 |
| 71 / 72 | 4 | 0.005772 / 0.02569 | 0.1352 / 0.1177 | 0.1352 / 0.09791 | — / — | 0.2491 / 0.2728 |
| 83 / 84 | 1.25 | 0.003096 / 0.002096 | 0.04433 / 0.0307 | 0.04433 / 0.0307 | 19.74%–100.00% / 47.73%–100.00% | 0.3198 / 0.3381 |
| 83 / 84 | 4 | 0.006323 / 0.004279 | 0.03924 / 0.02807 | 0.03924 / 0.02807 | — / — | 0.3306 / 0.3465 |

## Retained trajectories at γ = 1.25

The plots show full retained traces, with a dot or square marking each endpoint and a vertical dotted line for any pair window shorter than τ = 10,000. The held-out panels in the accuracy plots include a 90% guide.

![Training and held-out accuracy at gamma 1.25](figures/accuracy-g1.25.png)

![Training and held-out score loss at gamma 1.25](figures/loss-g1.25.png)

![Fourier inverse participation ratio at gamma 1.25](figures/ipr-g1.25.png)

## Retained trajectories at γ = 4

![Training and held-out accuracy at gamma 4](figures/accuracy-g4.0.png)

![Training and held-out score loss at gamma 4](figures/loss-g4.0.png)

![Fourier inverse participation ratio at gamma 4](figures/ipr-g4.0.png)
