# Adjacent pairs 47/48 and 53/54

Across 16 settings, 1 reached 90% held out within their full observations and 1 reached it within their matched pair windows. All 16 ended at 100% train accuracy. The planned τ = 10,000 cutoff covered 15 settings. The three-times-90% rule stopped 1 setting early. The highest post-update peak with no 90% crossing was 83.92% for modulo 53 at γ = 10. [Methods](README.md) · [Run manifest](manifest.csv) · [Pairwise and loss data](pair-comparison.csv) · [Per-run windows](comparison.csv) · [Exact thresholds](thresholds.csv)

## Observed cutoffs and thresholds

Outcomes in the threshold table are out of four trials per richness. They use retained post-update checkpoints with actual horizons. A dash indicates an unobserved crossing in the specified window.

| γ | 25% held out | 50% held out | 75% held out | 90% held out | Reached τ = 10,000 |
| --- | --- | --- | --- | --- | --- |
| 1.25 | 0 | 0 | 0 | 0 | 4 |
| 4 | 1 | 0 | 0 | 0 | 4 |
| 5 | 3 | 0 | 0 | 0 | 4 |
| 10 | 4 | 3 | 2 | 1 | 3 |

| Pair | γ | Shared τ | Prime / composite saved τ | Prime / composite matched τ90 | Prime / composite full observed τ90 |
| --- | --- | --- | --- | --- | --- |
| 47 / 48 | 1.25 | 10,000.00 | 10,000.00 / 10,000.00 | — / — | — / — |
| 47 / 48 | 4 | 10,000.00 | 10,000.00 / 10,000.00 | — / — | — / — |
| 47 / 48 | 5 | 10,000.00 | 10,000.00 / 10,000.00 | — / — | — / — |
| 47 / 48 | 10 | 10,000.00 | 10,000.00 / 10,000.00 | — / — | — / — |
| 53 / 54 | 1.25 | 10,000.00 | 10,000.00 / 10,000.00 | — / — | — / — |
| 53 / 54 | 4 | 10,000.00 | 10,000.00 / 10,000.00 | — / — | — / — |
| 53 / 54 | 5 | 10,000.00 | 10,000.00 / 10,000.00 | — / — | — / — |
| 53 / 54 | 10 | 734.30 | 10,000.00 / 734.30 | — / 244.75 | — / 244.75 |

## Matched held-out accuracy and loss

Peaks exclude initialization. The runs used the same controls within each pair and richness, and the table uses the last observations in the common window. Modulo 47 peaked at 10.87% for γ = 4 and 8.38% for γ = 5.

| Pair | γ | Prime / composite peak | Prime / composite last held out | Prime / composite last held-out score loss |
| --- | --- | --- | --- | --- |
| 47 / 48 | 1.25 | 1.36% / 1.45% | 1.06% / 1.37% | 1.023 / 1.03 |
| 47 / 48 | 4 | 10.87% / 8.39% | 10.87% / 8.39% | 0.7171 / 0.7741 |
| 47 / 48 | 5 | 8.38% / 28.65% | 8.15% / 27.93% | 0.7405 / 0.6333 |
| 47 / 48 | 10 | 45.21% / 59.70% | 44.83% / 59.70% | 0.5528 / 0.5192 |
| 53 / 54 | 1.25 | 1.96% / 1.31% | 0.83% / 0.86% | 1.203 / 1.245 |
| 53 / 54 | 4 | 18.46% / 25.54% | 17.21% / 23.37% | 0.7864 / 0.7778 |
| 53 / 54 | 5 | 36.38% / 48.11% | 33.35% / 44.40% | 0.6943 / 0.6761 |
| 53 / 54 | 10 | 83.92% / 100.00% | 82.08% / 100.00% | 0.5022 / 0.1946 |

![Held-out accuracy for the two pairs at four richness values](figures/held-out-accuracy.png)

![Held-out score loss for the two pairs at four richness values](figures/held-out-loss.png)

## Factorization and step-size checks

| Prime / composite | Factorization | Composite full-period frequencies | Prime / composite chance |
| --- | --- | --- | --- |
| 47 / 48 | 2⁴ × 3 | 16 of 47 | 2.13% / 2.08% |
| 53 / 54 | 2 × 3³ | 18 of 53 | 1.89% / 1.85% |

Every cyclic modulus supports Fourier characters. Their periods are p/gcd(k,p), so the composites permit shorter periods. In this pair design parity, number of classes and examples, and number of parameters also change. Richness changes both output normalization and nominal first η. The numerical rollback counts and resulting η depend on the observed run. This comparison records discrete checkpoints, with exact coverage and stop labels in the manifest.

| Modulus | γ | Saved τ | Checked rollbacks | Initial logged η | Final η | Stop |
| --- | --- | --- | --- | --- | --- | --- |
| 48 | 1.25 | 10,000.00 | 2 | 0.32 | 0.3125 | time cutoff |
| 48 | 4 | 10,000.00 | 14 | 0.1 | 0.1401 | time cutoff |
| 47 | 5 | 10,000.00 | 18 | 0.08 | 0.08157 | time cutoff |
| 48 | 5 | 10,000.00 | 13 | 0.08 | 0.1794 | time cutoff |
| 47 | 10 | 10,000.00 | 31 | 0.04 | 0.07315 | time cutoff |
| 48 | 10 | 10,000.00 | 35 | 0.04 | 0.04258 | time cutoff |
| 54 | 1.25 | 10,000.00 | 0 | 0.32 | 0.4 | time cutoff |
| 54 | 4 | 10,000.00 | 11 | 0.1 | 0.1881 | time cutoff |
| 53 | 5 | 10,000.00 | 14 | 0.08 | 0.1401 | time cutoff |
| 54 | 5 | 10,000.00 | 14 | 0.08 | 0.1752 | time cutoff |
| 53 | 10 | 10,000.00 | 37 | 0.04 | 0.04061 | time cutoff |
| 54 | 10 | 734.30 | 0 | 0.04 | 0.09766 | three-times-90% stop |
