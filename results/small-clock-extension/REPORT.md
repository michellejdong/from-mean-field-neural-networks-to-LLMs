# Small-clock thresholds

The complete comparison has 55 seed-0 settings. The 33 new histories at γ = 0.4, 2, and 5 join the previous 22 at γ = 1.25 and 4.0. The tables use saved checkpoints at or before each cutoff. [Protocol](README.md) · [Run manifest](manifest.csv) · [All threshold rows](thresholds.csv)

## Held-out target counts

The initialization-only column is a separate count within the runs that have no observed post-update crossing. Each cutoff has the same denominator of 55 settings.

| τ cutoff | Target | Reached after update | Below target | Short | Initialization-only |
| --- | --- | --- | --- | --- | --- |
| 100 | 25% | 2 | 53 | 0 | 3 |
| 100 | 50% | 0 | 55 | 0 | 0 |
| 100 | 75% | 0 | 55 | 0 | 0 |
| 100 | 90% | 0 | 55 | 0 | 0 |
| 1000 | 25% | 2 | 53 | 0 | 3 |
| 1000 | 50% | 0 | 55 | 0 | 0 |
| 1000 | 75% | 0 | 55 | 0 | 0 |
| 1000 | 90% | 0 | 55 | 0 | 0 |
| 10000 | 25% | 2 | 53 | 0 | 3 |
| 10000 | 50% | 0 | 55 | 0 | 0 |
| 10000 | 75% | 0 | 55 | 0 | 0 |
| 10000 | 90% | 0 | 55 | 0 | 0 |

## Post-update crossings by τ = 10,000

| p | γ | Target | First post-update τ | Peak |
| --- | --- | --- | --- | --- |
| 5 | 0.4 | 25% | 0.8 | 33.33% |
| 5 | 1.25 | 25% | 0.64 | 33.33% |

## Initialization-only crossings by τ = 10,000

| p | γ | Target | Initial held-out accuracy |
| --- | --- | --- | --- |
| 5 | 2.0 | 25% | 33.33% |
| 5 | 4.0 | 25% | 33.33% |
| 5 | 5.0 | 25% | 33.33% |

## Clocks 10, 12, and 15

These peaks start with the first accepted update. Chance is 10.00% for p = 10, 8.33% for p = 12, and 6.67% for p = 15.

| p | γ | Peak by τ = 100 | Peak by τ = 1,000 | Peak by τ = 10,000 |
| --- | --- | --- | --- | --- |
| 10 | 0.4 | 11.67% | 11.67% | 11.67% |
| 10 | 1.25 | 1.67% | 1.67% | 1.67% |
| 10 | 2.0 | 5.00% | 5.00% | 5.00% |
| 10 | 4.0 | 5.00% | 5.00% | 5.00% |
| 10 | 5.0 | 5.00% | 5.00% | 5.00% |
| 12 | 0.4 | 0.00% | 0.00% | 0.00% |
| 12 | 1.25 | 0.00% | 0.00% | 0.00% |
| 12 | 2.0 | 1.16% | 1.16% | 1.16% |
| 12 | 4.0 | 5.81% | 5.81% | 5.81% |
| 12 | 5.0 | 0.00% | 0.00% | 0.00% |
| 15 | 0.4 | 5.19% | 5.19% | 5.19% |
| 15 | 1.25 | 5.93% | 5.93% | 5.93% |
| 15 | 2.0 | 2.22% | 2.22% | 2.22% |
| 15 | 4.0 | 2.22% | 2.22% | 2.22% |
| 15 | 5.0 | 2.96% | 2.96% | 2.96% |

![Held-out accuracy after the first update for clocks 10, 12, and 15](figures/clocks-10-12-15.png)

## Parity and primality

The counts below give post-update crossings by τ = 10,000. All prime clocks here are odd, while the composite group contains all five even clocks and the odd clocks 9 and 15. The number of training and held-out pairs and the chance benchmark also change with modulus. These groups give descriptive comparisons within p = 5–15.

| Group | Runs | 25% | 50% | 75% | 90% |
| --- | --- | --- | --- | --- | --- |
| Even | 25 | 0 | 0 | 0 | 0 |
| Odd | 30 | 2 | 0 | 0 | 0 |
| Prime | 20 | 2 | 0 | 0 | 0 |
| Composite | 35 | 0 | 0 | 0 | 0 |
| Odd composite | 10 | 0 | 0 | 0 | 0 |
