# Matched modulus run report

The comparison contains 52 verified settings. There are 44 seed-0 settings across 22 clock sizes and eight additional seed checks. Two seed-0 mod-59 histories come from the richness-extension archive. All measurements use the two-layer square-activation model at width 512, target α = 0.40, zero weight decay, and the common cutoff τ = 10,000. The original mod-59 phase grid and the attention-model runs are separate collections. [Protocol and provenance](README.md) · [Editable run table](RUNS.md) · [Manifest and checksums](manifest.csv)

All 52 settings ended at 100% training accuracy. At γ = 1.25, none of the 22 primary settings crossed 90% held-out accuracy. At γ = 4.0, p = 59 was the only primary setting to cross. Its three seeds reached 90% training accuracy by τ = 2.7 and first crossed 90% held out between τ ≈ 1,371 and 1,727.

## Seed-0 outcomes

| Seed-0 group | γ | Early | Delayed | Held-out first | Intermediate | Low | Short | Missing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prime 5–15 | 1.25 | 0 | 0 | 0 | 0 | 4 | 0 | 0 |
| Prime 5–15 | 4.0 | 0 | 0 | 0 | 0 | 4 | 0 | 0 |
| Composite 5–15 | 1.25 | 0 | 0 | 0 | 0 | 7 | 0 | 0 |
| Composite 5–15 | 4.0 | 0 | 0 | 0 | 0 | 7 | 0 | 0 |
| Prime 17–59 | 1.25 | 0 | 0 | 0 | 0 | 11 | 0 | 0 |
| Prime 17–59 | 4.0 | 0 | 1 | 0 | 0 | 10 | 0 | 0 |

![Peak held-out accuracy by modulus, with separate prime and composite panels](figures/held-out-by-modulus.png)

At γ = 4.0 and seed 0, held-out accuracy peaked at 10.87% for p = 47, 18.46% for p = 53, and 100% for p = 59. These are the three largest clock sizes sampled.

## Small clocks from 5 through 15

In all 22 seed-0 runs from p = 5 through p = 15, the first held-out peak was at initialization and final held-out accuracy was 0%. The highest peak among the small primes was 33.33% at p = 5 at both richnesses. The highest among the composites was 16.33% at p = 9 at both richnesses. Paired initialization gives zero output in exact arithmetic, so its logged accuracy reflects how the numerical class scores and ties resolve.

None of the sampled composite settings reached 90% held out. Changing p also changes the number of pairs, the number of correct held-out pairs required to reach 90%, and the random-guess baseline. This comparison leaves the effect of primality alone unresolved. The Fourier characters on a cyclic clock obey χₖ(a + b) = χₖ(a)χₖ(b) for any integer modulus p, since χₖ(x) = exp(2πikx/p).

| p | Type | Train / held out | Held-out correct needed for 90% | Chance | Peak γ = 1.25 | Peak γ = 4.0 |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | prime | 10 / 15 | 14 / 15 (93.33%) | 20.00% | 33.33% | 33.33% |
| 6 | composite | 14 / 22 | 20 / 22 (90.91%) | 16.67% | 9.09% | 9.09% |
| 7 | prime | 20 / 29 | 27 / 29 (93.10%) | 14.29% | 17.24% | 17.24% |
| 8 | composite | 26 / 38 | 35 / 38 (92.11%) | 12.50% | 13.16% | 13.16% |
| 9 | composite | 32 / 49 | 45 / 49 (91.84%) | 11.11% | 16.33% | 16.33% |
| 10 | composite | 40 / 60 | 54 / 60 (90.00%) | 10.00% | 10.00% | 10.00% |
| 11 | prime | 48 / 73 | 66 / 73 (90.41%) | 9.09% | 13.70% | 13.70% |
| 12 | composite | 58 / 86 | 78 / 86 (90.70%) | 8.33% | 8.14% | 8.14% |
| 13 | prime | 68 / 101 | 91 / 101 (90.10%) | 7.69% | 9.90% | 9.90% |
| 14 | composite | 78 / 118 | 107 / 118 (90.68%) | 7.14% | 5.93% | 5.93% |
| 15 | composite | 90 / 135 | 122 / 135 (90.37%) | 6.67% | 5.93% | 5.93% |

![Training and held-out accuracy checkpoints for every clock from 5 through 15, grouped by prime and composite](figures/small-clock-curves.png)

## Seed checks at γ = 4.0

| p | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| 5 | low held-out · peak 33.33% | low held-out · peak 20.00% | low held-out · peak 26.67% |
| 12 | low held-out · peak 8.14% | low held-out · peak 6.98% | low held-out · peak 8.14% |
| 23 | low held-out · peak 4.10% | low held-out · peak 4.73% | low held-out · peak 5.36% |
| 59 | delayed crossing · τ 1,371.4 | delayed crossing · τ 1,727.1 | delayed crossing · τ 1,727.1 |

Changing seed changes both the paired parameter initialization and the train/held-out split. At p = 5, 12, and 23, all three seeds ended at 100% train accuracy and 0% held-out accuracy. The exact first train and held-out crossings, lags, and final accuracies are in the run table.

## Reading the Fourier IPR across moduli

The seed-0 initial IPR was 0.3397 at p = 5 and 0.0331 at p = 59. The number of nonconstant modes and the Nyquist contribution for even moduli change across clocks, so compare each trajectory with its own baseline. At p = 53 and γ = 4.0, seed 0 ended with a +109.8% change in IPR and a peak held-out accuracy of 18.46%. The manifest records the initial, peak, and final IPR and the percentage change from the initial value. The final value uses the saved endpoint, which can occur earlier after a crossing.
