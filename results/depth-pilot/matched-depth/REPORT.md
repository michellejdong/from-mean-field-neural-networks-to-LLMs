# Matched-depth results for modulo 59

This archive compares the archived two-layer model, the 224 × 224 three-layer model, and the 172 × 172 × 172 four-layer model. It includes the three richnesses at 40% training and the three larger fractions at γ = 5.0. There are ten new histories, including the exploratory run at 70% training and γ = 4.0. [Model and protocol](README.md) · [Raw history and checkpoint manifest](manifest.csv) · [Exact matched observations](comparison.csv) · [Post-fit observations in shared and full windows](post-fit.csv)

| α | Train pairs | Held-out pairs |
| --- | --- | --- |
| 40.00% | 1392 | 2089 |
| 50.00% | 1740 | 1741 |
| 60.00% | 2089 | 1392 |
| 70.00% | 2437 | 1044 |

## Richness comparison at 40% training

The shared window across the nine traces ends at τ = 389.73. The full archived 40% two-layer histories first crossed 90% held out at τ = 1,371.39 for γ = 4.0 and τ = 977.58 for γ = 5.0. The figure truncates every trace to the shared window.

![Two-, three-, and four-layer accuracy traces at 40% training for all three richness values](figures/richness-at-40.png)

The following rows use the shared window for each richness separately. Held-out milestones use observed checkpoints. The categories call a 90% crossing immediate if it occurs by twice the time of the first 99% train point, and delayed if it occurs later. Partial improvement uses the same timing criterion at 25% when no 90% crossing is observed.

| α | γ | Maps | Shared τ | Last logged τ | Train | Held out | τ train 99% | Held out at fit | Post-fit peak | τ held out 90% | Observed behavior |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40.00% | 1.25 | 2 | 1,584.87 | 1,554.40 | 100.00% | 1.63% | 9.28 | 0.00% | 1.82% | — | stayed low in the window |
| 40.00% | 1.25 | 3 | 1,584.87 | 1,552.81 | 100.00% | 0.81% | 35.68 | 0.48% | 1.34% | — | stayed low in the window |
| 40.00% | 1.25 | 4 | 1,584.87 | 1,584.87 | 100.00% | 1.39% | 81.70 | 1.63% | 1.58% | — | stayed low in the window |
| 40.00% | 4.0 | 2 | 939.16 | 916.21 | 100.00% | 55.72% | 7.90 | 0.00% | 55.72% | — | delayed partial improvement |
| 40.00% | 4.0 | 3 | 939.16 | 916.21 | 100.00% | 0.96% | 14.60 | 0.67% | 1.10% | — | stayed low in the window |
| 40.00% | 4.0 | 4 | 939.16 | 939.16 | 100.00% | 1.24% | 19.07 | 1.05% | 1.44% | — | stayed low in the window |
| 40.00% | 5.0 | 2 | 389.73 | 388.50 | 100.00% | 44.90% | 7.12 | 0.00% | 44.90% | — | delayed partial improvement |
| 40.00% | 5.0 | 3 | 389.73 | 388.20 | 100.00% | 0.77% | 8.92 | 0.38% | 1.10% | — | stayed low in the window |
| 40.00% | 5.0 | 4 | 389.73 | 389.73 | 100.00% | 1.10% | 11.46 | 1.10% | 1.87% | — | stayed low in the window |

## Training fractions at γ = 5.0

The new three- and four-layer fraction runs had no 90% held-out crossing in their matched windows. Across the six new higher-fraction depth runs' full saved horizons, 0 showed immediate high generalization, 0 delayed high generalization, and 0 partial improvement. Each panel and its rows use the shared window of the three depths at that fraction.

![Two-, three-, and four-layer accuracy traces at 50%, 60%, and 70% training and richness five](figures/fractions-at-g5.png)

| α | γ | Maps | Shared τ | Last logged τ | Train | Held out | τ train 99% | Held out at fit | Post-fit peak | τ held out 90% | Observed behavior |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50.00% | 5.0 | 2 | 386.82 | 366.75 | 100.00% | 100.00% | 10.32 | 0.00% | 100.00% | 81.60 | delayed high generalization |
| 50.00% | 5.0 | 3 | 386.82 | 366.75 | 100.00% | 0.52% | 13.20 | 0.29% | 1.21% | — | stayed low in the window |
| 50.00% | 5.0 | 4 | 386.82 | 386.82 | 100.00% | 1.55% | 15.30 | 0.63% | 1.90% | — | stayed low in the window |
| 60.00% | 5.0 | 2 | 387.49 | 366.75 | 100.00% | 100.00% | 14.00 | 0.00% | 100.00% | 57.60 | delayed high generalization |
| 60.00% | 5.0 | 3 | 387.49 | 366.75 | 100.00% | 1.58% | 16.80 | 1.08% | 1.58% | — | stayed low in the window |
| 60.00% | 5.0 | 4 | 387.49 | 387.49 | 100.00% | 1.87% | 19.28 | 1.15% | 2.37% | — | stayed low in the window |
| 70.00% | 5.0 | 2 | 747.14 | 732.97 | 100.00% | 100.00% | 15.84 | 0.00% | 100.00% | 45.68 | delayed high generalization |
| 70.00% | 5.0 | 3 | 747.14 | 731.58 | 100.00% | 0.67% | 21.36 | 1.05% | 1.34% | — | stayed low in the window |
| 70.00% | 5.0 | 4 | 747.14 | 747.14 | 100.00% | 1.53% | 30.60 | 1.05% | 1.72% | — | stayed low in the window |

## Post-fit behavior in the full new histories

The 99% training checkpoint sets the fit time. Post-fit milestones use strictly later checkpoints. No new trial showed a sustained intermediate plateau under the post-fit rule. A dash indicates an unobserved milestone. The table describes the saved windows, which can end before either a later improvement or a decline is observed.

| α | γ | Maps | Saved τ | Best after step 0 | τ train 99% | Held out at fit | Best post-fit | Post-fit τ25 | Post-fit τ50 | Post-fit τ75 | Post-fit τ90 | Final held out | Plateau | Observed behavior |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40.00% | 1.25 | 4 | 1,584.87 | 2.15% | 81.70 | 1.63% | 1.58% | — | — | — | — | 1.39% | None | stayed low in the window |
| 40.00% | 4.0 | 4 | 939.16 | 1.72% | 19.07 | 1.05% | 1.44% | — | — | — | — | 1.24% | None | stayed low in the window |
| 40.00% | 5.0 | 4 | 389.73 | 1.87% | 11.46 | 1.10% | 1.87% | — | — | — | — | 1.10% | None | stayed low in the window |
| 50.00% | 5.0 | 3 | 2,000.00 | 1.38% | 13.20 | 0.29% | 1.21% | — | — | — | — | 1.03% | None | stayed low in the window |
| 50.00% | 5.0 | 4 | 386.82 | 1.90% | 15.30 | 0.63% | 1.90% | — | — | — | — | 1.55% | None | stayed low in the window |
| 60.00% | 5.0 | 3 | 2,000.00 | 1.58% | 16.80 | 1.08% | 1.58% | — | — | — | — | 1.15% | None | stayed low in the window |
| 60.00% | 5.0 | 4 | 387.49 | 2.37% | 19.28 | 1.15% | 2.37% | — | — | — | — | 1.87% | None | stayed low in the window |
| 70.00% | 5.0 | 3 | 1,418.94 | 1.34% | 21.36 | 1.05% | 1.34% | — | — | — | — | 0.86% | None | stayed low in the window |
| 70.00% | 5.0 | 4 | 747.14 | 2.11% | 30.60 | 1.05% | 1.72% | — | — | — | — | 1.53% | None | stayed low in the window |
| 70.00% | 4.0 | 4 | 983.39 | 2.30% | 38.25 | 0.96% | 2.30% | — | — | — | — | 1.34% | None | stayed low in the window |

## Exploratory pair at 70% training and γ = 4.0

The four-layer run in this pair began before γ = 5.0 was selected for the added fractions. Its two-layer reference uses the same split and richness.

| α | γ | Maps | Shared τ | Last logged τ | Train | Held out | τ train 99% | Held out at fit | Post-fit peak | τ held out 90% | Observed behavior |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 70.00% | 4.0 | 2 | 181.60 | 181.60 | 100.00% | 100.00% | 18.60 | 0.00% | 100.00% | 60.50 | delayed high generalization |
| 70.00% | 4.0 | 4 | 181.60 | 171.68 | 100.00% | 1.72% | 38.25 | 0.96% | 2.30% | — | stayed low in the window |

## Initial scale, budgets, and instability

The bridge scaling uses `1/√(6 × incoming width)` at both internal bridges of the four-layer model. The table shows the measured preactivation RMS values and the RMS score change after one proposed step at nominal η for the 40%, γ = 5.0 setting.

| Maps | RMS z₁ | RMS z₂ | RMS z₃ | RMS first proposed score change |
| --- | --- | --- | --- | --- |
| 2 | 1.410 | — | — | 0.0058054 |
| 3 | 1.411 | 1.406 | — | 0.013343 |
| 4 | 1.413 | 1.405 | 1.611 | 0.04265 |

The following limits and runtimes apply to the new runs. The planned cap was τ = 2,000 or 16,000 attempted updates. Rollbacks rejected intervals whose checked states exceeded the guard.

| α | γ | Maps | Saved τ | Accepted | Attempted | Rollbacks | First logged η | Stop | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40.00% | 1.25 | 4 | 1,584.87 | 15987 | 16000 | 3 | 0.04 | update limit | 196.3 |
| 40.00% | 4.0 | 4 | 939.16 | 15945 | 16000 | 2 | 0.025 | update limit | 198.3 |
| 40.00% | 5.0 | 4 | 389.73 | 15851 | 16000 | 3 | 0.01 | update limit | 198.7 |
| 50.00% | 5.0 | 3 | 2,000.00 | 13917 | 13917 | 0 | 0.08 | time limit | 167.1 |
| 50.00% | 5.0 | 4 | 386.82 | 15790 | 16000 | 3 | 0.01 | update limit | 214.7 |
| 60.00% | 5.0 | 3 | 2,000.00 | 13917 | 13917 | 0 | 0.08 | time limit | 208.5 |
| 60.00% | 5.0 | 4 | 387.49 | 15804 | 16000 | 3 | 0.01 | update limit | 302.9 |
| 70.00% | 5.0 | 3 | 1,418.94 | 15990 | 16000 | 1 | 0.08 | update limit | 320.3 |
| 70.00% | 5.0 | 4 | 747.14 | 15890 | 16000 | 2 | 0.02 | update limit | 361.9 |
| 70.00% | 4.0 | 4 | 983.39 | 15927 | 16000 | 2 | 0.025 | update limit | 359.3 |
