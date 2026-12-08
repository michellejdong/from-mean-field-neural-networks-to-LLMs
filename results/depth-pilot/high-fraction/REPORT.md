# Depth comparison at 80% and 90% training

This study compares the existing two-map modulo-59 runs with twelve new three- and four-map runs at γ = 0.75, 2, and 5 for each fraction. All six two-map references reached 90% held-out accuracy within the shared windows. All twelve new runs reached 99% training accuracy within those windows. The highest deeper post-fit held-out accuracy in a full window was 2.59% for 4 maps at 80% training and γ = 5. No new run reached 25% held out after fitting or met the intermediate plateau rule in its full observed window. [Methods and dimensions](README.md) · [Manifest](manifest.csv) · [Comparison](comparison.csv) · [Post-fit data](post-fit.csv) · [Reversed-pair data](reversed-pairs.csv)

## Shared observed windows

Every fraction and richness uses its own three-depth window. Each maximum is the smallest endpoint observed for the group, capped at τ = 2,000. The last observed τ can differ among models within a group because retained checkpoints are logged at discrete times.

| Train fraction | γ | Shared τ | Depth setting the bound | Two maps saved τ | Three maps saved τ | Four maps saved τ |
| --- | --- | --- | --- | --- | --- | --- |
| 80.00% | 0.75 | 1,945.20 | 2 | 1,945.20 | 2,000.00 | 1,981.32 |
| 80.00% | 2 | 432.25 | 2 | 432.25 | 2,000.00 | 1,982.52 |
| 80.00% | 5 | 122.00 | 2 | 122.00 | 2,000.00 | 745.61 |
| 90.00% | 0.75 | 1,635.60 | 2 | 1,635.60 | 2,000.00 | 1,981.32 |
| 90.00% | 2 | 384.80 | 2 | 384.80 | 2,000.00 | 1,982.52 |
| 90.00% | 5 | 115.04 | 2 | 115.04 | 1,474.42 | 505.00 |

| Window | Depth | Runs | Reached 99% train | Reached 90% held out | Post-fit plateau |
| --- | --- | --- | --- | --- | --- |
| Shared | 2 | 6 | 6 | 6 | 0 |
| Shared | 3 | 6 | 6 | 0 | 0 |
| Shared | 4 | 6 | 6 | 0 | 0 |
| Full | 2 | 6 | 6 | 6 | 0 |
| Full | 3 | 6 | 6 | 0 | 0 |
| Full | 4 | 6 | 6 | 0 | 0 |

## Matched accuracy and loss

The figures and comparison table use the same matched windows. Loss is half mean squared vector-score error on the indicated split. The 90% lines in the accuracy figures are held-out guides. The loss plots use a logarithmic vertical scale where all recorded losses are positive.

![Training and held-out accuracy at 80% training](figures/accuracy-80.png)

![Training and held-out loss at 80% training](figures/loss-80.png)

![Training and held-out accuracy at 90% training](figures/accuracy-90.png)

![Training and held-out loss at 90% training](figures/loss-90.png)

| Train fraction | γ | Maps | Last observed τ | Train | Held out | Train loss | Held-out loss | First held-out τ90 | Observed behavior |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 80.00% | 0.75 | 2 | 1,945.20 | 100.00% | 100.00% | 0.006152 | 0.03383 | 648.40 | delayed high generalization |
| 80.00% | 0.75 | 3 | 1,938.04 | 100.00% | 0.57% | 0.145 | 1.371 | — | stayed low in the window |
| 80.00% | 0.75 | 4 | 1,934.83 | 99.89% | 1.58% | 0.1298 | 2.353 | — | stayed low in the window |
| 80.00% | 2 | 2 | 432.25 | 100.00% | 100.00% | 0.005346 | 0.02706 | 144.00 | delayed high generalization |
| 80.00% | 2 | 3 | 408.50 | 100.00% | 0.72% | 0.1156 | 1.322 | — | stayed low in the window |
| 80.00% | 2 | 4 | 408.20 | 100.00% | 1.72% | 0.08452 | 1.896 | — | stayed low in the window |
| 80.00% | 5 | 2 | 122.00 | 100.00% | 100.00% | 0.004216 | 0.01868 | 40.64 | delayed high generalization |
| 80.00% | 5 | 3 | 115.52 | 100.00% | 0.72% | 0.08941 | 1.047 | — | stayed low in the window |
| 80.00% | 5 | 4 | 115.50 | 100.00% | 2.16% | 0.03368 | 1.363 | — | stayed low in the window |
| 90.00% | 0.75 | 2 | 1,635.60 | 100.00% | 100.00% | 0.006903 | 0.02604 | 545.20 | delayed high generalization |
| 90.00% | 0.75 | 3 | 1,630.18 | 100.00% | 0.00% | 0.1943 | 1.172 | — | stayed low in the window |
| 90.00% | 0.75 | 4 | 1,627.75 | 99.39% | 1.15% | 0.183 | 1.634 | — | stayed low in the window |
| 90.00% | 2 | 2 | 384.80 | 100.00% | 100.00% | 0.005748 | 0.02156 | 128.20 | delayed high generalization |
| 90.00% | 2 | 3 | 364.00 | 100.00% | 1.44% | 0.1579 | 1.171 | — | stayed low in the window |
| 90.00% | 2 | 4 | 363.75 | 99.94% | 1.15% | 0.1167 | 1.749 | — | stayed low in the window |
| 90.00% | 5 | 2 | 115.04 | 100.00% | 100.00% | 0.004121 | 0.01399 | 38.32 | immediate high generalization |
| 90.00% | 5 | 3 | 109.04 | 100.00% | 1.44% | 0.1256 | 1.002 | — | stayed low in the window |
| 90.00% | 5 | 4 | 109.03 | 100.00% | 1.44% | 0.04296 | 1.217 | — | stayed low in the window |

## Full endpoints of the new runs

The twelve new runs ended 5 at the time limit, 7 at the update limit. Accepted update counts exclude rejected intervals, and attempts include them. Full endpoints can extend past a matched window or set its boundary.

| Train fraction | γ | Maps | Saved τ | Accepted / attempted | Stop | Train / held out | Train loss / held-out loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 80.00% | 0.75 | 3 | 2,000.00 | 11,176 / 11,188 | time limit | 100.00% / 0.57% | 0.1422 / 1.385 |
| 80.00% | 0.75 | 4 | 1,981.32 | 15,988 / 16,000 | update limit | 99.89% / 1.72% | 0.1266 / 2.382 |
| 80.00% | 2 | 3 | 2,000.00 | 12,281 / 12,300 | time limit | 100.00% / 0.72% | 0.04324 / 1.494 |
| 80.00% | 2 | 4 | 1,982.52 | 15,993 / 16,000 | update limit | 100.00% / 1.58% | 0.01436 / 1.422 |
| 80.00% | 5 | 3 | 2,000.00 | 14,342 / 14,352 | time limit | 100.00% / 0.86% | 0.01592 / 0.9914 |
| 80.00% | 5 | 4 | 745.61 | 15,870 / 16,000 | update limit | 100.00% / 2.59% | 0.008894 / 1.016 |
| 90.00% | 0.75 | 3 | 2,000.00 | 11,176 / 11,188 | time limit | 100.00% / 0.00% | 0.1764 / 1.233 |
| 90.00% | 0.75 | 4 | 1,981.32 | 15,988 / 16,000 | update limit | 99.62% / 1.72% | 0.1602 / 1.773 |
| 90.00% | 2 | 3 | 2,000.00 | 11,176 / 11,183 | time limit | 100.00% / 1.15% | 0.06348 / 1.222 |
| 90.00% | 2 | 4 | 1,982.52 | 15,993 / 16,000 | update limit | 100.00% / 0.29% | 0.01622 / 1.212 |
| 90.00% | 5 | 3 | 1,474.42 | 15,977 / 16,000 | update limit | 100.00% / 0.86% | 0.02805 / 1.072 |
| 90.00% | 5 | 4 | 505.00 | 15,850 / 16,000 | update limit | 100.00% / 1.72% | 0.0117 / 1.103 |

## Full-window post-fit milestones

The fit is the first saved point with at least 99% training accuracy. The threshold columns use checkpoints strictly after that fit point. A dash indicates an unobserved milestone. The companion CSV gives both shared and full windows, losses at fit, time of the post-fit peak, and the exact plateau measurements.

| Train fraction | γ | Maps | τ99 train | Held out at fit | Post-fit peak | Post-fit τ25 | Post-fit τ50 | Post-fit τ75 | Post-fit τ90 | Held out at end |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 80.00% | 0.75 | 2 | 127.20 | 0.00% | 100.00% | 485.60 | 545.20 | 612.00 | 648.40 | 100.00% |
| 80.00% | 0.75 | 3 | 343.62 | 0.72% | 1.01% | — | — | — | — | 0.57% |
| 80.00% | 0.75 | 4 | 863.43 | 1.15% | 2.30% | — | — | — | — | 1.72% |
| 80.00% | 2 | 2 | 50.40 | 0.00% | 100.00% | 114.20 | 128.20 | 135.80 | 144.00 | 100.00% |
| 80.00% | 2 | 3 | 80.90 | 0.43% | 1.58% | — | — | — | — | 0.72% |
| 80.00% | 2 | 4 | 162.19 | 1.58% | 2.16% | — | — | — | — | 1.58% |
| 80.00% | 5 | 2 | 20.16 | 0.00% | 100.00% | 34.08 | 38.32 | 40.64 | 40.64 | 100.00% |
| 80.00% | 5 | 3 | 25.44 | 0.43% | 1.44% | — | — | — | — | 0.86% |
| 80.00% | 5 | 4 | 32.42 | 1.01% | 2.59% | — | — | — | — | 2.59% |
| 90.00% | 0.75 | 2 | 191.60 | 0.29% | 100.00% | 432.40 | 514.40 | 514.40 | 545.20 | 100.00% |
| 90.00% | 0.75 | 3 | 485.62 | 0.86% | 1.15% | — | — | — | — | 0.00% |
| 90.00% | 0.75 | 4 | 1,369.45 | 1.15% | 2.01% | — | — | — | — | 1.72% |
| 90.00% | 2 | 2 | 60.00 | 0.00% | 100.00% | 107.80 | 114.20 | 121.00 | 128.20 | 100.00% |
| 90.00% | 2 | 3 | 102.00 | 1.44% | 1.44% | — | — | — | — | 1.15% |
| 90.00% | 2 | 4 | 204.25 | 2.30% | 2.30% | — | — | — | — | 0.29% |
| 90.00% | 5 | 2 | 24.00 | 0.00% | 100.00% | 32.16 | 34.08 | 36.16 | 38.32 | 100.00% |
| 90.00% | 5 | 3 | 30.32 | 1.44% | 2.30% | — | — | — | — | 0.86% |
| 90.00% | 5 | 4 | 38.56 | 0.29% | 2.30% | — | — | — | — | 1.72% |

## Sustained intermediate plateaus

The pilot rule uses at least three consecutive post-fit measurements from 25% to below 90% held out, with a span of at least 100 τ and a spread of at most five percentage points.

No saved shared or full window met the sustained intermediate plateau rule.

## Reversed-pair diagnostic

The seed-0 80% split has 534 held-out pairs with their reverse in training and 162 with their reverse absent, including 12 diagonal pairs in the latter group. At 90%, the counts are 312 and 36, with four diagonals in the latter group. The table below shows 90% split accuracy and loss at each run's own endpoint. All six two-map endpoints scored 100% in both groups. The complete CSV also covers 80%. [Endpoint subgroup values](reversed-pairs.csv)

| γ | Maps | Saved τ | Reverse in train | Reverse absent | Loss, in train / absent |
| --- | --- | --- | --- | --- | --- |
| 0.75 | 2 | 1,635.60 | 312/312 (100.00%) | 36/36 (100.00%) | 0.02603 / 0.02608 |
| 0.75 | 3 | 2,000.00 | 0/312 (0.00%) | 0/36 (0.00%) | 1.236 / 1.207 |
| 0.75 | 4 | 1,981.32 | 4/312 (1.28%) | 2/36 (5.56%) | 1.763 / 1.864 |
| 2 | 2 | 384.80 | 312/312 (100.00%) | 36/36 (100.00%) | 0.02144 / 0.02258 |
| 2 | 3 | 2,000.00 | 4/312 (1.28%) | 0/36 (0.00%) | 1.222 / 1.22 |
| 2 | 4 | 1,982.52 | 1/312 (0.32%) | 0/36 (0.00%) | 1.198 / 1.33 |
| 5 | 2 | 115.04 | 312/312 (100.00%) | 36/36 (100.00%) | 0.01396 / 0.0143 |
| 5 | 3 | 1,474.42 | 3/312 (0.96%) | 0/36 (0.00%) | 1.069 / 1.101 |
| 5 | 4 | 505.00 | 6/312 (1.92%) | 0/36 (0.00%) | 1.109 / 1.046 |
