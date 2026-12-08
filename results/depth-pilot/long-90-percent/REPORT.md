# Longer depth replays at 90% training

The modulo-59 runs use α = 0.90, γ = 5, and the original optimizer and ordered seed-0 split. The shared observed window ends at **τ = 10,000.00**. The first recorded 90% held-out times for two, three, and four learned maps are 38.32 / — / —. At their last retained checkpoints inside the window, held-out accuracies were **100.00% / 0.29% / 0.86%** and held-out score losses were **9.623e-06 / 0.8984 / 1.043**. No deeper run sustained 90% held out within the shared window. [Methods and commands](README.md) · [Manifest](manifest.csv) · [Comparison and post-fit measurements](comparison.csv) · [Aligned time comparisons](synchronized.csv) · [Replay verification](replay-verification.csv)

## Actual horizons

The two-map trainer counts accepted updates in its history. The deeper trainers report both accepted and attempted updates, including rejected work. The raw histories and final weights retain each actual endpoint.

| Maps | Old saved τ | New saved τ | Accepted | Attempted | Rollbacks | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 115.04 | 10,000.08 | 71,424 | — | 10 | time limit |
| 3 | 1,474.42 | 10,000.00 | 71,378 | 71,474 | 5 | time limit |
| 4 | 505.00 | 10,000.00 | 142,890 | 165,445 | 15 | time limit |

## Shared-window accuracy and loss

Both charts use the same shared τ cutoff. The right panels expand the later observations on a linear time axis. The colored vertical guides mark the earlier saved endpoints for each corresponding depth.

![Shared-window train and held-out accuracy for two, three and four learned maps](figures/accuracy.png)

![Shared-window train and held-out score loss for two, three and four learned maps](figures/loss.png)

| Maps | Last observed τ | Train | Held out | Train loss | Held-out loss | τ99 train | Held out at fit | Best post-fit held out | First held-out τ90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 9,890.23 | 100.00% | 100.00% | 1.095e-06 | 9.623e-06 | 24.00 | 0.00% | 100.00% | 38.32 |
| 3 | 10,000.00 | 100.00% | 0.29% | 0.0214 | 0.8984 | 30.32 | 1.44% | 2.30% | — |
| 4 | 10,000.00 | 100.00% | 0.86% | 0.002579 | 1.043 | 38.56 | 0.29% | 2.30% | — |

## Post-fit behavior

The best score beyond the old endpoint uses checkpoints strictly after that depth's previous saved τ. Sustained high accuracy uses at least three consecutive post-fit observations at or above 90% over at least 100 τ. A dash indicates no observation or interval meeting the stated condition.

| Maps | Window | Best held out beyond old end | Post-fit τ25 / τ50 / τ75 / τ90 | Intermediate plateau | Longest sustained ≥90% interval | Sustained interval reaches last observation |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | replay shared window | 100.00% | 32.16 / 34.08 / 36.16 / 38.32 | No | 38.32–9,890.23 | Yes |
| 2 | full saved replay | 100.00% | 32.16 / 34.08 / 36.16 / 38.32 | No | 38.32–10,000.08 | Yes |
| 3 | replay shared window | 1.44% | — / — / — / — | No | — | — |
| 3 | full saved replay | 1.44% | — / — / — / — | No | — | — |
| 4 | replay shared window | 2.30% | — / — / — / — | No | — | — |
| 4 | full saved replay | 2.30% | — / — / — / — | No | — | — |

## Replay verification

The two-map checkpoint continuation preserves the original logged prefix and passes its scheduled adaptive check at step 2,000. A separate replay from initialization reached 90% at the same logged time, τ = 38.32, with different final weights at the old boundary. The matched-step columns compare the primary histories before the old terminal step. The independent bounded endpoint column compares terminal weights in a separate repeat of the old budget. Full differences appear in the verification CSV.

The four-map replay hit a disk-space error while saving at step 50,000. It resumed from the intact checked save at step 44,000 and τ = 2,928.88. The recovered history matches that saved prefix and the next three printed stability checks, through step 50,000. [Recovery instructions](README.md)

| Maps | Primary route | Shared preterminal post-update steps | Exact / within tolerance | Last matching prefix τ | First mismatching τ | Independent bounded endpoint weights exact |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | Checkpoint continuation | 86 | 86 / 86 | 109.04 | — | No |
| 3 | Replay | 134 | 134 / 134 | 1,460.88 | — | — |
| 4 | Replay | 139 | 139 / 139 | 487.97 | — | — |

## Final reversed-pair check

At the actual replay endpoints, the table divides the 348 held-out ordered pairs by whether their reversal appeared in the same training split.

| Maps | Saved τ | Reverse in training | Reverse absent |
| --- | --- | --- | --- |
| 2 | 10,000.08 | 312 / 312 | 36 / 36 |
| 3 | 10,000.00 | 1 / 312 | 0 / 36 |
| 4 | 10,000.00 | 3 / 312 | 0 / 36 |
