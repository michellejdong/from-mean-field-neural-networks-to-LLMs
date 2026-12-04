# Higher richness across the modulo-59 phase map

This extension adds γ = 10, 20, 50, 100, and 1,000 across the original 14 training fractions from 30% through 95%. The archive contains 5/70 finished original-window records, 1 additional interim record, and 0 finished continuations. The first four richness values have priority. [Original phase map](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/fa72967c8fbbb7a82ee14c274be80b7ffd994e99/docs/results_map.md) · [Availability](availability.json) · [Coverage by cell](phase-grid.csv) · [Manifest](manifest.csv) · [Raw histories for import](histories.json)

## Actual saved coverage

| Training | γ | Window | State | Native stop | Saved τ | First held τ90 | Held out | Rollbacks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40% | 10 | original window | archived reference | three-times-90% stop | 308.91 | 102.95 | 100.00% | 0 |
| 35% | 10 | original window | interim | running checkpoint | 305.00 | — | 21.79% | 0 |
| 40% | 20 | original window | finished | three-times-90% stop | 61.20 | 20.40 | 100.00% | 0 |
| 40% | 50 | original window | finished | three-times-90% stop | 13.71 | 4.57 | 100.00% | 0 |
| 40% | 100 | original window | finished | three-times-90% stop | 5.75 | 1.92 | 100.00% | 0 |
| 50% | 10 | original window | finished | three-times-90% stop | 81.50 | 27.16 | 100.00% | 0 |

![First recorded 90% crossings and actual saved horizons by training fraction and richness](phase-coverage.png)

The left panel shows the first saved post-update 90% crossing. The right panel shows each cell's most recent verified horizon. Pending cells are blank. The availability ledger distinguishes interim checkpoints, restored stability endpoints, early stops after crossing, and saves at the planned cutoff.

## Matched comparisons

At each training fraction the archive compares every available higher γ with γ = 10 through the smaller saved horizon, capped at τ = 10,000 for the original window. Both values come from their last observation at or before that shared cutoff. The table includes each time, held-out accuracy and loss, Fourier IPR, and whether 90% was recorded inside the comparison. A longer paired window is available when both settings have a saved continuation. [Matched measurements](matched-richness.csv)

| Training | γ | Window | Shared τ | Held out at γ = 10 | Held out at higher γ | Change (points) |
| --- | --- | --- | --- | --- | --- | --- |
| 40% | 20 | original | 61.20 | 54.43% | 100.00% | +45.57 |
| 40% | 50 | original | 13.71 | 0.10% | 100.00% | +99.90 |
| 40% | 100 | original | 5.75 | 0.00% | 100.00% | +100.00 |


![Held-out change at the same clock and training fraction](matched-richness.png)

## Protocol and archived states

The two-layer model uses the original seed-0 ordered-pair split for each fraction, width 512, quadratic activation, paired initialization, and zero weight decay. The original wide-sweep queue uses the adaptive trainer through τ = 10,000, disables the saturation-and-stable-IPR rule, and stops at three times the recorded held-out 90% threshold when that comes sooner. The original-window file is preserved for any priority run that reached τ = 10,000 below 90%. Its continuation starts from those exact weights through a planned τ = 50,000 with the same stopping rule. The native resume routine starts a new stability-check interval and logging schedule. A stability-limit endpoint preserves the restored weights at the time the next attempted step cannot be taken. [Historical queue](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/fa72967c8fbbb7a82ee14c274be80b7ffd994e99/scripts/night_queue.py#L32-L56) · [Measurement patch](rollback-observations.patch) · [Rollback measurements](rollbacks.csv)

The modulo-59 40%-training γ = 10 record was reused from the clock study under its original pin. New states were checked against the seeded data and the exact saved weights. The raw log includes accepted function time, accepted steps, score loss, accuracy, and Fourier IPR. The structured rollback log includes attempted and restored times, step counts, and the next proposed step size. Immutable interim checkpoints are sourced from the JSON embedded in the native saved weights.
