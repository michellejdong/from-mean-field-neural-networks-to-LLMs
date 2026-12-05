# Modulo 59 at 50% training and extreme richness

The sweep schedules 13 richness values from 100 to 10,000,000,000. This archive has verified saved data for 13 settings. The six previously reported histories and checkpoints are unchanged. Each run uses the same seed-0 split, width 512, quadratic activation, paired initialization, and zero weight decay. The nominal initial step is 0.4/γ. The original adaptive trainer targets τ = 10,000 and stops sooner at three times the first recorded 90% held-out crossing or at its native stability limit. The trainer uses float32 weights, NumPy 1.26.4, and single-threaded OpenBLAS 0.3.21 on arm64 macOS. [Availability](availability.json) · [Manifest](manifest.csv) · [Importable histories](histories.json) · [Candidate audit](extension-source-audit.json)

## Actual observation windows and compute

| γ | State | Stop reason | Saved τ | Accepted updates | Rejected updates | Rollbacks | First held τ90 | Updates to 90% | Peak held out | Final held out | Accepted η range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | archived reference | three-times-90% stop | 5.116 | 1,279 | 0 | 0 | 1.704 | 426 | 100.00% | 100.00% | 0.004–0.004 |
| 1,000 | archived reference | three-times-90% stop | 0.305 | 1,525 | 205 | 1 | 0.1016 | 508 | 100.00% | 100.00% | 0.0002–0.0002 |
| 10,000 | finished | three-times-90% stop | 0.020375 | 2,030 | 464 | 2 | 0.00679 | 679 | 100.00% | 100.00% | 1e-05–1.25e-05 |
| 50,000 | finished | three-times-90% stop | 0.0038587 | 3,487 | 971 | 3 | 0.001286 | 1,286 | 100.00% | 100.00% | 1e-06–1.25e-06 |
| 100,000 | finished | three-times-90% stop | 0.0018212 | 3,314 | 960 | 3 | 0.000607 | 1,214 | 100.00% | 100.00% | 5e-07–6.25e-07 |
| 250,000 | finished | three-times-90% stop | 0.00072875 | 5,784 | 2,178 | 4 | 0.00024288 | 2,343 | 100.00% | 100.00% | 1e-07–1.5625e-07 |
| 500,000 | finished | three-times-90% stop | 0.00036432 | 12,260 | 6,727 | 7 | 0.00012144 | 2,686 | 100.00% | 100.00% | 1.5259e-08–5e-08 |
| 750,000 | finished | three-times-90% stop | 0.00022926 | 9,784 | 4,328 | 6 | 7.6417e-05 | 2,468 | 100.00% | 100.00% | 1.6276e-08–3.3333e-08 |
| 1,000,000 | finished | three-times-90% stop | 0.00017195 | 8,515 | 2,444 | 5 | 5.7313e-05 | 2,468 | 100.00% | 100.00% | 1.5625e-08–2.5e-08 |
| 10,000,000 | finished | three-times-90% stop | 1.7192e-05 | 12,486 | 2,453 | 6 | 5.7305e-06 | 2,935 | 100.00% | 100.00% | 7.8125e-10–2.5e-09 |
| 100,000,000 | finished | three-times-90% stop | 1.7168e-06 | 45,612 | 16,396 | 14 | 5.7227e-07 | 7,120 | 100.00% | 100.00% | 1.6941e-11–1.25e-10 |
| 1,000,000,000 | finished | three-times-90% stop | 1.6206e-07 | 140,656 | 46,599 | 31 | 5.4019e-08 | 7,189 | 100.00% | 100.00% | 4.6365e-13–1.25e-11 |
| 10,000,000,000 | finished | three-times-90% stop | 1.6198e-08 | 519,740 | 159,937 | 89 | 5.3994e-09 | 13,082 | 100.00% | 100.00% | 1.1479e-14–1.25e-12 |

![Held-out accuracy and loss over function time and accepted updates, with the retained step schedules](compute-and-accuracy.png)

Thresholds use the first saved post-update observation at or above 90%. The peak uses the best saved post-update held-out accuracy. Open circles in the figure mark running checkpoints, and the vertical rule marks 1,279 accepted updates. A rejected update is one discarded when the numerical guard restores the previous checkpoint. Counting the size of each discarded interval gives the rejected-update total. Accepted step sizes come from the retained update intervals. For the two historical runs the original step stayed constant after initialization, as verified by their short accepted schedules and retained function times. The manifest records the step size at the threshold update. [Accepted step-size intervals](accepted-step-sizes.csv) · [Rejected updates and rollbacks](rollbacks.csv) · [Observation-only patch](compute-observations.patch)

![Richness times the first held-out 90% function time alongside the accepted updates used to get there](thresholds-by-richness.png)

The left panel multiplies each recorded crossing time by γ so a flat band would correspond to crossing times that scale as 1/γ. The right panel shows the accepted updates required to reach the same checkpoint. Open markers indicate runs with interim endpoints.

## Matched time and update counts

The common window for all included settings reaches τ = 1.6198e-08 on the function-time axis and 1,279 on the accepted-update axis. The following comparison keeps the original 1,279-update budget even when a setting has fewer saved updates. Each value comes from the last recorded point at or before the budget. The CSV also pairs each higher richness with the two historical runs and marks comparisons that use only an initialization sample. [Common, fixed-budget, and pairwise measurements](matched-windows.csv)

| γ | Saved update | Saved τ | Train | Held out | Covers 1,279 updates |
| --- | --- | --- | --- | --- | --- |
| 100 | 1,279 | 5.116 | 100.00% | 100.00% | Yes |
| 1,000 | 1,214 | 0.2428 | 100.00% | 100.00% | Yes |
| 10,000 | 1,214 | 0.01214 | 100.00% | 100.00% | Yes |
| 50,000 | 1,214 | 0.001214 | 99.48% | 86.44% | Yes |
| 100,000 | 1,214 | 0.000607 | 99.89% | 92.07% | Yes |
| 250,000 | 1,214 | 0.0001214 | 2.30% | 1.09% | Yes |
| 500,000 | 1,214 | 6.07e-05 | 2.30% | 1.09% | Yes |
| 750,000 | 1,214 | 4.0467e-05 | 2.30% | 1.09% | Yes |
| 1,000,000 | 1,214 | 3.035e-05 | 2.30% | 1.09% | Yes |
| 10,000,000 | 1,214 | 3.035e-06 | 2.30% | 1.09% | Yes |
| 100,000,000 | 1,214 | 1.5175e-07 | 9.37% | 0.40% | Yes |
| 1,000,000,000 | 1,214 | 1.5175e-08 | 9.37% | 0.40% | Yes |
| 10,000,000,000 | 1,214 | 1.5175e-09 | 9.37% | 0.40% | Yes |

The same split and native adaptive rule are used across the sweep. The measurements track accepted step-size intervals and restored updates. Verification recomputed the seeded split, initialization, first accepted update when present, and saved endpoint from the exact archived weights. [Original queue and trainer](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/fa72967c8fbbb7a82ee14c274be80b7ffd994e99/scripts/night_queue.py#L32-L56) · [First six settings](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/tree/bc54271510775f1d21808f234cf77ec30e92dad6/results/mod59-extreme-richness) · [Two original phase records](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/tree/aeff1fe06eccb3b5a547b519811ccaf600f2e7c8/results/high-richness-wide-sweep)
