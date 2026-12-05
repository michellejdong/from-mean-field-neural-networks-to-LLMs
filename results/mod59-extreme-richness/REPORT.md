# Modulo 59 at 50% training and extreme richness

The six scheduled settings use γ = 100, 1,000, 10,000, 100,000, 1,000,000, and 10,000,000. This archive has 6 of those settings with verified saved data. The two earlier records are reused under their original pin. Each new run starts with the same seed-0 split, width 512, quadratic activation, paired initialization, and zero weight decay. The nominal initial step is 0.4/γ. The original adaptive trainer targets τ = 10,000 and stops sooner at three times the first recorded 90% held-out crossing or at its native stability limit. [Availability](availability.json) · [Manifest](manifest.csv) · [Importable histories](histories.json)

## Actual observation windows and compute

| γ | State | Stop reason | Saved τ | Accepted updates | Rejected updates | First held τ90 | Updates to 90% | Peak held out | Final held out | Accepted η range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | archived reference | three-times-90% stop | 5.116 | 1,279 | 0 | 1.704 | 426 | 100.00% | 100.00% | 0.004–0.004 |
| 1,000 | archived reference | three-times-90% stop | 0.305 | 1,525 | 205 | 0.1016 | 508 | 100.00% | 100.00% | 0.0002–0.0002 |
| 10,000 | finished | three-times-90% stop | 0.020375 | 2,030 | 464 | 0.00679 | 679 | 100.00% | 100.00% | 1e-05–1.25e-05 |
| 100,000 | finished | three-times-90% stop | 0.0018212 | 3,314 | 960 | 0.000607 | 1,214 | 100.00% | 100.00% | 5e-07–6.25e-07 |
| 1,000,000 | finished | three-times-90% stop | 0.00017195 | 8,515 | 2,444 | 5.7313e-05 | 2,468 | 100.00% | 100.00% | 1.5625e-08–2.5e-08 |
| 10,000,000 | finished | three-times-90% stop | 1.7192e-05 | 12,486 | 2,453 | 5.7305e-06 | 2,935 | 100.00% | 100.00% | 7.8125e-10–2.5e-09 |

![Held-out accuracy and loss over function time and accepted updates, with the retained step schedules](compute-and-accuracy.png)

Thresholds use the first saved post-update observation at or above 90%. The peak uses the best saved post-update held-out accuracy. Open circles in the figure mark running checkpoints. A rejected update is one discarded when the numerical guard restores the previous checkpoint. Counting the size of each discarded interval gives the rejected-update total. Accepted step sizes come from the retained update intervals. For the two historical runs the original step stayed constant after initialization, as verified by their short accepted schedules and retained function times. The manifest records the step size at the threshold update. [Accepted step-size intervals](accepted-step-sizes.csv) · [Rejected updates and rollbacks](rollbacks.csv) · [Observation-only patch](compute-observations.patch)

## Matched time and update counts

The common window for all included settings reaches τ = 1.7192e-05 on the function-time axis and 1,279 on the accepted-update axis. The CSV also pairs each higher richness with both earlier settings where available. Each value comes from the last recorded point inside its window. The table records its actual time and accepted update number, and marks windows with only an initialization sample. [Common and pairwise measurements](matched-windows.csv)

The same split and native adaptive rule are used across the sweep. The new measurements track accepted step-size intervals and restored updates without changing the optimizer. Verification recomputed the seeded split, initialization, first accepted update, and saved endpoint from the seeding and exact archived weights. [Original queue and trainer](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/fa72967c8fbbb7a82ee14c274be80b7ffd994e99/scripts/night_queue.py#L32-L56) · [Pinned earlier archive](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/tree/aeff1fe06eccb3b5a547b519811ccaf600f2e7c8/results/high-richness-wide-sweep)
