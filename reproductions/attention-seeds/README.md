# Does γ = 4 outperform γ = 2 across seeds?

The seed-0 rerun favored γ = 2. Across 16 new paired seeds, γ = 4 averaged **73.55%** held-out accuracy and γ = 2 averaged **71.50%**. γ = 4 won 11 pairs, tied two, and lost three. Its mean advantage was **2.04 percentage points** (paired 95% bootstrap interval 0.86 to 3.26). We held seed 0 out of this estimate because its reversal prompted the study. [Individual seed results](paired-seeds.csv)

A follow-up ran the same 16 pairs on Sandybridge. γ = 4 won 15 pairs there and led by 3.62 percentage points on average, compared with 2.04 points on Haswell. [Cross-kernel comparison](sandybridge/README.md)

![Paired accuracy differences and controlled seed-zero comparisons](ranking.png)

## How the ranking varied

The median difference was +2.20 percentage points. The two-sided exact sign test gave p = 0.057 across the 14 untied pairs. The bootstrap interval estimates the size of the mean effect, while the sign test uses just the direction of each untied result. At the logged evaluation nearest function time 500, γ = 4 also led by 2.04 points on average (12 wins, one tie, three losses). None of the 32 new-seed fits reached 90% held-out accuracy.

All 16 γ = 4 fits reached the 30,000-step cap. Eight γ = 2 fits reached the same cap, and the other eight reached function time 3,000 first. Across the 16 held-out sets, γ = 4 recorded a net 52 additional correct classifications. Fifty came from pairs whose reversal was absent from training. [Endpoint counts and matched-time observations](per-fit.csv)

| Seed | γ = 2 correct / 159 | γ = 4 correct / 159 | Difference (percentage points) |
| ---: | ---: | ---: | ---: |
| 1 | 108 | 115 | +4.40 |
| 2 | 95 | 106 | +6.92 |
| 3 | 113 | 118 | +3.14 |
| 4 | 114 | 119 | +3.14 |
| 5 | 122 | 120 | -1.26 |
| 6 | 120 | 118 | -1.26 |
| 7 | 115 | 122 | +4.40 |
| 8 | 113 | 121 | +5.03 |
| 9 | 125 | 127 | +1.26 |
| 10 | 104 | 106 | +1.26 |
| 11 | 105 | 111 | +3.77 |
| 12 | 108 | 108 | +0.00 |
| 13 | 103 | 108 | +3.14 |
| 14 | 128 | 128 | +0.00 |
| 15 | 114 | 111 | -1.89 |
| 16 | 132 | 133 | +0.63 |

## Why seed 0 lost 15 correct answers

Rescoring both saved γ = 4 checkpoints on one machine reproduced 121/159 (76.1%) for the archive and 106/159 (66.7%) for the previous Linux rerun. Both models fitted all 370 training pairs and correctly classified all 101 held-out pairs whose reversal appeared in training. On the other 58 pairs, the archive solved 20 and the rerun solved five. Comparing individual examples, 16 went from correct to wrong and one went from wrong to correct. The difference is present in the trained weights. [Predictions for every test pair](seed0-predictions.csv)

The logged trajectories had already separated well before the 30,000-step cap. Near function time 5.2, the two recorded training losses differed by about 0.00000003. At time 9.8 they differed by 0.00684, with both logs recording a step size of 0.1. The original trainer could retain evaluations from subsequently rolled-back updates, so its early log alone cannot identify the first divergence on the retained trajectory. The full controlled runs below provide an independent check. [Recorded losses and accuracies at comparable times](seed0-early.csv)

| Seed 0, γ = 4 | Correct / 159 | Accuracy | Correct on the 58 pairs with no training reversal | Retained steps | Restores |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original archived checkpoint | 121 | 76.1% | 20 | 30,125 | – |
| Previous Linux rerun | 106 | 66.7% | 5 | 30,000 | – |
| Linux, Haswell, original trainer | 133 | 83.6% | 32 | 30,403 | 12 |
| Linux, Haswell, corrected trainer | 131 | 82.4% | 30 | 30,000 | 11 |
| Linux, Sandybridge, original trainer | 107 | 67.3% | 6 | 30,376 | 10 |
| Linux, Sandybridge, corrected trainer | 107 | 67.3% | 6 | 30,000 | 9 |
| Mac, native OpenBLAS, original trainer | 120 | 75.5% | 19 | 31,617 | 11 |
| Mac, native OpenBLAS, corrected trainer | 120 | 75.5% | 19 | 30,000 | 11 |

On one AMD EPYC 7763 runner we changed the OpenBLAS kernel used for matrix arithmetic. With the corrected trainer, γ = 4 scored **131/159 (82.4%) on Haswell** and **107/159 (67.3%) on Sandybridge**, a 15.09-point difference. Both fits started from identical input and weight hashes and retained exactly 30,000 updates. At comparable function time near 500, the two accuracies were already 83.0% and 69.2%. The full-budget seed-0 γ = 2 fit using Haswell scored 109/159 (68.6%).

The weight arrays first differed after update **one** when the kernel changed. The adaptive optimizer then followed different step-size schedules. Its first checkpoint restore occurred on update attempt 257 with Haswell and 2,006 with Sandybridge. By attempt 500 the step sizes were 0.05 and 0.10. After 30,000 retained updates, the two corrected fits had reached function times 734 and 2,925. Within either kernel the two trainer revisions had identical sampled weights and step sizes through attempt 2,000. Switching trainer version at a fixed kernel changed final accuracy by two test answers on Haswell and zero on Sandybridge. [Controlled contrasts](seed0-contrasts.csv) · [Per-run update traces](raw/seed-00)

We also extended the earlier Mac controls to the full budget. Both trainer versions scored 120/159 (75.5%). The original retained 31,617 updates and the corrected version retained 30,000. On the Linux runner, short controls using its native Zen dispatch gave both revisions 133/159 near the time-100 budget.

The experiments establish that numerical sensitivity during training is large enough to explain the historical nine-point drop. The trainer change had a much smaller effect in these paired controls. The historical records omit the active OpenBLAS kernel, so the exact dispatch behind either historical score remains unknown. The Sandybridge rerun finished one correct answer above the previous Linux rerun, yet the two assigned different predicted classes to 37 of the 159 pairs. Similar endpoint accuracy alone cannot identify the original numerical environment.

## What the comparison measures

Within each pair the two models have the same 370 training examples, 159 test examples, and initial head weights. The seed changes both the split and the initialization across pairs. Both models use 256 heads, quadratic activation, and the archived learning-rate rule. Training stops at the first applicable criterion, including 30,000 retained updates or function time 3,000. Endpoint accuracy comes from the saved weights. [Protocol recorded before training](PROTOCOL.md) · [All fit measurements](per-fit.csv)

The primary Linux fits used NumPy 1.26.4, Python 3.11.18, and single-threaded OpenBLAS 0.3.23.dev with Haswell dispatch. The physical CPU varied across hosted runners. Each γ comparison ran on the same CPU as its partner.

The 16 new seeds are the units of comparison. Positive paired differences favor γ = 4. The 95% percentile bootstrap interval resamples these 16 whole pairs 50,000 times. The exact two-sided sign test counts which model wins and excludes ties. The secondary comparison uses each run’s logged evaluation nearest function time 500 within its observed range. These estimates describe this modular-addition setup and training budget. [Paired measurements](paired-seeds.csv)

## Reproduce the measurements

The Linux training workflow specifies the trainer commits, exact NumPy version, single-thread setting, and OpenBLAS kernels. Each run records the train/test split and initial-weight digests, actual kernel and CPU, checkpoint restores, package versions, and output checksums. The archive did not record its original BLAS dispatch. [Completed training run](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/actions/runs/46197642030) · [Workflow definition](../../.github/workflows/paired-attention-seeds.yml) · [Linux logs, weights, and receipts](raw) · [Supplementary full Mac controls](mac-controls)

From the repository root, regenerate the tables and figure from the saved weights with `python reproductions/attention-seeds/analyze.py` after installing the repository requirements. To train one fresh pair, use an independent checkout at the pinned commit and a new output path on a Linux x86-64 host that supports the specified OpenBLAS kernel.

```bash
git worktree add --detach ../paired-trainer 4b05548530c5a43c45ca0bd719b5ee515a94b0e7
python -m pip install numpy==1.26.4 threadpoolctl==3.5.0
python reproductions/attention-seeds/run.py --source ../paired-trainer --seed 1 --gamma 2 --out ../paired-run
python reproductions/attention-seeds/run.py --source ../paired-trainer --seed 1 --gamma 4 --out ../paired-run
```
