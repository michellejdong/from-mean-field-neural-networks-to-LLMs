# Which clocks generalize at 40% training?

The diagram has **60/60 priority cells, 100/100 cells across all ten richness levels at p = 53–62, and 316/410 cells across the 41-clock diagram** at seed 0. We added or reconciled 132 previously empty cells. This release pairs 126 freshly trained settings and 8 archived settings with their saved weights. The earlier diagram already displayed p = 73 at γ = 4, p = 75 at γ = 4. Rechecking those files contributes to the archive count and preserves the original number of measured cells for those settings. Each setting is one choice of clock size and richness on one fixed split.

![Seed-zero grid of maximum observed held-out accuracy at each clock size and richness](clock-phase.png)

Each color shows the highest saved held-out accuracy after an update through τ = 10,000. A plain gray cell is missing. Gray with hatching means only initialization was recorded. Hatching over a color marks a run that ended before the cutoff with every saved post-update accuracy below 90%.

## What the ten neighboring clocks show

| γ | Saved / 10 | Reached 90% | Below through τ = 10,000 | Short, no crossing | Initialization only |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4 | 10/10 | 0 | 10 | 0 | 0 |
| 1.25 | 10/10 | 0 | 10 | 0 | 0 |
| 2 | 10/10 | 0 | 10 | 0 | 0 |
| 4 | 10/10 | 4 | 6 | 0 | 0 |
| 5 | 10/10 | 7 | 3 | 0 | 0 |
| 10 | 10/10 | 9 | 1 | 0 | 0 |
| 20 | 10/10 | 10 | 0 | 0 | 0 |
| 50 | 10/10 | 10 | 0 | 0 | 0 |
| 100 | 10/10 | 10 | 0 | 0 | 0 |
| 1000 | 10/10 | 10 | 0 | 0 | 0 |

At γ = 4, clocks 59–62 reached 90% held-out accuracy. At γ = 5, seven clocks did, including 55, 57, and 58. Nine reached at γ = 10 and all ten reached at γ = 20, 50, 100, and 1,000. No central clock crossed at γ = 0.4, 1.25, or 2.

![First 90% held-out crossings on the function-time and accepted-update scales](crossing-budgets.png)

At γ = 50 the first 90% observation took 508–605 accepted updates, at τ = 4.064–4.840. At γ = 1,000 it took 479–539 accepted updates, at τ = 0.0958–0.1078. Function time is much shorter in the second group, while the update counts overlap. The figure uses only recorded post-update crossings from these ten clocks and this one seed.

For γ = 1.25, clocks 55, 56, 57, and 58 fit every training sum. At τ = 10,000 they solved 33/1,815, 56/1,882, 33/1,949, and 36/2,018 held-out additions, respectively. Modulo 53 at γ = 20 solved all 1,685 held-out sums by its native endpoint τ ≈ 97.28.

![Held-out accuracy through time on clocks 55 through 58, by richness](clock-curves.png)

The left panel magnifies the first 5.5 percentage points. The other two show the full accuracy scale. Each dot marks a run’s native endpoint. The dotted line marks 90% where it falls inside the plotted range.

A crossing means the first saved post-update observation with at least 90% correct on sums excluded from training. A model can cross early and stop well before the common comparison time. A short window without a crossing leaves later behavior open. Training fit and held-out accuracy are measured separately.

## From one run to the diagram

1. Draw the ordered pairs `(a, b)` from the seed-0 permutation of the integers from 0 through p² − 1. Use the first round(0.4 p²) pairs for training and the remainder for testing. The label is (a + b) mod p. Different clocks have different numbers of pairs.
2. Train a width-512 model with a square activation, symmetric paired initialization, and zero weight decay. The hidden weights and readout both learn. Richness γ scales their movement. The initial nominal step is min(0.4, 0.4/γ). An unstable attempt can reduce the first accepted step.
3. Function time τ adds the step sizes of accepted updates. The comparison deadline is τ = 10,000. A run can also stop after three times the first scheduled 90% crossing or at the trainer's numerical stability limit. Raw records retain the actual ending time and number of accepted updates. A periodic save can observe a crossing earlier than the scheduled stopping check.
4. Replay initialization, the first accepted update when present, and the final checkpoint. Recompute integer counts, held-out and training score losses, and Fourier concentration on the ordered split. The manifest fingerprints the split, full history, and weights.

For a candidate answer c, the model adds the weights for the two operands at each hidden unit, squares the sum, and combines the 512 activations with the readout weights for c. Dividing this score by γN gives the prediction score. The output class is the residue with the largest score.

The paired initialization cancels exactly in real arithmetic. Ties and rounding can yield correct guesses at update zero. The peak and crossing columns use strictly positive function times. Fourier IPR measures concentration of the learned input weights over clock frequencies. A rising IPR alone does not establish that the network solves unseen additions. Conclusions here describe one seed.

## New and reconciled measurements at p = 53–62

| p | γ | Initial correct | Best after an update | First τ at best | First 90% τ | Final correct | End τ | Accepted updates |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 53 | 0.4 | 29/1685 | 21/1685 | 817.2 | — | 15/1685 | 1e+04 | 25,001 |
| 53 | 2 | 29/1685 | 58/1685 | 4,106 | — | 57/1685 | 1e+04 | 27,282 |
| 53 | 20 | 29/1685 | 1685/1685 | 97.13 | 32.42 | 1685/1685 | 97.28 | 4,233 |
| 53 | 50 | 29/1685 | 1685/1685 | 6.856 | 4.568 | 1685/1685 | 13.71 | 1,714 |
| 53 | 100 | 29/1685 | 1685/1685 | 2.42 | 1.704 | 1685/1685 | 5.116 | 1,279 |
| 53 | 1000 | 29/1685 | 1685/1685 | 0.1282 | 0.1078 | 1685/1685 | 0.3236 | 1,618 |
| 54 | 0.4 | 35/1750 | 24/1750 | 1,542 | — | 21/1750 | 1e+04 | 25,001 |
| 54 | 2 | 35/1750 | 89/1750 | 6,510 | — | 83/1750 | 1e+04 | 27,282 |
| 55 | 0.4 | 36/1815 | 20/1815 | 2,592 | — | 14/1815 | 1e+04 | 25,001 |
| 55 | 1.25 | 36/1815 | 33/1815 | 1,100 | — | 33/1815 | 1e+04 | 25,401 |
| 55 | 2 | 36/1815 | 91/1815 | 4,881 | — | 88/1815 | 1e+04 | 27,235 |
| 55 | 4 | 36/1815 | 615/1815 | 1,539 | — | 540/1815 | 1e+04 | 76,781 |
| 55 | 20 | 36/1815 | 1815/1815 | 48.58 | 20.4 | 1815/1815 | 61.2 | 2,848 |
| 55 | 50 | 36/1815 | 1815/1815 | 6.104 | 4.064 | 1815/1815 | 12.2 | 1,525 |
| 55 | 100 | 36/1815 | 1815/1815 | 2.284 | 2.032 | 1815/1815 | 6.1 | 1,525 |
| 55 | 1000 | 36/1815 | 1815/1815 | 0.1142 | 0.1078 | 1815/1815 | 0.3236 | 1,618 |
| 56 | 0.4 | 32/1882 | 29/1882 | 9,750 | — | 29/1882 | 1e+04 | 25,001 |
| 56 | 1.25 | 32/1882 | 57/1882 | 5,214 | — | 56/1882 | 1e+04 | 25,401 |
| 56 | 2 | 32/1882 | 163/1882 | 2,906 | — | 156/1882 | 1e+04 | 27,235 |
| 56 | 4 | 32/1882 | 747/1882 | 1,539 | — | 667/1882 | 1e+04 | 76,781 |
| 56 | 20 | 32/1882 | 1880/1882 | 51.48 | 22.92 | 1880/1882 | 68.78 | 3,151 |
| 56 | 50 | 32/1882 | 1882/1882 | 6.472 | 4.312 | 1882/1882 | 12.94 | 1,618 |
| 56 | 100 | 32/1882 | 1882/1882 | 2.032 | 1.808 | 1882/1882 | 5.428 | 1,357 |
| 56 | 1000 | 32/1882 | 1882/1882 | 0.1142 | 0.1016 | 1882/1882 | 0.305 | 1,525 |
| 57 | 0.4 | 29/1949 | 26/1949 | 6,150 | — | 24/1949 | 1e+04 | 25,001 |
| 57 | 1.25 | 29/1949 | 37/1949 | 1,165 | — | 33/1949 | 1e+04 | 25,401 |
| 57 | 2 | 29/1949 | 139/1949 | 8,683 | — | 136/1949 | 1e+04 | 27,282 |
| 57 | 4 | 29/1949 | 819/1949 | 1,539 | — | 662/1949 | 1e+04 | 78,909 |
| 57 | 20 | 29/1949 | 1948/1949 | 57.8 | 24.28 | 1948/1949 | 72.85 | 3,314 |
| 57 | 50 | 29/1949 | 1949/1949 | 7.264 | 4.84 | 1949/1949 | 14.53 | 1,816 |
| 57 | 100 | 29/1949 | 1949/1949 | 2.42 | 2.032 | 1949/1949 | 6.1 | 1,525 |
| 57 | 1000 | 29/1949 | 1949/1949 | 0.121 | 0.1078 | 1949/1949 | 0.3236 | 1,618 |
| 58 | 0.4 | 40/2018 | 23/2018 | 3,457 | — | 14/2018 | 1e+04 | 25,001 |
| 58 | 1.25 | 40/2018 | 42/2018 | 1,744 | — | 36/2018 | 1e+04 | 25,401 |
| 58 | 2 | 40/2018 | 213/2018 | 5,802 | — | 204/2018 | 1e+04 | 27,282 |
| 58 | 4 | 40/2018 | 1184/2018 | 1,539 | — | 968/2018 | 1e+04 | 82,286 |
| 58 | 20 | 40/2018 | 2018/2018 | 36.4 | 20.4 | 2018/2018 | 61.2 | 2,848 |
| 58 | 50 | 40/2018 | 2018/2018 | 5.76 | 4.312 | 2018/2018 | 12.94 | 1,618 |
| 58 | 100 | 40/2018 | 2018/2018 | 2.284 | 1.808 | 2018/2018 | 5.428 | 1,357 |
| 58 | 1000 | 40/2018 | 2018/2018 | 0.1282 | 0.1078 | 2018/2018 | 0.3236 | 1,618 |
| 59 | 0.4 | 36/2089 | 25/2089 | 3,662 | — | 19/2089 | 1e+04 | 25,001 |
| 59 | 2 | 36/2089 | 240/2089 | 9,198 | — | 233/2089 | 1e+04 | 27,235 |
| 59 | 20 | 36/2089 | 2089/2089 | 40.85 | 20.4 | 2089/2089 | 61.2 | 2,848 |
| 59 | 50 | 36/2089 | 2089/2089 | 6.104 | 4.568 | 2089/2089 | 13.71 | 1,714 |
| 59 | 100 | 36/2089 | 2089/2089 | 2.284 | 1.916 | 2089/2089 | 5.752 | 1,438 |
| 59 | 1000 | 36/2089 | 2089/2089 | 0.121 | 0.1016 | 2089/2089 | 0.305 | 1,525 |
| 60 | 0.4 | 38/2160 | 24/2160 | 2,908 | — | 17/2160 | 1e+04 | 25,001 |
| 60 | 2 | 38/2160 | 418/2160 | 9,743 | — | 413/2160 | 1e+04 | 27,282 |
| 60 | 20 | 38/2160 | 2160/2160 | 32.42 | 18.16 | 2160/2160 | 54.5 | 2,580 |
| 60 | 50 | 38/2160 | 2160/2160 | 5.432 | 4.064 | 2160/2160 | 12.2 | 1,525 |
| 60 | 100 | 38/2160 | 2160/2160 | 2.156 | 1.916 | 2160/2160 | 5.752 | 1,438 |
| 60 | 1000 | 38/2160 | 2160/2160 | 0.1142 | 0.1016 | 2160/2160 | 0.305 | 1,525 |
| 61 | 0.4 | 40/2233 | 21/2233 | 2,058 | — | 19/2233 | 1e+04 | 25,001 |
| 61 | 2 | 40/2233 | 918/2233 | 9,743 | — | 909/2233 | 1e+04 | 27,235 |
| 61 | 20 | 40/2233 | 2233/2233 | 34.36 | 17.14 | 2233/2233 | 51.43 | 2,457 |
| 61 | 50 | 40/2233 | 2233/2233 | 5.76 | 4.312 | 2233/2233 | 12.94 | 1,618 |
| 61 | 100 | 40/2233 | 2233/2233 | 2.42 | 1.916 | 2233/2233 | 5.752 | 1,438 |
| 61 | 1000 | 40/2233 | 2233/2233 | 0.121 | 0.1016 | 2233/2233 | 0.305 | 1,525 |
| 62 | 0.4 | 39/2306 | 28/2306 | 2,446 | — | 20/2306 | 1e+04 | 25,001 |
| 62 | 2 | 39/2306 | 596/2306 | 1e+04 | — | 596/2306 | 1e+04 | 27,282 |
| 62 | 20 | 39/2306 | 2306/2306 | 27.26 | 17.14 | 2306/2306 | 51.43 | 2,457 |
| 62 | 50 | 39/2306 | 2306/2306 | 5.76 | 4.312 | 2306/2306 | 12.94 | 1,618 |
| 62 | 100 | 39/2306 | 2306/2306 | 2.156 | 1.916 | 2306/2306 | 5.752 | 1,438 |
| 62 | 1000 | 39/2306 | 2306/2306 | 0.1282 | 0.1078 | 2306/2306 | 0.3236 | 1,618 |

## What happens at γ = 20 and 50 on the other clocks?

These two richness levels crossed 90% on all ten clocks from 53 to 62. Each row below compares them on the same seed-0 split of another clock. A reported crossing is its first saved post-update observation at or above 90%. A peak covers the stated observation window.

![Held-out crossings and observation windows for richness 20 and 50 on all 41 clocks](clock-crossings.png)

| Clock | γ = 20 | γ = 50 | Compare curves |
| ---: | --- | --- | --- |
| 48 | First reached 90% at τ = 97.13 after 4,228 updates | First reached 90% at τ = 4.84 after 605 updates | [Clocks 48 and 47](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=48&richness-right=47#clock-richness-comparison) |
| 47 | Peaked at 1,065/1,325 (80.4%) through τ = 10,000 | First reached 90% at τ = 5.432 after 679 updates | [Clocks 47 and 48](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=47&richness-right=48#clock-richness-comparison) |
| 71 | First reached 90% at τ = 19.24 after 962 updates | First reached 90% at τ = 4.84 after 605 updates | [Clocks 71 and 72](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=71&richness-right=72#clock-richness-comparison) |
| 43 | Peaked at 569/1,109 (51.3%) through τ = 10,000 | First reached 90% at τ = 18.34 after 2,234 updates | [Clocks 43 and 42](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=43&richness-right=42#clock-richness-comparison) |
| 72 | First reached 90% at τ = 16.18 after 809 updates | First reached 90% at τ = 4.84 after 605 updates | [Clocks 72 and 71](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=72&richness-right=71#clock-richness-comparison) |
| 42 | Peaked at 540/1,058 (51.0%) through τ = 10,000 | First reached 90% at τ = 18.34 after 2,234 updates | [Clocks 42 and 41](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=42&richness-right=41#clock-richness-comparison) |
| 73 | First reached 90% at τ = 18.16 after 908 updates | First reached 90% at τ = 5.128 after 641 updates | [Clocks 73 and 72](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=73&richness-right=72#clock-richness-comparison) |
| 41 | Peaked at 487/1,009 (48.3%) through τ = 10,000 | Peaked at 501/1,009 (49.7%) through τ = 10,000 | [Clocks 41 and 42](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=41&richness-right=42#clock-richness-comparison) |
| 75 | First reached 90% at τ = 18.16 after 908 updates | First reached 90% at τ = 5.128 after 641 updates | [Clocks 75 and 73](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=75&richness-right=73#clock-richness-comparison) |
| 38 | Peaked at 173/866 (20.0%) through τ = 10,000 | Peaked at 135/866 (15.6%) through τ = 10,000 | [Clocks 38 and 37](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=38&richness-right=37#clock-richness-comparison) |
| 37 | Peaked at 89/821 (10.8%) through τ = 10,000 | Peaked at 104/821 (12.7%) through τ = 10,000 | [Clocks 37 and 38](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=37&richness-right=38#clock-richness-comparison) |

### Crossings at γ ≤ 2

None of the 30 settings at γ = 0.4, 1.25, or 2 reached 90% for clocks 53–62. These other clocks reached the same target at one or more of those levels on their own seed-0 split.

| Clock | γ | First 90% τ | Accepted updates at first 90% | Saved trajectory |
| ---: | ---: | ---: | ---: | --- |
| 71 | 2 | 1,296.6 | 5,269 | [Inspect checkpoints](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=71&clock-gamma=2#modulus-run-panel) |
| 72 | 1.25 | 5,523.6 | 14,209 | [Inspect checkpoints](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=72&clock-gamma=1.25#modulus-run-panel) |
| 72 | 2 | 1,029.1 | 4,413 | [Inspect checkpoints](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=72&clock-gamma=2#modulus-run-panel) |
| 73 | 1.25 | 5,440 | 14,000 | [Inspect checkpoints](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=73&clock-gamma=1.25#modulus-run-panel) |
| 73 | 2 | 1,029.1 | 4,413 | [Inspect checkpoints](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=73&clock-gamma=2#modulus-run-panel) |
| 75 | 1.25 | 3,288.4 | 8,621 | [Inspect checkpoints](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=75&clock-gamma=1.25#modulus-run-panel) |
| 75 | 2 | 971.25 | 4,228 | [Inspect checkpoints](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=75&clock-gamma=2#modulus-run-panel) |

### How long after fitting the training sums did the model generalize?

At γ = 2, clocks 58, 71, and 72 first reached 90% training accuracy at τ = 2.6, 4.6, and 5, respectively. Clock 58 peaked at 213 of 2,018 held-out sums through τ = 10,000. Clocks 71 and 72 first reached 90% on held-out sums after 5,269 and 4,413 accepted updates. Both eventually solved every held-out sum.

![Training and held-out accuracy at richness 2 for clocks 58, 71, and 72](clock-size-delayed-generalization.png)

Read each panel from left to right. The dashed curve tracks training sums and the solid curve tracks held-out sums. The first saved held-out crossing came at τ = 1,296.56 on clock 71 and τ = 1,029.06 on clock 72. A dot marks the last recorded measurement. The split is 40% on each clock, giving 1,346, 2,016, and 2,074 training pairs.

[Compare clocks 58 and 72 at γ = 2](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=58&richness-right=72&richness-gamma=2#clock-richness-comparison) · [Compare clocks 71 and 72 at γ = 2](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=71&richness-right=72&richness-gamma=2#clock-richness-comparison)

On clock 72 the model solved all 2,074 training sums at update 452, then 1,591 at update 479, and all 2,074 again at update 508. [Open this checkpoint](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=72&clock-gamma=2&clock-update=479#modulus-run-panel) and move the slider one saved observation in either direction. [Replay the first 508 updates](replay_clock72.py) from the original seed with `python replay_clock72.py --trainer-root /path/to/trainer`. The replay checks the training and held-out counts and score losses at all three checkpoints.

### How does the ranking change at the same update count?

At γ = 1,000, clock 42 went from 86/1,058 correct held-out sums at update 479 to 1,054/1,058 at update 962. Clock 43 went from 64/1,109 to 1,103/1,109 over those same updates.

![Held-out accuracy on clocks 42 and 43 through their shared first 1,928 accepted updates](clock-42-43-update-counts.png)

Each column counts correct predictions on the same ordered held-out pairs for that clock. Clock 42 has 1,058 such pairs and clock 43 has 1,109. Every model saved a measurement at both highlighted updates. The last two columns use each model’s own stopping point.

| γ | Clock 42 at 479 | Clock 43 at 479 | Clock 42 at 962 | Clock 43 at 962 | Clock 42 at end | Clock 43 at end |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 131 | 118 | 288 | 266 | 530 | 565 |
| 50 | 242 | 506 | 893 | 892 | 1,022 | 1,082 |
| 100 | 214 | 188 | 522 | 564 | 799 | 894 |
| 1,000 | 86 | 64 | 1,054 | 1,103 | 1,055 | 1,109 |

Of these four settings, γ = 1,000 ranked last on both clocks at update 479 and first at update 962. At their own endpoints γ = 50 exceeded γ = 100 on both clocks. These rankings describe the saved trajectories at seed 0.

[Inspect all eight curves through update 479](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=42&richness-right=43&richness-gamma=20,50,100,1000&richness-updates=479#clock-richness-comparison) · [Advance to update 962](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?richness-left=42&richness-right=43&richness-gamma=20,50,100,1000&richness-updates=962#clock-richness-comparison) · [Replay these eight runs from their original initializations](replay_update_comparison.py) with `python replay_update_comparison.py --trainer-root /path/to/trainer`.

### How many updates are in each high-richness observation window?

On clock 10 at γ = 1,000, the last observation through τ = 10,000 came after 213,898,640 accepted updates. At that observation the model solved 0/60 held-out sums.

Each point below uses the last saved observation at or before the common deadline. A run can reach the target and stop early. Other runs reach the deadline in many small steps. The vertical axis counts accepted parameter updates. The marker shape records whether the run reached 90% during that window.

![Accepted updates and crossing status for each measured clock at richness 100 and 1,000](clock-high-richness-updates.png)

<details><summary>Held-out counts and accepted updates for every measured clock at these two richness levels</summary>

| Clock | γ = 100 | γ = 1,000 |
| ---: | --- | --- |
| 10 | [0/60 correct after 5,959,015 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=10&clock-gamma=100&clock-update=5959015#modulus-run-panel) · below through cutoff | [0/60 correct after 213,898,640 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=10&clock-gamma=1000&clock-update=213898640#modulus-run-panel) · below through cutoff |
| 37 | [214/821 correct after 1,921,040 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=37&clock-gamma=100&clock-update=1921040#modulus-run-panel) · below through cutoff | [803/821 correct after 4,233 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=37&clock-gamma=1000&clock-update=4233#modulus-run-panel) · reached 90% |
| 38 | [600/866 correct after 2,429,801 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=38&clock-gamma=100&clock-update=2429801#modulus-run-panel) · below through cutoff | [861/866 correct after 2,232 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=38&clock-gamma=1000&clock-update=2232#modulus-run-panel) · reached 90% |
| 41 | [791/1,009 correct after 2,096,179 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=41&clock-gamma=100&clock-update=2096179#modulus-run-panel) · below through cutoff | [1,006/1,009 correct after 2,030 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=41&clock-gamma=1000&clock-update=2030#modulus-run-panel) · reached 90% |
| 42 | [799/1,058 correct after 2,779,060 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=42&clock-gamma=100&clock-update=2779060#modulus-run-panel) · below through cutoff | [1,055/1,058 correct after 2,030 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=42&clock-gamma=1000&clock-update=2030#modulus-run-panel) · reached 90% |
| 43 | [894/1,109 correct after 2,492,312 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=43&clock-gamma=100&clock-update=2492312#modulus-run-panel) · below through cutoff | [1,109/1,109 correct after 2,129 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=43&clock-gamma=1000&clock-update=2129#modulus-run-panel) · reached 90% |
| 47 | [1,316/1,325 correct after 5,522 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=47&clock-gamma=100&clock-update=5522#modulus-run-panel) · reached 90% | [1,325/1,325 correct after 2,232 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=47&clock-gamma=1000&clock-update=2232#modulus-run-panel) · reached 90% |
| 48 | [1,382/1,382 correct after 1,279 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=48&clock-gamma=100&clock-update=1279#modulus-run-panel) · reached 90% | [1,382/1,382 correct after 1,278 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=48&clock-gamma=1000&clock-update=1278#modulus-run-panel) · reached 90% |
| 53 | [1,685/1,685 correct after 1,279 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=53&clock-gamma=100&clock-update=1279#modulus-run-panel) · reached 90% | [1,685/1,685 correct after 1,618 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=53&clock-gamma=1000&clock-update=1618#modulus-run-panel) · reached 90% |
| 54 | [1,750/1,750 correct after 2,709 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=54&clock-gamma=100&clock-update=2709#modulus-run-panel) · reached 90% | [1,750/1,750 correct after 1,438 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=54&clock-gamma=1000&clock-update=1438#modulus-run-panel) · reached 90% |
| 55 | [1,815/1,815 correct after 1,525 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=55&clock-gamma=100&clock-update=1525#modulus-run-panel) · reached 90% | [1,815/1,815 correct after 1,618 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=55&clock-gamma=1000&clock-update=1618#modulus-run-panel) · reached 90% |
| 56 | [1,882/1,882 correct after 1,357 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=56&clock-gamma=100&clock-update=1357#modulus-run-panel) · reached 90% | [1,882/1,882 correct after 1,525 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=56&clock-gamma=1000&clock-update=1525#modulus-run-panel) · reached 90% |
| 57 | [1,949/1,949 correct after 1,525 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=57&clock-gamma=100&clock-update=1525#modulus-run-panel) · reached 90% | [1,949/1,949 correct after 1,618 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=57&clock-gamma=1000&clock-update=1618#modulus-run-panel) · reached 90% |
| 58 | [2,018/2,018 correct after 1,357 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=58&clock-gamma=100&clock-update=1357#modulus-run-panel) · reached 90% | [2,018/2,018 correct after 1,618 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=58&clock-gamma=1000&clock-update=1618#modulus-run-panel) · reached 90% |
| 59 | [2,089/2,089 correct after 1,438 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=59&clock-gamma=100&clock-update=1438#modulus-run-panel) · reached 90% | [2,089/2,089 correct after 1,525 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=59&clock-gamma=1000&clock-update=1525#modulus-run-panel) · reached 90% |
| 60 | [2,160/2,160 correct after 1,438 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=60&clock-gamma=100&clock-update=1438#modulus-run-panel) · reached 90% | [2,160/2,160 correct after 1,525 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=60&clock-gamma=1000&clock-update=1525#modulus-run-panel) · reached 90% |
| 61 | [2,233/2,233 correct after 1,438 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=61&clock-gamma=100&clock-update=1438#modulus-run-panel) · reached 90% | [2,233/2,233 correct after 1,525 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=61&clock-gamma=1000&clock-update=1525#modulus-run-panel) · reached 90% |
| 62 | [2,306/2,306 correct after 1,438 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=62&clock-gamma=100&clock-update=1438#modulus-run-panel) · reached 90% | [2,306/2,306 correct after 1,618 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=62&clock-gamma=1000&clock-update=1618#modulus-run-panel) · reached 90% |
| 71 | [3,025/3,025 correct after 1,525 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=71&clock-gamma=100&clock-update=1525#modulus-run-panel) · reached 90% | [3,025/3,025 correct after 1,924 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=71&clock-gamma=1000&clock-update=1924#modulus-run-panel) · reached 90% |
| 72 | [3,110/3,110 correct after 1,525 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=72&clock-gamma=100&clock-update=1525#modulus-run-panel) · reached 90% | [3,110/3,110 correct after 1,924 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=72&clock-gamma=1000&clock-update=1924#modulus-run-panel) · reached 90% |
| 73 | [3,197/3,197 correct after 1,714 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=73&clock-gamma=100&clock-update=1714#modulus-run-panel) · reached 90% | [3,197/3,197 correct after 2,129 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=73&clock-gamma=1000&clock-update=2129#modulus-run-panel) · reached 90% |
| 75 | [3,375/3,375 correct after 1,618 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=75&clock-gamma=100&clock-update=1618#modulus-run-panel) · reached 90% | [3,375/3,375 correct after 2,030 updates](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=75&clock-gamma=1000&clock-update=2030#modulus-run-panel) · reached 90% |

Rows with only an initial observation have zero accepted updates. Follow a count to inspect that exact saved checkpoint.

</details>

#### Where did the discarded updates go on clock 38?

On clock 38 at γ = 1,000 the trainer made 2,546 update calls. It restored the starting weights after the first 85 calls, tried a smaller step for another 229 calls, and restored them again. The final trajectory retained 2,232 updates and solved 861/866 held-out sums.

| Training stage | Calls in this stage | Total calls | Retained updates after the stage | Held-out correct |
| --- | ---: | ---: | ---: | ---: |
| First restoration | 85 | 85 | 0 | 20/866 |
| Second restoration | 229 | 314 | 0 | 20/866 |
| Terminal save | 2,232 | 2,546 | 2,232 | 861/866 |

At each restoration the model again had its initial weights. Its score in those rows is the accuracy immediately after the restoration. The update label in the learning curve counts the steps that survived. I replayed the original trainer, counted every call to its update function, and compared the restored and final weights byte for byte.

![Two returns to the starting weights and the subsequent 2,232 retained updates](clock38-update-attempts.png)

[Step through all three stages](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?clock38-stage=1#clock38-update-attempts) · [Exact call counts](clock38-update-attempts.csv) · [Replay the case](replay_clock38.py).

### When did each model first reach 90% between saved checkpoints?

The original clock-72 and clock-73 runs at γ = 2 both first recorded 90% held-out accuracy at update 4,413. Scoring every update from initialization puts the first crossing at 4,376 on clock 72 and 4,409 on clock 73.

The ordinary schedules last recorded both models below the target at update 4,228. The next saved observation was 185 updates later. The two first crossings occurred 33 updates apart. The replay scores all 4,413 accepted updates and the initial state of each seeded model. The original runs and their stopping rules are still the basis of the 410-cell grid.

![Every-update held-out accuracy and the first 90% crossings on clocks 72 and 73](clock-72-73-resolution.png)

| Clock | Held-out sums | Last saved count before crossing | First crossing when scoring every update | Correct at that update | Originally recorded first crossing |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 72 | 3,110 | 2,692 at 4,228 | 4,376 | 2,801 | 2,816 at 4,413 |
| 73 | 3,197 | 2,718 at 4,228 | 4,409 | 2,879 | 2,885 at 4,413 |

Both models dipped below 90% one update after their first crossing. Clock 72 went from 2,801 correct to 2,795, and clock 73 went from 2,879 to 2,868.

Use the slider to move one update at a time. At each model’s first crossing, the replay also checked every predicted label using the original dense model. [Inspect clock 72’s crossing](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?crossing-update=4376#clock-crossing-resolution) · [Inspect clock 73’s crossing](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?crossing-update=4409#clock-crossing-resolution) · [All 8,828 update readings](clock-72-73-updates.csv) · [Replay from the original seeds](replay_crossing_resolution.py) with `python replay_crossing_resolution.py --trainer-root /path/to/trainer`.

### What changes when the operands switch places?

At γ = 50, clock 41 predicted 3 for 0 + 3 and 27 for 3 + 0. Both additions were held out, and both have target 3. It got exactly one direction right on 138 of 293 distinct operand pairs with both orders held out.

The task assigns the same target to both orders. Each model has separate input weights for the first and second operand, so swapping them changes which weights produce the prediction. I split the held-out sums into three disjoint groups, then checked both predictions for every pair of unequal operands that was unseen in both orders.

| Clock | Reversed order in training | Both orders held out | Equal operands held out | Endpoint τ | Accepted updates |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | 194/399 (48.6%) | 296/586 (50.5%) | 9/24 (37.5%) | 10,000 | 886,743 |
| 42 | 405/414 (97.8%) | 587/612 (95.9%) | 30/32 (93.8%) | 55.03 | 5,903 |
| 43 | 429/436 (98.4%) | 627/646 (97.1%) | 26/27 (96.3%) | 55.03 | 5,903 |

Each denominator above counts ordered test examples. The next table counts each unordered pair of unequal operands once, provided both directions were held out. The equal-operand examples appear only in the first table.

| Clock | Pairs with both orders held out | Both correct | Exactly one correct | Neither correct |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 293 | 79 | 138 | 76 |
| 42 | 306 | 281 | 25 | 0 |
| 43 | 323 | 304 | 19 | 0 |

![Ordered accuracy by reversed-pair exposure and number of correct directions per pair](clock-reversed-additions.png)

At clock 41, 79 pairs had two correct orders, 138 had one, and 76 had neither. At clocks 42 and 43 every pair in this comparison had at least one correct order. The clocks have different training sets and their native stopping times differ. These counts describe the three saved models on their seed-0 splits.

[Try 0 + 3 and 3 + 0 on clock 41](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?reverse-clock=41&reverse-pair=0-3#clock-reversed-additions) · [All 3,176 held-out rows](clock-reversed-additions.csv) · [Counts and weight-file hashes](clock-reversed-additions.json) · [Recompute from the checkpoints](reverse_additions.py).

### How do two clock-75 models compare at the same update?

At update 12,000 on clock 75, both models solved all 2,250 training sums. On the same 3,375 held-out sums, γ = 0.4 solved 56 and γ = 1.25 solved 3,358. After exactly 25,001 accepted updates, they solved 89 and 3,375 held-out sums, respectively. I reran both models from initialization and compared the final weight arrays with the original runs.

| Accepted updates | Richness γ | Function time τ | Correct training sums | Correct held-out sums | Original run |
| ---: | ---: | ---: | ---: | ---: | --- |
| 12,000 | 0.4 | 4,800 | 2,250/2,250 | 56/3,375 | [Saved checkpoint](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=75&clock-gamma=0.4&clock-update=12000#modulus-run-panel) |
| 12,000 | 1.25 | 4,640 | 2,250/2,250 | 3,358/3,375 | [Saved checkpoint](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=75&clock-gamma=1.25&clock-update=12000#modulus-run-panel) |
| 25,001 | 0.4 | 10,000 | 2,250/2,250 | 89/3,375 | [Saved checkpoint](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=75&clock-gamma=0.4&clock-update=25001#modulus-run-panel) |
| 25,001 | 1.25 | 9,840.4 | 2,250/2,250 | 3,375/3,375 | Measured in replay between [update 24,965](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=75&clock-gamma=1.25&clock-update=24965#modulus-run-panel) and [update 25,064](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?modulus-run=75&clock-gamma=1.25&clock-update=25064#modulus-run-panel) |

![Held-out accuracy at two matched budgets and a closer view of the lower-richness run](clock75-matched-updates.png)

The solid lines join the original saved observations. The circles mark the scores at the two exact update counts. At 12,000 updates the accepted step sizes had accumulated to τ = 4,800 at γ = 0.4 and τ = 4,640 at γ = 1.25. At 25,001 updates the lower-richness run reached its time cutoff. The higher-richness run continued to its scheduled stop at update 25,064.

[Inspect both matched budgets](https://michellejdong.github.io/grokking-mean-field-tutorial/results/#clock75-matched-updates) · [Exact counts, losses, and Fourier concentration](clock75-matched-updates.csv) · [Replay from the seeded initializations](replay_clock75.py).

## The same held-out sum on clock 43

We can see where an accuracy difference comes from by comparing the same ordered additions. All these models saw the same 740 training pairs and held out the same 1,109. Each comparison uses the saved final weights. Models that passed the target often stopped earlier, so the rows have different training budgets.

| γ | Correct at endpoint | Native end τ | Accepted updates |
| ---: | ---: | ---: | ---: |
| 20 | 565/1,109 | 10,000 | 310,210 |
| 50 | 1,082/1,109 | 55.03 | 5,903 |
| 100 | 894/1,109 | 10,000 | 2,492,312 |
| 1,000 | 1,109/1,109 | 0.21612 | 2,129 |

| Compared with γ = 20 | Both correct | Only higher γ correct | Only γ = 20 correct | Both incorrect |
| ---: | ---: | ---: | ---: | ---: |
| γ = 50 | 564 | 518 | 1 | 26 |
| γ = 100 | 541 | 353 | 24 | 191 |
| γ = 1,000 | 565 | 544 | 0 | 0 |

At γ = 50 the model got 518 pairs right that γ = 20 missed. It also missed one pair that γ = 20 got right. The net difference was 517 additional correct answers. That one reversal was 0 + 40. Its correct residue is 40.

For that pair the models predicted 40, 20, 40, 40, in order of richness γ = 20, 50, 100, 1,000. The slider starts on this example and can show every other held-out pair.

![Correctness on the same held-out pairs and accuracy within each target residue](clock43-examples.png)

Each upper bar partitions the same 1,109 ordered pairs. In the lower panel, each column contains the held-out pairs with one true sum. Its color is the fraction correctly classified within that column.

At γ = 100, the final model solved 894/1,109 pairs after 2,492,312 accepted updates (τ = 10,000). Comparing its predictions with γ = 50, both models solved 882 pairs. Only γ = 50 solved 200, only γ = 100 solved 12, and both missed 15.

[Interactive held-out examples](https://michellejdong.github.io/grokking-mean-field-tutorial/results/?clock43-pair=0-40#clock43-pair-example) · [All predictions](clock43-heldout.csv) · [Counts and checkpoint paths](clock43-summary.json) · [Rebuild from weights](clock43_examples.py). The CSV is sorted by the two operands. Its first column records the zero-based position in the original held-out permutation.

## Reading across the 41 clocks

| Clock p | Training / held-out pairs | Saved / 10 richness levels | Richness levels reaching 90% | Short or initialization-only without a crossing |
| ---: | ---: | ---: | --- | ---: |
| 5 | 10 / 15 | 6/10 | — | 1 |
| 6 | 14 / 22 | 6/10 | — | 0 |
| 7 | 20 / 29 | 6/10 | — | 0 |
| 8 | 26 / 38 | 6/10 | — | 0 |
| 9 | 32 / 49 | 6/10 | — | 0 |
| 10 | 40 / 60 | 10/10 | — | 0 |
| 11 | 48 / 73 | 6/10 | — | 0 |
| 12 | 58 / 86 | 6/10 | — | 0 |
| 13 | 68 / 101 | 6/10 | — | 0 |
| 14 | 78 / 118 | 6/10 | — | 0 |
| 15 | 90 / 135 | 6/10 | — | 0 |
| 17 | 116 / 173 | 4/10 | — | 0 |
| 19 | 144 / 217 | 4/10 | — | 0 |
| 23 | 212 / 317 | 4/10 | — | 0 |
| 24 | 230 / 346 | 4/10 | — | 0 |
| 29 | 336 / 505 | 4/10 | — | 0 |
| 31 | 384 / 577 | 4/10 | — | 0 |
| 32 | 410 / 614 | 4/10 | — | 0 |
| 37 | 548 / 821 | 10/10 | 1000 | 0 |
| 38 | 578 / 866 | 10/10 | 1000 | 0 |
| 41 | 672 / 1,009 | 10/10 | 1000 | 0 |
| 42 | 706 / 1,058 | 10/10 | 50, 1000 | 0 |
| 43 | 740 / 1,109 | 10/10 | 50, 1000 | 0 |
| 47 | 884 / 1,325 | 10/10 | 50, 100, 1000 | 0 |
| 48 | 922 / 1,382 | 10/10 | 20, 50, 100, 1000 | 0 |
| 53 | 1,124 / 1,685 | 10/10 | 20, 50, 100, 1000 | 0 |
| 54 | 1,166 / 1,750 | 10/10 | 10, 20, 50, 100, 1000 | 0 |
| 55 | 1,210 / 1,815 | 10/10 | 5, 10, 20, 50, 100, 1000 | 0 |
| 56 | 1,254 / 1,882 | 10/10 | 10, 20, 50, 100, 1000 | 0 |
| 57 | 1,300 / 1,949 | 10/10 | 5, 10, 20, 50, 100, 1000 | 0 |
| 58 | 1,346 / 2,018 | 10/10 | 5, 10, 20, 50, 100, 1000 | 0 |
| 59 | 1,392 / 2,089 | 10/10 | 4, 5, 10, 20, 50, 100, 1000 | 0 |
| 60 | 1,440 / 2,160 | 10/10 | 4, 5, 10, 20, 50, 100, 1000 | 0 |
| 61 | 1,488 / 2,233 | 10/10 | 4, 5, 10, 20, 50, 100, 1000 | 0 |
| 62 | 1,538 / 2,306 | 10/10 | 4, 5, 10, 20, 50, 100, 1000 | 0 |
| 71 | 2,016 / 3,025 | 10/10 | 2, 4, 5, 10, 20, 50, 100, 1000 | 0 |
| 72 | 2,074 / 3,110 | 10/10 | 1.25, 2, 4, 5, 10, 20, 50, 100, 1000 | 0 |
| 73 | 2,132 / 3,197 | 10/10 | 1.25, 2, 4, 5, 10, 20, 50, 100, 1000 | 0 |
| 75 | 2,250 / 3,375 | 10/10 | 1.25, 2, 4, 5, 10, 20, 50, 100, 1000 | 0 |
| 83 | 2,756 / 4,133 | 4/10 | 1.25, 4, 5, 10 | 0 |
| 84 | 2,822 / 4,234 | 4/10 | 1.25, 4, 5, 10 | 0 |

Each richness listed above reached the target after an update by the common deadline. Gaps between listed levels can be checked directly in the grid. A change from one clock to the next also changes the number of examples in the training and held-out sets.

## Data and reproduction

I trained the fresh clock-size models on arm64 macOS with Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, and OpenBLAS 0.3.21 using its armv8 kernel and one BLAS thread. To match the thread settings, set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `VECLIB_MAXIMUM_THREADS=1` before starting Python. The periodic save uses wall time, so its intermediate observations can land on different updates when a replay runs at a different speed. The manifest identifies the original source for each reused run.

- [All 410 settings](clock-grid.csv) lists measured and missing cells, comparable peaks and crossing times, accepted updates, and the native endpoint. Old follow-up curves extending beyond τ = 10,000 are clipped for this comparison only. A blank native stopping reason means the source supplied no verified label. The recorded final time and the measured crossing status are still available.
- [Verified pairs](manifest.csv) records per-file SHA-256 hashes and source paths. A blank source revision for a fresh run means the file lives in this results commit. Archived rows pin the exact source revision. [Fresh histories and final weights](runs/)
- [Recheck the grid](check_grid.py) with `python check_grid.py` in a full research clone containing the referenced study commits. It reconstructs all reported peaks, crossings, cutoffs, and native endpoints.
- [Rebuild the figures](plot.py) with `python plot.py` in this directory. [Check an individual pair](verify.py) with `python verify.py HISTORY.json WEIGHTS.npz --trainer-root /path/to/trainer`.
- [Trainer revision](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/tree/fa72967c8fbbb7a82ee14c274be80b7ffd994e99) and [observation patch](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/c3de24c5a85acba42cf1f5054c47afc25c13a17a/results/high-richness-wide-sweep/rollback-observations.patch). Apply the patch to that checkout. A fresh example uses `python scripts/run_grokking_long.py --p 55 --frac 0.4 --gamma 4 --seed 0 --N 512 --wd 0 --tau_max 10000 --no_stop --stop_factor 3 --save_every_s 120`. The modulo-59 γ = 2 comparison uses the independent [boundary-map reproduction](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/tree/aca46491cc25962343b3705c0733fe212ed9e371/reproductions/pr3), which used the same training arithmetic and stopping rule.
