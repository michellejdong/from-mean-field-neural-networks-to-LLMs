# Longer modulo-10 examples across three seeds

At γ = 20, the original 40%-training seed-0 run fit all 40 training pairs and answered 0 of 60 held-out pairs correctly at τ = 10,000. Does the same pattern persist with more training and different random seeds? We kept the modulus, width, richness and trainer fixed and repeated the experiment at seeds 1 and 2. All three models fit all 40 training additions and missed all 60 held-out additions at both τ = 10,000 and τ = 50,000. Within each seed, every held-out prediction was identical at the two endpoints. For seed 0, 8,744 of 15,360 stored weight values changed. Replaying its 600 held-out scores in higher precision gave a largest absolute change of 5.47e-07. [Exact manifest](manifest.csv) · [Retained curves](histories.json) · [Individual gains and losses](pair-changes.csv)

| Seed | Stage | End τ | Accepted updates | Correct train / 40 | Correct held out / 60 | Held-out score loss | First held-out 90% τ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | original | 10,000.00 | 470,705 | 40 | 0 | 0.75452 | — |
| 0 | long | 50,000.00 | 2,293,372 | 40 | 0 | 0.75452 | — |
| 1 | original | 10,000.00 | 448,545 | 40 | 0 | 0.75980 | — |
| 1 | long | 50,000.00 | 2,247,319 | 40 | 0 | 0.75980 | — |
| 2 | original | 10,000.00 | 636,238 | 40 | 0 | 0.71335 | — |
| 2 | long | 50,000.00 | 2,832,001 | 40 | 0 | 0.71335 | — |

![Training and held-out accuracy and held-out score loss for three seeds on modulo 10](longer-seeds.png)

## What changes across seeds

Each seed fixes a permutation of the 100 ordered input pairs and the paired random initialization. For a given seed, the original and longer stages use the same 40 training pairs and 60 held-out pairs. A single additional correct held-out answer is 1/60, about 1.67 percentage points. The per-seed comparison isolates changes between the two saved endpoints on the same examples. Comparing different seeds changes both the split and initialization.

## Did the weights and scores move?

The saved parameters are the entries of the input and readout weight arrays. Each held-out addition has 10 scores, one per possible sum. To compare very small changes, the replay evaluates the stored weights in double precision and uses Python’s `math.fsum` to sum each set of 512 neuron contributions. The last column counts how many of the 60 winning labels agree with the training-precision replay at each endpoint. [Measured weight and score changes](pair-changes.csv)

| Seed | Weight values changed | Held-out scores changed | Largest absolute score difference | Winning labels confirmed, original / longer |
| --- | --- | --- | --- | --- |
| 0 | 8,744 / 15,360 | 600 / 600 | 5.46765e-07 | 60 / 60 |
| 1 | 8,792 / 15,360 | 600 / 600 | 3.47756e-07 | 60 / 60 |
| 2 | 5,614 / 15,360 | 600 / 600 | 4.12406e-07 | 60 / 60 |

## What did the model predict instead?

For the held-out sum (0 + 1) mod 10, the true answer is 1. At seed 0, the original model predicted 2, one position ahead around the clock. Its longer run predicted 2. The figure counts the offset (prediction − true sum) mod 10 for every held-out input. An offset of 9 means one position behind. At the original seed-0 cutoff, all nine possible wrong offsets appeared. [Every held-out prediction](held-out-predictions.csv) · [Counts behind the figure](error-offsets.csv) · [Replay the saved weights](replay_sums.py)

![Counts of the ten possible prediction offsets for each seed and observed endpoint](error-offsets.png)

## How to reproduce the two stages

The network has width 512, a quadratic activation, zero weight decay, and initial nominal step size 0.4/20. The native adaptive trainer can restore earlier states and reduce the step size. The original window targets τ = 10,000 with the same saturation, stability, and three-times-90% rules as the parent clock study. A seed ending at the full cutoff without a recorded 90% held-out crossing starts a separate continuation from those exact weights, with τ = 50,000 as the cap. A native resume resets its stability-check interval and logging schedule. [Trainer and stability patch](../REPORT.md#training-and-endpoint-checks) · [Branch search and reused source](source-audit.json)

The manifest identifies each raw history and weights file from the repository root and records both SHA-256 hashes. Seed 0's original pair is pinned to commit 9881007fc6d5a0cac29bce0d3022648dcab2a4dd. The other rows were freshly trained. The verifier rebuilt the seeded split, first update, and saved endpoint scores, checked the JSON embedded in each weights file, and verified the full retained prefix for every continuation. [Native console receipts](receipts)

To train one of the seeds in the table, start at the root of a clean checkout of this study's review revision and apply the included stability patch once. The two commands save the original and extended histories in separate directories. The final command replays the public weights, exports every held-out prediction and its error offset, and rebuilds both figures and the gains-and-losses table.

```sh
git apply results/modulus-comparison/very-high-richness/stability-endpoint.patch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_grokking_long.py --p 10 --frac 0.4 --gamma 20 --N 512 --seed 1 --wd 0 --tau_max 10000 --stop_factor 3 --save_every_s 120 --outdir /tmp/clock20-seed1/original
python scripts/run_grokking_long.py --resume /tmp/clock20-seed1/original/grok_p10_f0.4_g20.0_wd0.0_N512_s1_long.json --tau_max 50000 --stop_factor 3 --save_every_s 120 --outdir /tmp/clock20-seed1/long
python results/modulus-comparison/very-high-richness/longer-seed-examples/replay_sums.py
```
