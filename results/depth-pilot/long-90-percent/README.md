# Longer depth replay at 90% training

Three longer runs extend the same modulo-59 setup at α = 0.90, γ = 5, seed 0, and zero weight decay. All use the same ordered split, 3,133 training and 348 held-out ordered pairs, and full-batch half mean squared vector-score error. Depth counts learned maps. [Report and plots](REPORT.md) · [Run manifest](manifest.csv) · [Comparison and post-fit measurements](comparison.csv) · [Aligned time comparisons](synchronized.csv) · [Replay verification](replay-verification.csv)

| Maps | Dimensions | Parameters |
| --- | --- | ---: |
| 2 | 118 → 512 → 59 | 90,624 |
| 3 | 118 → 224 → 224 → 59 | 89,824 |
| 4 | 118 → 172 → 172 → 172 → 59 | 89,612 |

Each model starts from its original paired initialization and uses square hidden activations. The deeper internal bridges keep the same scale `1/√(6 × incoming width)`. The linear readout normalizes by γ times the last hidden width. The first nominal step size remains 0.08. [Earlier high-fraction methods](../high-fraction/README.md)

The two-map run continues from the exact archived W and A at step 1,438. Its original endpoint preceded the first adaptive check at step 2,000. Every saved step used η = 0.08 and the observed clock and log schedule reproduced exactly from their starting values. This identifies the original initial rollback checkpoint, the infinite starting guard loss, and the original accepted-step check phase. The continuation patch restores that state and leaves gradient updates unchanged. The run disables both normal saturation stopping and the three-times-90% rule with `--no_stop` and the default empty stop factor. The three- and four-map runs start from their original initializations with the same pilot gradient and guard, τ = 10,000, and up to 400,000 attempted updates. The legacy two-map loop can pass the target by one step, which is recorded in the manifest. [Original two-map trainer](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/393949113334363236b397b833ca9958e729e8fa/scripts/run_grokking_long.py) · [Continuation patch](two-layer-continuation.patch) · [Pinned deeper trainer](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/7096353ecac28be324379be1924399a5b96156b9/scripts/run_depth_pilot.py)

The four-map run recovered from an interrupted save using its previous complete checkpoint at τ = 2,928.88 and step 44,000. The recovery patch restores the accepted weights, last guard loss, η, counters, and logging phase. It preserves the saved prefix and reproduces the interrupted run's printed adaptive checks through step 50,000. The input checkpoint is archived in `recovery/`. To reproduce the recovery itself, apply `four-layer-recovery.patch` to the pinned deeper trainer and add `--resume-checkpoint` with that NPZ path to the four-map command below. [Four-layer recovery patch](four-layer-recovery.patch)

The runs used Python 3.12.7 and NumPy 1.26.4 with single-threaded OpenBLAS on arm64 macOS. For the two-map run, check out `393949113334363236b397b833ca9958e729e8fa`, apply `two-layer-continuation.patch`, and supply the original JSON and companion NPZ from the manifest. For the deeper runs, use `7096353ecac28be324379be1924399a5b96156b9` and the second command. Omit `--width3` and use 224 for both remaining widths for the three-map run.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_grokking_long.py --resume results/B_map/grok_p59_f0.9_g5.0_wd0.0_N512_s0_long.json \
  --continue-precheck --tau_max 10000 --no_stop --save_every_s 120 --outdir /tmp/long-depth-replay
python scripts/run_depth_pilot.py --p 59 --frac 0.9 --gamma 5.0 --seed 0 \
  --width1 172 --width2 172 --width3 172 --tau-max 10000 --max-updates 400000 \
  --outdir /tmp/long-depth-replay
```

All measurements use retained checkpoints. The shared plot boundary is the smallest usable endpoint, capped at τ = 10,000. At each target in `synchronized.csv`, every depth uses its latest saved observation at or before that target. This preserves the distinct logged times instead of estimating interpolated values. The full saved comparisons and original endpoints are also tabulated.

The original-fit definitions carry over. Fit is the first logged 99% training accuracy after initialization. The first 25%, 50%, 75%, and 90% post-fit crossings require strictly later points. A sustained ≥90% period here means at least three consecutive post-fit checkpoints at or above 90% held out, spanning at least 100 τ. The comparison also checks the earlier intermediate-plateau rule and lists the best retained score beyond each depth's original endpoint. [Metric logic](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/7096353ecac28be324379be1924399a5b96156b9/scripts/depth_pilot_metrics.py)

For the two-map continuation, verification checks the exact archived prefix and confirms successful acceptance at the original first check of step 2,000. For deeper replays, it aligns the shared archived and replayed observations by accepted step before the old terminal step, excluding initialization. It records both exact equality and agreement at relative tolerance 2 × 10⁻⁶ and absolute tolerance 10⁻⁸ across τ, η, accuracies, losses, and IPR. The independent two-map replay from initialization reproduced its first 90% crossing and yielded different weights at the original endpoint. Its history, weights, and hashes are included with the verification. The manifest preserves the pinned original and longer-run artifact hashes and actual horizons. Verification also reproduced retained losses, accuracy, and Fourier IPR from the initial and final weights. [Independent replay artifacts](verification/) · [Verification table](replay-verification.csv)
