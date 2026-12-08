# High richness and model depth at 90% training

Can a deeper network learn modulo-59 addition on unseen inputs when richness increases? All six models learned every training sum. On the same 348 unseen ordered pairs, the three-map networks finished at 348 correct across all three richness values. The four-map network finished at 2, 347, and 348 correct as γ increased from 100 to 1,000 to 10,000. These are six parameter settings on one split and seed.

## Experiment outline

1. Shuffle all 59² = 3,481 ordered pairs once with NumPy seed 0. Use 3,133 for training and the remaining 348 for evaluation. The label for the ordered pair `(a, b)` is `(a + b) mod 59`.
2. Compare the same three- and four-map square-activation networks as the earlier depth study. The input encodes two residues in 118 coordinates, and the readout produces 59 class scores. The three-map path is **118 → 224 → 224 → 59** (89,824 parameters). The four-map path is **118 → 172 → 172 → 172 → 59** (89,612 parameters).
3. Train each architecture from the study’s paired initialization at γ = 100, 1,000, and 10,000, using zero weight decay and full-batch updates. Richness γ scales the model’s readout and parameter dynamics. The nominal first step is `min(0.4, 0.4/γ)`. The native trainer checks stability every 2,000 accepted updates and at the budget boundary.
4. Stop at 16,000 attempted updates or function time τ = 2,000. All six reached the attempt limit first. An attempted update counts toward the budget even when the trainer later restores a checkpoint. An accepted update contributes its step size to τ. Each run has its own endpoint.

[Parent study and full protocol](../high-fraction/README.md) · [Pinned trainer](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/fd42bdc0b3ecc9438ccd597ee72ba7cae78bd73c/scripts/run_depth_pilot.py)

## Results at the end of each run

| γ | Learned maps | Train correct / 3,133 | Held out / 348 | Train loss | Held-out loss | Final τ | Accepted updates | Rollbacks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 3 | 3,133 | 348 (100.00%) | 0.000189261 | 0.00154728 | 7.53674 | 14,000 | 5 |
| 100 | 4 | 3,133 | 2 (0.57%) | 0.0116251 | 0.7945 | 3.15039 | 14,000 | 6 |
| 1,000 | 3 | 3,133 | 348 (100.00%) | 8.69913e-05 | 0.000398949 | 0.150386 | 12,506 | 6 |
| 1,000 | 4 | 3,133 | 347 (99.71%) | 0.000414703 | 0.106825 | 0.0254801 | 11,530 | 9 |
| 10,000 | 3 | 3,133 | 348 (100.00%) | 0.00017819 | 0.000688466 | 0.00304825 | 12,000 | 10 |
| 10,000 | 4 | 3,133 | 348 (100.00%) | 0.00656324 | 0.0225757 | 0.000389404 | 10,000 | 12 |

Accuracy counts the inputs for which the highest-scoring residue equals the true sum. Loss is half the squared error of all 59 scores against the one-hot target, averaged over the split. For example, at γ = 10,000 both depths chose every held-out label correctly, while the four-map held-out score loss was about 0.0226 and the three-map loss about 0.000688. Getting the winning label right leaves room for different score errors.

![Held-out accuracy and score loss against accepted updates for both depths at three richness values](held-out-trajectories.png)

At γ = 100, the four-map model’s best post-initialization held-out score was 8/348 (2.30%), and it finished at 2/348 (0.57%). Uniform guessing has expected accuracy 1/59 (1.69%). Five of the six settings reached 90% held out within their observed windows. At γ = 1,000, the four-map network missed one final held-out sum. A longer window or another seed could change these observations.

## Compare the same budget

For each γ and each horizontal axis, take the smaller of the two endpoints and use each model’s last saved observation at or before that cutoff. The two observations can fall at different values on the chosen axis. Full-precision times, accepted counts, both losses, and both correct counts are available in the [shared-window table](matched-windows.csv).

| γ | Shared budget | Cutoff | Observed axis values (3 / 4 maps) | Held-out correct out of 348 (3 / 4 maps) |
| --- | --- | --- | --- | --- |
| 100 | Function time τ | 3.15039 | 3.05493 / 3.15039 | 348 / 2 |
| 100 | Accepted updates | 14,000 | 14,000 / 14,000 | 348 / 2 |
| 1,000 | Function time τ | 0.0254801 | 0.0241016 / 0.0254801 | 151 / 347 |
| 1,000 | Accepted updates | 11,530 | 11,349 / 11,530 | 348 / 347 |
| 10,000 | Function time τ | 0.000389404 | 0.000378125 / 0.000389404 | 2 / 348 |
| 10,000 | Accepted updates | 10,000 | 10,000 / 10,000 | 348 / 348 |

At γ = 10,000, four maps had solved 348/348 at τ ≈ 0.0003894. The three-map run’s last observation within that window was update 605, when it solved 2/348. When both had taken 10,000 accepted updates, both solved 348/348. The answer to “which got there first?” depends on how progress is measured. Attempt counts include rejected work and add a third way to describe cost.

## When did the models generalize?

| γ | Maps | First 99% train (τ) | First 90% held out (τ) | Retained checkpoints |
| --- | --- | --- | --- | --- |
| 100 | 3 | 0.4295 | 0.482 | 143 |
| 100 | 4 | 0.241 | Unobserved | 140 |
| 1,000 | 3 | 0.0255312 | 0.0255312 | 139 |
| 1,000 | 4 | 0.00506836 | 0.00676172 | 133 |
| 10,000 | 3 | 0.00160762 | 0.00160762 | 112 |
| 10,000 | 4 | 0.000179077 | 0.000179077 | 124 |

These are first retained post-update crossings. Overlapping symbols mean the two thresholds were first observed at the same checkpoint. A missing diamond means 90% held out was unobserved through the final tick. The observation schedule cannot resolve what happened between adjacent checkpoints.

![First observed training and held-out thresholds with final observation times on a log scale](milestone-times.png)

## Reproduce the comparison

Run from the repository root with Python, NumPy, SciPy, and Matplotlib. Use single-threaded BLAS for exact replay. The original machine was an Apple M3 Pro running Python 3.12.7, NumPy 1.26.4, and OpenBLAS 0.3.21.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
for g in 100 1000 10000
do
  python scripts/run_depth_pilot.py --p 59 --frac 0.90 --seed 0 --gamma "$g" \
    --width1 224 --width2 224 --tau-max 2000 --max-updates 16000 --outdir /tmp/mod59-depth
  python scripts/run_depth_pilot.py --p 59 --frac 0.90 --seed 0 --gamma "$g" \
    --width1 172 --width2 172 --width3 172 --tau-max 2000 --max-updates 16000 --outdir /tmp/mod59-depth
done
python results/depth-pilot/high-richness-90-percent/analyze.py --replay --workers 6
```

The [manifest](manifest.csv) lists the split hashes, file hashes, endpoints, thresholds, and source paths for all six settings. Each [raw run](runs/) has a JSON history and a final weight file containing an exact embedded copy of its history. The [verification script](analyze.py) independently scores the final weights on both splits. The [fresh replay results](replay-checks.csv) cover all 791 retained observations, including training and held-out accuracy and loss, Fourier IPR, function time, accepted updates, and final parameter arrays. An exact replay also checks stop reasons, attempts, and rollbacks. Wall-clock save times can differ across machines.
