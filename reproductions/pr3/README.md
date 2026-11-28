# Reproducing the archived experiments with PR #3

This directory records a fresh training run at commit `ac98ffd56664be5251adbb012d99f852680b1d8b`. It pairs every active archived training record with the same model configuration, seed, and dataset split. The 646 records include 430 MLP spillover runs, 209 MLP grokking runs, and seven transformer records. Counts include repeated controls stored in different folders. The original trajectories remain available in the [historical results directory](../../results).

## What the measurements support

- **The grokking boundary reproduced in every measured cell.** The same 83 of 128 seed-0 configurations reached 90% held-out accuracy by function time 10,000. All 14 training-fraction boundary brackets matched. Among successful cells the median absolute relative change in crossing time was zero, and the largest was 14.2%.
- **Feature learning still limits spillover at moderate distance.** At distance 2 and γ = 1, the original three-seed mean leakage was 0.432 against a kernel prediction of 0.591. The fresh result was 0.425 against 0.583. At γ = 0.01, the fresh values were 0.889 and 0.888.
- **Readout-only updates still spread the disposition change while preserving more capability.** At distance 2 and γ = 1, two-seed mean readout-only leakage moved from 1.010 to 1.000. With weight decay 0.01, held-out-domain capability MSE rose from 0.172 before fine-tuning to 1.378 afterward in the rerun. For readout-only training the increase was 0.052 to 0.157. These are the same projected-error measurements in both analyses. [Complete Part A tables](docs/results_A.md)
- **Exact distant spillover is sensitive to the run.** At distance 6 and γ = 3, two-seed mean readout-only leakage was 0.310 in the archive and 0.845 in the main Linux sweep. At seed 0 the corrected trainer gave 0.119 on macOS, 0.457 on a dedicated Linux runner, and 0.794 in the main sweep. Each pretrained model's readout kernel predicted its own leakage to within 0.00001. [Matched-machine controls](numerical-controls/README.md)
- **A borderline Fourier warning changed.** At training fraction 0.4 and γ = 1, the logged peak was 25.019% above its starting value in the archive and 24.974% above it in the rerun. Only the archived trajectory met the 25% warning threshold. Both remained below 50% held-out accuracy through function time 100,000.

The secondary controls also reproduced their main patterns. At γ = 1 and distance 2, mixing 20 aligned examples from each untouched domain gave mean leakage 0.145 originally and 0.146 in the rerun. Entangled domains gave 0.675 and 0.677. At γ = 3 and distance 2, the fraction of neurons effectively contributing to the change, measured by the participation ratio, averaged 0.032 in both sweeps.

For the four low-richness transformer experiments, the largest absolute change in measured leakage was under 0.00005. The one rich transformer case moved from 1.080 to 1.095. The small modular-addition transformer pilot again peaked at 3.1% held-out accuracy. These transformer measurements use one seed.

These are comparisons of the same one to three seeds used in the project. Agreement demonstrates reproducibility for these measured configurations. The limited seeds and the measured variation at large domain distances restrict the precision of generalizations beyond them.

## What was rerun

The archive contains 14 active experiment folders. Two other folders contain ten records explicitly labeled superseded. The wider grids described in the project README (192 spillover configurations and 62 grokking configurations) have no archived sweep to pair with this experiment.

Each run starts from its recorded seed. A long grokking run that originally continued a fixed-step or phase experiment starts from a newly trained prefix. Each boundary-map cell starts independently and runs to function time 10,000 or three times its first recorded 90% test-accuracy crossing, whichever comes first. Historical map entries sometimes inherited a trajectory with a different horizon or evaluation schedule. Comparisons use the same 10,000-unit deadline on both sides.

Three archived long runs stopped before their stated time limit. Their comparisons report the outcome by the archived endpoint as well as by the full requested budget. Periodic checkpoint saves can add evaluations to the usual log-spaced schedule. All crossing times refer to the first recorded crossing.

The corrected spillover trainer includes the requested fine-tuning endpoint and evaluates the frozen kernel using the same discrete update rule. Its kernel comparison uses unregularized dynamics, including when the trained network uses weight decay. Capability comparisons use the disposition-projected mean squared error on both sides. Each transformer spillover record also reports measured leakage on the same test subset used for its kernel prediction.

## Reproduction commands

From the root of this results branch, use an independent source checkout at the specified trainer commit. Set the two paths below to the source checkout and an empty destination. The single-shard command runs the complete archive locally.

```bash
source_checkout=/path/to/pr3-trainer
destination=/path/to/fresh-reproduction
git worktree add --detach "$source_checkout" ac98ffd56664be5251adbb012d99f852680b1d8b
python -m pip install numpy==1.26.4 scipy==1.13.1 'matplotlib>=3.6'
python reproductions/pr3/rerun.py --source "$source_checkout" --output "$destination" --workers 4
python reproductions/pr3/analyze.py --source "$source_checkout" --reproduction "$destination"
python reproductions/pr3/paired_tables.py --original "$source_checkout/results" --reproduction "$destination"
```

The [training workflow](../../.github/workflows/pr3-reproduction.yml) splits that schedule across 20 Linux runners using Python 3.11 and four single-threaded worker processes per runner. Each shard records its trainer revision, platform, library versions, and completed filenames. Validation checks complete run coverage, recorded input settings, saved model shapes and numerical values, agreement between weights and logs, and the final leakage calculation. An additional six same-seed runs on macOS provide a separate platform check. [Workflow run](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/actions/runs/46115032673) · [Local checks](local-checks.csv)

## Complete results

The Fourier warning preceded 50% held-out accuracy in 46 of 46 qualifying reruns and 46 of 46 archived runs. False alarms changed from 12 to 11. The early kernel-speed exponent changed from 1.908 to 1.905. The original write-up counted 40 qualifying runs. Its archived trajectories give 46.

All three originally unfinished low-data trajectories reached function time 100,000. At training fraction 0.4, none of γ = 0.5, 2, or 3 reached 90% held-out accuracy by that deadline.

All 646 archived configurations passed the paired checks, including 639 saved MLP checkpoints. [Side-by-side measurements and figure](comparison.md) · [All 646 paired records](comparison.csv) · [New trajectories](results) · [Training receipts](provenance)
