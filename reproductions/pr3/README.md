# Reproducing the archived experiments with PR #3

This directory records a fresh training run at commit `ac98ffd56664be5251adbb012d99f852680b1d8b`. It pairs every active archived training record with the same model configuration, seed, and dataset split. The 646 records include 430 MLP spillover runs, 209 MLP grokking runs, and seven transformer records. Counts include repeated controls stored in different folders. The original trajectories remain available in the [historical results directory](../../results).

At long domain distances, exact readout-only leakage varied substantially across fresh runs with a fixed seed. In each run the readout kernel still tracked the measured leakage. The [matched-machine comparison](numerical-controls/README.md) shows both trainer revisions on macOS and Linux.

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
