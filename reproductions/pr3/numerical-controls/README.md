# How much of the change comes from the trainer fixes?

The largest leakage changes in the first batches occurred at high richness. I reran both trainer revisions on the same machine for two distant readout-only cases, a high-richness full fine-tuning case, and a low-richness control. Each machine used full-sized runs with the original seed and training settings. The four diagnostic configurations do not add independent seeds to the main sweep.

| Condition | Seed | Archive | Original code on macOS | PR #3 on macOS | Original code on a Linux runner | PR #3 on that Linux runner | Main Linux sweep with PR #3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Readout only, γ = 3, distance 6 | 0 | 0.450 | 0.147 | 0.119 | 0.530 | 0.457 | 0.794 |
| Readout only, γ = 3, distance 6 | 1 | 0.171 | 0.374 | 0.393 | 0.941 | 0.896 | 0.896 |
| Full fine-tuning, γ = 10, distance 3 | 2 | 0.317 | 0.315 | 0.314 | 0.220 | 0.222 | 0.222 |
| Full fine-tuning, γ = 0.01, distance 2 | 0 | 0.839 | 0.839 | 0.839 | 0.839 | 0.839 | 0.839 |

For the distant readout-only case at seed 0, the code update changed leakage by −0.029 on macOS and −0.073 on the dedicated Linux runner. The corrected trainer produced a much wider spread across executions, from 0.119 to 0.794. Even the two Linux executions with the same Python, NumPy, and SciPy versions gave different results at this seed. Their final pretraining losses already differed, 0.00933 on the dedicated runner and 0.01267 in the main sweep. The exact source of the numerical variation is unresolved.

The readout-kernel prediction tracked measured leakage to within 0.00001 in every readout-only comparison shown here. This supports predicting the effect of a readout update from the learned features of that particular pretrained model. A fixed seed alone did not reproduce the amount of distant spillover. For the low-richness control, every leakage value in the table agrees to five decimal places.

The original trainer revision is `3939491` and the corrected revision is `ac98ffd`. The Linux comparison ran both revisions in one job with single-threaded BLAS, Python 3.11, and NumPy 1.26.4. The Mac comparison used Apple silicon, Python 3.12, and NumPy 2.5.5 with Accelerate. The CSV files include unrounded leakage, kernel predictions, pretraining loss, step sizes, endpoint, and version information. [Original Linux](original-linux.csv) · [Corrected Linux](pr3-linux.csv) · [Original macOS](original-macos.csv) · [Corrected macOS](pr3-macos.csv) · [Linux job](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/actions/runs/46117212409)
