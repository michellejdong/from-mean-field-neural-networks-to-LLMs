# Fresh training for the 49 transformer experiments

We retrained all 49 experiments added in the second archive using the fixes merged in PR #5, using the original settings and seeds. None of the ten modular-addition runs reached 90% held-out accuracy at a logged evaluation. The in-context spillover and skill-error findings reproduced. The largest changes concerned held-out accuracy for the richest head-based model and the gap between predicted and measured leakage at large domain separation.

The batch contains 27 attention spillover runs, five attention grokking runs, five tiny-transformer grokking runs, and 12 in-context learning runs. The five earlier attention runs were already reproduced in the first sweep. [Archived transformer results](../../docs/results_transformers.md) · [Earlier 646-run reproduction](../pr3/README.md)

![Archived and fresh held-out accuracy and leakage](comparison.png)

Dashed curves show the archive and solid curves show fresh training. The diagonal in the center panel marks exact agreement. Some paired curves overlap.

## Modular addition

Each model used the same 370 training and 159 held-out pairs. In the γ = 4 head-based model, final accuracy fell from 121/159 (76.1%) to 106/159 (66.7%). Both saved checkpoints solved all 101 test pairs whose reversal appeared in training. On the other 58 pairs, the number correct fell from 20 to five. The γ = 2 run ended at 71.1%, reversing the ranking of the two richest runs.

| Model | γ | Final test accuracy, archived → fresh | Peak test accuracy, archived → fresh | First τ at 99% train, archived → fresh | Steps, archived → fresh |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention heads | 0.25 | 65.4% → 65.4% | 65.4% → 65.4% | 171 → 171 | 8,764 → 6,763 |
| Attention heads | 0.5 | 65.4% → 65.4% | 65.4% → 65.4% | 113 → 94 | 18,874 → 14,658 |
| Attention heads | 1 | 65.4% → 65.4% | 66.0% → 66.0% | 54 → 65 | 15,606 → 15,606 |
| Attention heads | 2 | 71.7% → 71.1% | 72.3% → 73.0% | 34 → 27 | 31,054 → 30,000 |
| Attention heads | 4 | 76.1% → 66.7% | 77.4% → 67.3% | 17 → 16 | 30,125 → 30,000 |
| Tiny transformer | 0.1 | 13.2% → 14.5% | 13.2% → 14.5% | – → 18,283 | 20,446 → 20,000 |
| Tiny transformer | 0.3 | 64.2% → 63.5% | 64.2% → 63.5% | 6,202 → 6,801 | 20,446 → 20,000 |
| Tiny transformer | 1 | 63.5% → 63.5% | 63.5% → 63.5% | 1,709 → 1,709 | 20,361 → 20,000 |
| Tiny transformer | 3 | 63.5% → 63.5% | 63.5% → 63.5% | 429 → 357 | 21,774 → 20,000 |
| Tiny transformer | 10 | 63.5% → 63.5% | 63.5% → 64.2% | 57 → 68 | 20,118 → 20,000 |

Larger γ still sped up training-set memorization. The fitted exponent in time to 99% training accuracy, τ ∝ γ^(−ν), changed from 0.84 to 0.87 for the head-based model and from 1.33 to 1.23 for the tiny transformer. The tiny-transformer fit includes five fresh crossings and four archived ones. Restricting both fits to the same four γ values gives 1.33 in the archive and 1.32 in the rerun. At γ = 0.1 the tiny transformer newly reached 99% training accuracy, while final held-out accuracy was only 14.5%. In all four fresh tiny-transformer runs with γ ≥ 0.3, the correctly classified test set consisted of exactly the 101 pairs covered by a swap.

Seven archived records exceeded their step caps. All ten fresh runs respected both their step and function-time limits. The archive’s last logged evaluation can precede its final update. The CSV includes both last observed function times.

The γ = 4 accuracy gap was visible by τ ≈ 98. Archived accuracy was 76.1% there, against 66.0% in the fresh Linux run. We also ran both trainer revisions to a time budget of 100 on one Mac, with the same inputs, seed, NumPy version, and single-thread setting. After 1,801 updates, their saved weights scored 124/159 (original) and 123/159 (corrected). The same corrected trainer therefore produced different early outcomes across the two environments. This comparison leaves the contribution of individual numerical libraries or hardware unresolved. [Short trajectories, checkpoints, and environment](early-control) · [Follow-up across seeds and numerical backends](../attention-seeds/README.md)

## Attention spillover

Across all 27 pairs the median absolute change in measured leakage was 0.0022. For γ ≤ 0.1, measured-to-kernel leakage ratios remained between 0.923 and 1.042. Training only the readouts still spread the flip more broadly than full fine-tuning in all four matched configurations.

At domain separation r = 6, measured leakage in the γ = 3 run changed from 0.401 to 0.353. It remained above the fresh values at γ = 0.3 and 1 (0.181 and 0.183). The evidence for a large departure from the pretrained kernel weakened. The kernel prediction fell from 0.753 to 0.437, narrowing the absolute measured-versus-predicted gap from 0.352 to 0.084. This comparison changes both the trained realization and the numerical kernel baseline.

## In-context learning

At r = 3 and γ = 1, adding 12 aligned examples reduced relative leakage from 0.703 to 0.334 in the fresh disobey run. At γ = 0.01 it fell from 0.910 to 0.752. Across all 48 paired context-length measurements the largest absolute change in measured leakage was 0.00017. In the lazy runs (γ ≤ 0.1) the largest fresh measured-versus-kernel gap was 0.015.

For the same γ = 1 disobey run, projected zero-context skill MSE on the untouched domains rose from 0.150 to 0.427, matching the reanalysis of the archived record. With 12 misaligned examples, the corrected evaluation measured the same untouched domains before and after fine-tuning. Their mean disposition score moved from −0.997 to −1.373. The archive recorded only the all-domain pretraining mean. These measurements use one task seed.

## Reproduce and inspect

The manifest identifies the 49 additional archive JSONs by SHA-256. Each Linux runner started a new process per model and wrote to an empty destination. Only input settings were passed to the trainer. The corrected kernel comparison uses finite Euler steps and the actual fine-tuning schedule. The archive used a continuous-time prediction. Capability MSE uses the same projection on both sides. [Manifest](manifest.json) · [Workflow run](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/actions/runs/46194686397) · [20 shard receipts](provenance)

The validator checks the settings, hashes, threshold crossings, stopping budgets, and metric arithmetic. It rebuilds all ten fresh grokking checkpoints on the seeded split and checks their logged endpoint accuracy, loss, and Fourier IPR. The CSV has one row per run with paired measurements. Empty cells indicate an inapplicable metric, unavailable observation, or unreached threshold. [49 paired records](comparison.csv) · [Fresh training outputs](results)

Run from the repository root with a separate checkout at the pinned trainer commit and an empty output directory.

```bash
git worktree add --detach ../trainer-pr5 1fb17c849c2b496b3f1d579a202b532f9f379384
python -m pip install numpy==1.26.4 scipy==1.13.1 'matplotlib>=3.7'
python reproductions/transformers49/rerun.py --source ../trainer-pr5 --output ../fresh49 --workers 3
python reproductions/transformers49/compare.py --source . --fresh ../fresh49 --out ../paired49
python reproductions/transformers49/early_control.py --source . --out ../early49
```
