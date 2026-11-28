# Does γ = 4 still lead on Sandybridge?

Yes. Across the same 16 seeds, γ = 4 won 15 pairs on Sandybridge and 11 on Haswell. The mean advantage in final held-out accuracy was 3.62 percentage points on Sandybridge and 2.04 on Haswell. Seed 14 was the one Sandybridge exception. There, γ = 2 answered 119 of 159 test pairs correctly and γ = 4 answered 115. [Per-seed test counts](paired-seeds.csv)

| OpenBLAS kernel | Mean γ = 2 accuracy | Mean γ = 4 accuracy | Paired gap in points (95% bootstrap interval) | γ = 4 wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| Haswell | 71.50% | 73.55% | +2.04 (+0.86 to +3.26) | 11 / 2 / 3 |
| Sandybridge | 70.13% | 73.74% | +3.62 (+2.16 to +5.11) | 15 / 0 / 1 |

The gap widened by **1.57 percentage points** on average (paired 95% bootstrap interval **+0.04 to +3.30**). Most of the widening came from γ = 2. Across 2,544 held-out classifications per model and kernel, γ = 2 recorded 35 fewer correct answers on Sandybridge (−1.38 points), while γ = 4 recorded five more (+0.20 points). Each γ pair shared a host. The two workflow runs used separate hosted machines, with different CPU models for nine of the 16 seeds. That limits how precisely the change in the gap can be attributed to the kernel alone. [Summary statistics](summary.json) · [Host and fit records](per-fit.csv)

![Paired accuracy gaps by seed. Sandybridge favors γ = 4 on every seed except 14.](paired-gaps.png)

At the logged evaluation nearest function time 500, γ = 4 also led on both kernels across the 15 seeds for which all four fits reached that time. The mean gap was +3.40 points on Sandybridge and +2.39 on Haswell. The difference was +1.01 points (paired 95% interval −0.29 to +2.10). The Sandybridge γ = 4 fit for seed 15 reached its 30,000-update limit at function time 363.61. All 16 seeds contribute to the primary endpoint comparison above. [Matched-time comparisons](paired-seeds-near500.csv)

## How to reproduce the comparison

The Sandybridge workflow trained both γ values from fresh initial weights on the same Linux runner for each seed. The corrected trainer, Python 3.11.18, NumPy 1.26.4, single-threaded OpenBLAS 0.3.23.dev, 256 attention heads, 370 training examples, 159 test examples, and the original stopping rules were the same as in the Haswell study. The backend receipt records the kernel that actually ran. [Protocol](PROTOCOL.md) · [Training workflow](../../../.github/workflows/sandybridge-attention-seeds.yml) · [Completed training jobs](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/actions/runs/46201688833)

The analysis verifies matching split and initialization hashes across all four fits for each seed, checks the trainer revision and artifact hashes, and rescores both sets of saved weights against the same targets. It estimates uncertainty by resampling the 16 whole seeds 50,000 times, keeping each seed’s four measurements together. A positive gap favors γ = 4. A positive change in the gap means the advantage was larger on Sandybridge. [Sandybridge checkpoints and receipts](raw) · [Haswell checkpoints and receipts](../raw) · [Fit measurements and host CPUs](per-fit.csv)

To regenerate the tables, summary, and figure, install the repository requirements and run this command from the repository root.

```bash
python reproductions/attention-seeds/sandybridge/compare_kernels.py
```
