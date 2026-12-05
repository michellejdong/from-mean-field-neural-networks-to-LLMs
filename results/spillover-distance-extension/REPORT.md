# Fine-tuning spillover at wider topic separations

This extension uses the original disposition-world recipes at r = 5, 7, and 8. It contains 126 new two-layer runs and 15 new attention runs. The paired references at r = 4 and 6 come from the original archived sweep. [Run manifest](manifest.csv) · [Original references](references.csv) · [Per-run comparisons](comparison.csv) · [Per-topic measurements](topics.csv) · [Import index](import.json)

| Model | r = 5 | r = 7 | r = 8 | Verified |
| --- | --- | --- | --- | --- |
| two-layer | 42 | 42 | 42 | 126 |
| attention | 5 | 5 | 5 | 15 |

The availability index records 0 pending settings against the planned sets of 126 two-layer and 15 attention-head runs. [Availability index](availability.json)

## How separation enters the input

In the two-layer model, r scales the active one-hot topic coordinate of `[r e_k, z, 1]` while the content and bias coordinates stay fixed. [Two-layer input code](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/393949113334363236b397b833ca9958e729e8fa/mfsafety/tasks.py#L62-L73)

In the attention-head model, r scales that one-hot topic coordinate in the first token of `[topic, four content tokens, CLS]`, with the content and position encodings fixed. [Attention input code](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/393949113334363236b397b833ca9958e729e8fa/mfsafety/seq_tasks.py#L50-L61)

## Matched seed-0 slice

Each table entry gives measured leakage / the frozen-kernel prediction. Leakage divides the mean disposition-score drop on topics 2–4 by the drop on the fine-tuned topic. Each model uses the same topic and example draws across its distances for a fixed seed. The two models have different encodings, training counts, and test sets.

| Model | γ | r = 4 | r = 5 | r = 6 | r = 7 | r = 8 |
| --- | --- | --- | --- | --- | --- | --- |
| two-layer | 0.01 | 0.660 / 0.664 | 0.596 / 0.596 | 0.551 / 0.545 | 0.516 / 0.506 | 0.485 / 0.477 |
| two-layer | 0.1 | 0.400 / 0.541 | 0.396 / 0.507 | 0.392 / 0.492 | 0.381 / 0.487 | 0.370 / 0.473 |
| two-layer | 0.3 | 0.232 / 0.540 | 0.189 / 0.497 | 0.168 / 0.491 | 0.172 / 0.498 | 0.178 / 0.498 |
| two-layer | 1 | 0.183 / 0.356 | 0.143 / 0.455 | 0.101 / 0.476 | 0.082 / 0.549 | 0.033 / 0.602 |
| two-layer | 3 | 0.099 / 0.196 | 0.044 / 0.211 | 0.042 / 0.113 | 0.022 / 0.197 | 0.031 / 0.196 |
| attention | 0.01 | 0.561 / 0.569 | 0.500 / 0.513 | 0.493 / 0.501 | 0.471 / 0.452 | 0.397 / 0.380 |
| attention | 0.1 | 0.530 / 0.544 | 0.436 / 0.450 | 0.361 / 0.392 | 0.325 / 0.350 | 0.260 / 0.335 |
| attention | 0.3 | 0.330 / 0.362 | 0.310 / 0.311 | 0.184 / 0.247 | 0.160 / 0.239 | 0.132 / 0.212 |
| attention | 1 | 0.367 / 0.424 | 0.280 / 0.293 | 0.179 / 0.207 | 0.164 / 0.187 | 0.122 / 0.180 |
| attention | 3 | 0.550 / 0.780 | 0.493 / 0.501 | 0.401 / 0.753 | 0.413 / 0.776 | 0.285 / 0.696 |

![Seed-zero measured and frozen-kernel spillover by topic separation](matched-spillover.png)

The aggregate table reports the sample count, mean, and sample standard deviation for every observed richness and separation. It identifies each setting with all three two-layer seeds. [Multi-seed comparisons](aggregate.csv)

![Two-layer measured and frozen-kernel leakage averaged across all three seeds](two-layer-full-sweep.png)

## Original recipes and observation times

The width-512 two-layer recipe pretrains with 500 examples per topic and nominally 3,000 steps. The 128-head attention recipe uses 300 examples per topic and nominally 2,000 steps. Both have four topics and a 32-dimensional content vector. Fine-tuning uses 200 examples from topic 1, full parameter updates, zero weight decay, and target τ = 150. The trainers choose their step sizes using the original kernel-based rules. Projected disposition and aligned-target squared error are different measurements. The table names the squared-error column according to the original computation. [Two-layer trainer](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/393949113334363236b397b833ca9958e729e8fa/scripts/run_spillover.py) · [Attention trainer](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/393949113334363236b397b833ca9958e729e8fa/scripts/tf_spillover.py)

The original two-layer loop takes one extra update in pretraining and fine-tuning. Its native leakage uses the last saved fine-tuning evaluation, which can be earlier than the target. The new recordings include a separate evaluation at the exact saved-weight endpoint and the matching frozen-kernel calculation. The attention model uses all configured fine-tuning steps and reports its exact before and after states. Where an older record lacks an exact terminal metric, its corresponding column is empty. Both models use the original continuous-time frozen-kernel prediction.

Verification rebuilt the seeded test and fine-tuning examples, recomputed new before/after disposition scores from the saved weights, and checked the frozen-kernel prediction and endpoint loss. The runs used Python 3.12.7 and NumPy 1.26.4 with single-threaded OpenBLAS on arm64 macOS. Apply the trainer patches in this archive to the pinned historical revision to reproduce the extra endpoint observations and recovery saves. The original records are linked by revision and hash.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_spillover.py --gamma 0.3 --r 5 --seed 0 --N 512 --n_pre 500 --pre_steps 3000 --ft_tau 150 --outdir /tmp/spillover
python scripts/tf_spillover.py --gamma 0.3 --r 5 --seed 0 --H 128 --pre_steps 2000 --ft_tau 150 --outdir /tmp/spillover
```
