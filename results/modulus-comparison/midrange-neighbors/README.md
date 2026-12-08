# Moduli 47/48 and 53/54 at four richness values

This extension compares γ = 1.25, 4, 5, and 10 for the two adjacent pairs. Twelve runs are new. The modulo-47 and modulo-53 cases at γ = 1.25 and 4 reuse the original four seed-0 histories and checkpoints. [Report and figures](REPORT.md) · [16-run manifest and SHA-256](manifest.csv) · [Pairwise results](pair-comparison.csv) · [Per-run windows](comparison.csv) · [Post-update thresholds](thresholds.csv)

The two-layer model uses a square activation, width 512, seed 0, paired Gaussian initialization, and zero decay. Each input is an ordered pair `(a, b)` encoded by two one-hot blocks. The trainer uses the first `round(0.40 × p²)` entries of the seeded permutation as training pairs and computes the held-out half mean squared vector-score error and argmax accuracy on the remainder. The four richness values share their exact ordered split and initialization at a fixed p. [Earlier clock study](../larger-neighbors/README.md) · [Trainer at the recorded commit](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/957dff6569f699798b37e1d394b8eb9621d44e88/scripts/run_grokking_long.py)

The planned cutoff is τ = 10,000. The earlier `--stop_factor 3` rule remains active and can end a run at three times the trainer's first scheduled 90% held-out crossing. The saturation-and-stable-IPR stop is disabled. The nominal first η is 0.4/γ, giving 0.32, 0.10, 0.08, and 0.04. Successful checks can grow the step by 25% up to 0.4. A failing stability check halves it, restores the last checked state, and discards intervening measurements. The histories retain the actual η and τ. [Original pinned archive](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/tree/db8c38f86829c894b9c786d86cdbf989d0f609d9/results/modulus-comparison)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/run_grokking_long.py --p 54 --frac 0.4 --gamma 10.0 --N 512 --seed 0 \
  --wd 0.0 --tau_max 10000 --no_stop --stop_factor 3 --save_every_s 120 \
  --outdir /tmp/midrange-neighbor-moduli
```

The matched window ends at the shorter retained endpoint in a pair, capped at the planned cutoff. The last checkpoint within that window can be earlier than its boundary. The planned-cutoff rows retain each run's actual endpoint, including an early positive stop. Thresholds are first saved post-update observations that meet `ceil(target × split size)` correct. The early 90% label means by twice the first logged 90% training time. The delayed label means later than that. The plots show all retained observations with observed endpoints. CSV loss fields include each split's score loss at its first threshold crossing and the last retained observation in each window.

The manifest pins the earlier source and all trainer inputs, including the cutoff, steps, split hashes, and file hashes. As in the previous release, the validator reconstructed the partitions and initialization, checked the first update and final weights against the accuracy, loss, and IPR logs, and matched the public SHA-256 references for every inherited file. New-run rollback counts come from the trainer console. The archived four histories supply their recorded η and τ without a rollback count in this archive.
