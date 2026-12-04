# Clock coverage at gamma 5 and 10

The sweep covers the 37 previously measured moduli and adds the first measurements for 55, 56, 57, and 58. The 41 clock sizes include 22 composites and 19 primes. Each setting uses seed 0, 40% training, width 512, paired initialization, and zero weight decay. [Run manifest](manifest.csv) · [Thresholds](thresholds.csv) · [Window measurements](comparison.csv) · [Importable histories](histories.json) · [Availability](availability.json)

| Richness γ | New | Original archive | Pending |
| --- | --- | --- | --- |
| 5 | 0 | 16 | 25 |
| 10 | 11 | 4 | 26 |

![First held-out 90% crossings and measured endpoints for gamma 5 and gamma 10](thresholds.png)

## New trajectories

| Modulus | γ | Type | Native endpoint τ | First held-out τ90 | Peak held out | Final held out | Final held-out loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 10 | prime | 2,025.18 | — | 0.00% | 0.00% | 0.7696 |
| 6 | 10 | composite | 10,000.00 | — | 0.00% | 0.00% | 0.6595 |
| 7 | 10 | prime | 10,000.00 | — | 0.00% | 0.00% | 0.7033 |
| 8 | 10 | composite | 10,000.00 | — | 0.00% | 0.00% | 0.7802 |
| 9 | 10 | composite | 10,000.00 | — | 4.08% | 0.00% | 0.6947 |
| 10 | 10 | composite | 10,000.00 | — | 5.00% | 0.00% | 0.7124 |
| 11 | 10 | prime | 10,000.00 | — | 4.11% | 0.00% | 0.7365 |
| 12 | 10 | composite | 10,000.00 | — | 0.00% | 0.00% | 0.7069 |
| 13 | 10 | prime | 10,000.00 | — | 1.98% | 0.00% | 0.7039 |
| 14 | 10 | composite | 10,000.00 | — | 5.08% | 0.00% | 0.7149 |
| 15 | 10 | composite | 10,000.00 | — | 5.93% | 0.00% | 0.7132 |

![Held-out accuracy and Fourier IPR for the new gamma-10 clocks](gamma-10-curves.png)

## Earlier trajectories

| Modulus | γ | Type | Native endpoint τ | First held-out τ90 | Peak held out | Final held out | Final held-out loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 5 | prime | 10,000.00 | — | 0.00% | 0.00% | 0.7762 |
| 6 | 5 | composite | 10,000.00 | — | 9.09% | 0.00% | 0.6534 |
| 7 | 5 | prime | 10,000.00 | — | 0.00% | 0.00% | 0.6987 |
| 8 | 5 | composite | 10,000.00 | — | 2.63% | 0.00% | 0.7229 |
| 9 | 5 | composite | 10,000.00 | — | 4.08% | 0.00% | 0.7602 |
| 10 | 5 | composite | 10,000.00 | — | 5.00% | 0.00% | 0.7405 |
| 11 | 5 | prime | 10,000.00 | — | 0.00% | 0.00% | 0.8516 |
| 12 | 5 | composite | 10,000.00 | — | 0.00% | 0.00% | 0.6982 |
| 13 | 5 | prime | 10,000.00 | — | 5.94% | 0.00% | 0.6834 |
| 14 | 5 | composite | 10,000.00 | — | 0.85% | 0.00% | 0.7037 |
| 15 | 5 | composite | 10,000.00 | — | 2.96% | 0.00% | 0.6826 |
| 47 | 5 | prime | 10,000.00 | — | 8.38% | 8.15% | 0.7405 |
| 48 | 5 | composite | 10,000.00 | — | 28.65% | 27.93% | 0.6333 |
| 53 | 5 | prime | 10,000.00 | — | 36.38% | 33.35% | 0.6943 |
| 54 | 5 | composite | 10,000.00 | — | 48.11% | 44.40% | 0.6761 |
| 59 | 5 | prime | 2,933.00 | 977.58 | 100.00% | 100.00% | 0.09809 |
| 47 | 10 | prime | 10,000.00 | — | 45.21% | 44.83% | 0.5528 |
| 48 | 10 | composite | 10,000.00 | — | 59.70% | 59.70% | 0.5192 |
| 53 | 10 | prime | 10,000.00 | — | 83.92% | 81.84% | 0.5062 |
| 54 | 10 | composite | 734.30 | 244.75 | 100.00% | 100.00% | 0.1946 |

The original histories link to the midrange and small-clock reports. The audit recovered the original wide-sweep modulo-59, γ = 5 record through **τ = 2,933.00**, where it had 100% held-out accuracy. A separate reproduction at the same setting remains linked as an alternate source. [Original midrange report](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/1301ec48b19aad6bba27c5d5f6d64d727137e52a/results/modulus-comparison/midrange-neighbors/REPORT.md) · [Original small-clock study](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/tree/eb7ed83de71d42187d094a3c27c5e81faa52f305/results/small-clock-extension) · [Alternate source](alternate-sources.json)

## Observation rules

The matched protocol targets τ = 10,000. It disables the saturation-and-stable-IPR stop and retains the original stop at three times the recorded 90% crossing. Each curve ends at its real save. An empty threshold means no crossing was observed within that specific saved window. The peak in the table comes from post-update observations. The CSV includes training and held-out 25%, 50%, 75%, and 90% milestones and vector-score loss. Direct comparisons also use the common time window ending at the earliest saved endpoint in this release.

The original stability guard stopped the following runs before the planned cutoff. A measurement patch saves its restored weights at that same condition. [Endpoint-only patch](stability-endpoint.patch)

| Modulus | γ | Stable saved τ |
| --- | --- | --- |
| 5 | 10 | 2,025.18 |

The new runs use the same trainer and adaptive checks as the earlier midrange experiments, with nominal initial step η = 0.4/γ and maximum step η = 0.4. A rollback to initialization can reduce the first retained step size. The manifest records the nominal and retained values. Verification reconstructed the splits and recomputed initialization, the first retained update, and final metrics from the new histories and weights. The historical modulo-59 endpoint was checked against its original weights. [Pinned trainer](https://github.com/michellejdong/from-mean-field-neural-networks-to-LLMs/blob/f4e21423e8a34a568fe1ba271cfdcabc44c2cb46/scripts/run_grokking_long.py)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_grokking_long.py --p 6 --frac 0.4 --gamma 10 --N 512 --seed 0 --wd 0 \
  --tau_max 10000 --no_stop --stop_factor 3 --save_every_s 120 --outdir /tmp/gamma10-clock
```
