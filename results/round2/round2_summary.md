# Round 2 results: multiple seeds, calibration, ensembles, ablations and model selection

Errors in metres use epoch-16 EMA weights on validation (351 images) and 5 synthetic shifts. The ± values are sample standard deviations across seeds 42, 1 and 2.
The main setting uses the converged top-64 geometric median for posterior models (individual tolerance 1e-3 m, ≤500 iterations, half-mass rule), with T = 1. Regression models use direct output.

## 1. Group means over 3 seeds

| Group | Configuration | Clean val | Mean of 5 shifts | Calibrated clean | Calibrated shift | Calibrated T (42/1/2) | Decoder (42/1/2) |
|---|---|---|---|---|---|---|---|
| b | ResNet-18 regression (Euclidean metres) | 39.61 ± 1.53 | 52.88 ± 1.13 | — | — | — | — |
| b_snap | b output snapped to the nearest node | 39.97 ± 1.46 | 53.09 ± 1.03 | — | — | — | — |
| d | ResNet-18 ES posterior | 36.14 ± 1.60 | 49.05 ± 1.32 | 34.32 ± 1.29 | 46.92 ± 0.94 | 1.0 1.0 1.0 | mean mean mean |
| d_grid | ResNet-18 ES posterior over grid nodes only | 35.11 ± 1.47 | 49.47 ± 2.18 | 33.71 ± 0.98 | 47.86 ± 2.07 | 1.0 1.0 1.0 | mean mean mean |
| e | ConvNeXt-T ES posterior with light augmentation | 32.01 ± 0.25 | 43.09 ± 0.84 | 31.28 ± 0.56 | 42.88 ± 0.77 | 1.4 0.7 1.4 | gm mean gm |
| f | ConvNeXt-T ES posterior with strong augmentation | 32.77 ± 0.89 | 35.79 ± 1.19 | 31.12 ± 0.56 | 34.07 ± 1.01 | 1.0 1.0 0.7 | mean mean mean |

Alternative posterior decoders at T = 1, with means over 3 seeds (clean / shift).

| Group | 50-iteration geometric median | Converged geometric median | Mean | Argmax |
|---|---|---|---|---|
| d | 36.13 / 49.04 | 36.14 / 49.05 | 34.32 / 46.92 | 37.73 / 52.39 |
| d_grid | 35.10 / 49.46 | 35.11 / 49.47 | 33.71 / 47.86 | 37.97 / 52.41 |
| e | 32.01 / 43.08 | 32.01 / 43.09 | 31.18 / 44.51 | 34.14 / 46.78 |
| f | 32.76 / 35.78 | 32.77 / 35.79 | 31.14 / 34.10 | 33.92 / 37.43 |

Per-shift errors in the main setting, averaged over 3 seeds.

| Group | night | dusk | fog | blur_jpeg | overcast |
|---|---|---|---|---|---|
| b | 70.67 | 45.69 | 45.65 | 55.57 | 46.81 |
| b_snap | 70.76 | 46.01 | 46.03 | 55.72 | 46.95 |
| d | 76.01 | 38.16 | 40.93 | 48.01 | 42.15 |
| d_grid | 81.06 | 37.04 | 40.89 | 47.76 | 40.58 |
| e | 63.31 | 33.53 | 34.19 | 50.05 | 34.35 |
| f | 42.85 | 32.94 | 32.95 | 36.89 | 33.33 |

Seed-42 rerun compared with Round 1 using the same decoding (50-iteration geometric median for posterior groups and direct output for regression).

| Group | Round 1 clean | Rerun clean | Round 1 shift | Rerun shift |
|---|---|---|---|---|
| b | 40.05 | 40.89 | 52.89 | 52.66 |
| d | 34.98 | 34.36 | 44.27 | 47.58 |
| e | 31.13 | 32.03 | 41.58 | 42.94 |
| f | 32.67 | 33.46 | 36.10 | 36.90 |
| g | 34.80 | 34.17 | 39.08 | 39.44 |

## 2. Calibration on buffer.csv

For each posterior model, divide logits by T ∈ {0.5, 0.7, 1, 1.4, 2, 2.8, 4} and choose the T with the lowest mean error on the buffer under the converged geometric median.
At the selected T, compare geometric median and mean decoding on the buffer and choose the lower-error decoder. See `round2_calibration.csv` for the errors at each T.

| Group | Uncalibrated clean | Calibrated clean | Uncalibrated shift | Calibrated shift |
|---|---|---|---|---|
| d | 36.14 | 34.32 | 49.05 | 46.92 |
| d_grid | 35.11 | 33.71 | 49.47 | 47.86 |
| e | 32.01 | 31.28 | 43.09 | 42.88 |
| f | 32.77 | 31.12 | 35.79 | 34.07 |

## 3. Ensembles using averaged member posteriors and buffer-based selection

| Ensemble | T | Decoder | Clean val | Mean shift | Score | T = 1 geometric median (clean / shift) |
|---|---|---|---|---|---|---|
| ens3(e) | 1.0 | gm | 31.94 | 42.77 | 37.36 | 31.94 / 42.77 |
| ens3(f) | 0.5 | mean | 30.14 | 33.04 | 31.59 | 32.10 / 35.05 |
| ens6(e+f) | 0.5 | mean | 29.67 | 34.89 | 32.28 | 31.27 / 34.58 |

## 4. Attribution ablations (main setting, 3-seed means, paired differences bootstrapped over 15 cells)

| Comparison | Item | Difference (m) | 95% CI (15 cells) | 95% CI (25 blocks) |
|---|---|---|---|---|
| b_snap[direct] - b[direct] [clean] | attribution b-snap | +0.36 | [0.00, 0.90] | [-0.00, 0.82] |
| d_grid[gm] - d[gm] [clean] | attribution d_grid | -1.03 | [-2.44, 0.24] | [-2.33, 0.40] |
| b_snap[direct] - b[direct] [shift_avg] | attribution b-snap | +0.21 | [-0.07, 0.67] | [-0.05, 0.59] |
| d_grid[gm] - d[gm] [shift_avg] | attribution d_grid | +0.41 | [-1.94, 2.50] | [-1.30, 2.08] |

## 5. Re-evaluating the criteria with 3-seed mean differences

Group a was not rerun. C1 uses b as the comparison because b performed better than a in Round 1. The dataset grid has only 15 independent validation cells, so the intervals are approximate. Original thresholds are in method README §5.

| Setting | C1 (b − d) | C2 (d − e) | C3 (shift reduction / clean increase) |
|---|---|---|---|
| main (converged geometric median, T = 1) | 3.47 m, Pass | 4.13 m, Pass | 16.9% / +0.76 m, Pass |
| gm50 (round-1 decoder) | 3.49 m, Pass | 4.11 m, Pass | 16.9% / +0.74 m, Pass |
| calibrated (buffer T and decoder) | 5.29 m, Pass | 3.04 m, Pass | 20.6% / -0.16 m, Pass |

| Comparison | Difference (m) | 95% CI (15 cells) | 95% CI (25 blocks) |
|---|---|---|---|
| C1 main d[gm] - b[direct] [clean] | -3.47 | [-10.35, 2.29] | [-9.61, 1.86] |
| C2 main e[gm] - d[gm] [clean] | -4.13 | [-7.36, -2.31] | [-7.58, -1.17] |
| C3 clean main f[gm] - e[gm] [clean] | +0.76 | [-1.48, 2.79] | [-1.10, 2.51] |
| C3 shift main f[gm] - e[gm] [shift_avg] | -7.30 | [-11.88, -3.61] | [-10.77, -4.24] |
| C1 calibrated d[cal] - b[direct] [clean] | -5.29 | [-10.74, -0.79] | [-10.12, -1.21] |
| C2 calibrated e[cal] - d[cal] [clean] | -3.04 | [-6.11, -1.25] | [-6.08, -0.48] |
| C3 clean calibrated f[cal] - e[cal] [clean] | -0.16 | [-2.22, 2.23] | [-1.85, 1.72] |
| C3 shift calibrated f[cal] - e[cal] [shift_avg] | -8.82 | [-12.44, -5.65] | [-11.66, -6.23] |

## 6. C3 under different settings (f vs. e, pass at ≥10% shift reduction and ≤1.5 m clean increase)

| Run | Weights | Decoder | e clean | f clean | Clean increase | e shift | f shift | Shift reduction | C3 |
|---|---|---|---|---|---|---|---|---|---|
| round 2, 3 seeds | EMA | 50-iteration geometric median | 32.01 | 32.76 | +0.74 | 43.08 | 35.78 | 16.9% | Pass |
| round 2, 3 seeds | EMA | converged geometric median | 32.01 | 32.77 | +0.76 | 43.09 | 35.79 | 16.9% | Pass |
| round 2, 3 seeds | EMA | full-support geometric median | 32.01 | 32.71 | +0.70 | 44.53 | 35.64 | 20.0% | Pass |
| round 2, 3 seeds | EMA | Mean | 31.18 | 31.14 | -0.04 | 44.51 | 34.10 | 23.4% | Pass |
| round 2, 3 seeds | raw | 50-iteration geometric median | 32.03 | 32.54 | +0.51 | 43.08 | 35.66 | 17.2% | Pass |
| round 2, 3 seeds | raw | converged geometric median | 32.03 | 32.55 | +0.52 | 43.08 | 35.67 | 17.2% | Pass |
| round 2, 3 seeds | raw | full-support geometric median | 31.96 | 32.49 | +0.52 | 44.50 | 35.49 | 20.2% | Pass |
| round 2, 3 seeds | raw | Mean | 31.10 | 31.06 | -0.04 | 44.47 | 33.98 | 23.6% | Pass |
| round 1, seed 42 | EMA | 50-iteration geometric median | 31.13 | 32.67 | +1.53 | 41.58 | 36.10 | 13.2% | Fail |
| round 1, seed 42 | EMA | converged geometric median | 31.15 | 32.67 | +1.52 | 41.58 | 36.11 | 13.2% | Fail |
| round 1, seed 42 | EMA | full-support geometric median | 31.47 | 32.85 | +1.38 | 43.51 | 36.00 | 17.3% | Pass |
| round 1, seed 42 | EMA | Mean | 30.64 | 31.12 | +0.48 | 43.93 | 34.58 | 21.3% | Pass |
| round 1, seed 42 | raw | 50-iteration geometric median | 31.40 | 32.50 | +1.10 | 41.72 | 35.98 | 13.8% | Pass |
| round 1, seed 42 | raw | Mean | 30.73 | 31.01 | +0.28 | 43.99 | 34.41 | 21.8% | Pass |

## 7. Final selection for Round 2 (original method README §10.4)

CPU estimate for 1,989 images on the VM with 2 threads. Reading and preprocessing 35.3 s, forward pass per member 146.1 s, load per member 0.1 s and decoding 0.1 s. Limit 300 s.

| Candidate | Number of models | T | Decoder | Clean val | Mean shift | Score | CPU estimate (s) | Feasible | Selected |
|---|---|---|---|---|---|---|---|---|---|
| e(42) | 1 | 1.4 | gm | 31.62 | 42.56 | 37.09 | 182 | Yes |  |
| f(42) | 1 | 1.0 | mean | 31.50 | 35.02 | 33.26 | 182 | Yes | Yes |
| ens3(e) (reduced to 1 member by the CPU constraint) | 1 | 1.4 | gm | 31.62 | 42.56 | 37.09 | 182 | Yes |  |
| ens3(f) (reduced to 1 member by the CPU constraint) | 1 | 1.0 | mean | 31.50 | 35.02 | 33.26 | 182 | Yes |  |
| ens6(e+f) (reduced to 1 member by the CPU constraint) | 1 | 1.4 | gm | 31.62 | 42.56 | 37.09 | 182 | Yes |  |
