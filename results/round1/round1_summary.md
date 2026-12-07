# Round 1 screening results (2026-12-05)

- Models use epoch-16 EMA weights, seed 42 and 16 fixed epochs.
- Evaluation uses 351 validation images and 5 fixed synthetic shifts. The posterior rows use geometric-median decoding and the regression rows use raw predictions.
- On the A100-SXM4-40GB, all 7 groups plus f+R took 7.5 min.
- Original outputs in `results/vm_full/` include per-image predictions (`pred_*.csv`), posteriors (`post_*.npz`), JSON summaries (`results_*.json`) and `full.log`.
- Independent recomputation of Haversine errors, group means, criterion margins and bootstrap intervals agreed with the VM output. Recomputing the geometric median from saved posteriors differed from stored predictions by a median of 0.000 m and at most 0.5 m due to float16 rounding.

## 1. Main results in metres, using geometric-median decoding for posterior groups

| Group | Configuration | Clean mean | Median | P90 | ≤25 m | East–west / north–south slope | Night | Dusk | Fog | Blur + JPEG | Overcast | Mean of 5 shifts | Train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a | ResNet-18 regression (team loss) | **40.8** | 33.0 | 86.1 | 40% | 0.49/0.62 | 74.2 | 47.5 | 44.7 | 56.8 | 50.0 | **54.6** | 32 |
| b | ResNet-18 regression (Euclidean metres) | **40.1** | 31.8 | 85.6 | 38% | 0.49/0.64 | 70.3 | 46.3 | 45.3 | 56.2 | 46.3 | **52.9** | 30 |
| c | ResNet-18 CE posterior | **37.1** | 24.9 | 69.4 | 50% | 0.64/0.84 | 61.8 | 37.3 | 44.2 | 53.5 | 42.7 | **47.9** | 32 |
| d | ResNet-18 ES posterior | **35.0** | 26.1 | 60.1 | 46% | 0.67/0.87 | 62.3 | 35.7 | 37.3 | 46.5 | 39.5 | **44.3** | 31 |
| e | ConvNeXt-T ES posterior with light augmentation | **31.1** | 24.2 | 57.3 | 52% | 0.75/0.92 | 59.7 | 31.7 | 32.7 | 51.5 | 32.4 | **41.6** | 81 |
| f | ConvNeXt-T ES posterior with strong augmentation | **32.7** | 25.4 | 63.0 | 49% | 0.72/0.92 | 45.5 | 32.3 | 32.5 | 37.1 | 33.0 | **36.1** | 79 |
| fR | f + kNN (k=10，τ=0.1，1:1) | **34.8** | 26.2 | 63.4 | 47% | 0.69/0.89 | 47.8 | 34.5 | 35.2 | 37.4 | 35.6 | **38.1** | — |
| g | ConvNeXt-T regression (Euclidean metres), strong augmentation | **34.8** | 28.4 | 64.9 | 42% | 0.57/0.79 | 49.0 | 35.0 | 34.8 | 40.7 | 35.9 | **39.1** | 79 |

## 2. Posterior groups, decoders and reported GPS error

| Group | Clean GM / mean / argmax (m) | Shift GM / mean / argmax (m) | Top-64 posterior mass (clean median) | Spearman (reported GPS accuracy vs. clean error) |
|---|---|---|---|---|
| c | 37.1 / 36.8 / 37.9 | 47.9 / 46.7 / 50.0 | 0.68 | 0.462 |
| d | 35.0 / 33.0 / 38.0 | 44.3 / 43.3 / 49.5 | 1.00 | 0.382 |
| e | 31.1 / 30.6 / 34.0 | 41.6 / 43.9 / 45.4 | 0.96 | 0.364 |
| f | 32.7 / 31.1 / 35.5 | 36.1 / 34.6 / 38.5 | 0.97 | 0.415 |
| fR | 34.8 / 33.0 / 36.3 | 38.1 / 36.3 / 39.8 | — | 0.359 |

## 3. EMA, raw weights and validation-based epoch selection for the 38.8 m comparison

| Group | Epoch-16 EMA (primary) | Epoch-16 raw | Best validation raw (epoch) | Best validation EMA (epoch) |
|---|---|---|---|---|
| a | 40.8 | 40.7 | 39.8 (7) | 40.5 (10) |
| b | 40.1 | 39.9 | 39.0 (10) | 39.8 (12) |
| c | 37.1 | 37.1 | 36.4 (15) | 37.1 (16) |
| d | 35.0 | 35.0 | 34.7 (11) | 35.0 (16) |
| e | 31.1 | 31.4 | 30.6 (8) | 30.7 (13) |
| f | 32.7 | 32.5 | 32.4 (15) | 32.7 (16) |
| g | 34.8 | 34.5 | 34.5 (15) | 34.8 (16) |

## 4. Paired bootstrap (first model minus second, 2,000 resamples)

- Primary intervals use the prespecified 20 m code grid anchored at LAT0/LON0. Validation occupies 25 blocks.
- Sensitivity intervals use the dataset's 20 m grid (`group_id`). Validation occupies 15 cells containing 1–80 images each. The grids have different alignments.

| Comparison | Mean difference | 95% CI (25 blocks, primary) | 95% CI (15 blocks, sensitivity) |
|---|---|---|---|
| d - a [clean] | -5.85 | [-13.03, 0.12] | [-13.93, 0.10] |
| d - b [clean] | -5.08 | [-11.71, 0.23] | [-12.75, 0.40] |
| e - d [clean] | -3.84 | [-7.54, -0.57] | [-6.81, -1.08] |
| f - e [clean] | 1.53 | [0.31, 2.69] | [-0.01, 2.66] |
| f - e [shift_avg] | -5.47 | [-9.46, -2.13] | [-10.64, -1.73] |
| f - g [clean] | -2.14 | [-7.91, 2.40] | [-8.46, 2.53] |
| f - g [shift_avg] | -2.98 | [-8.59, 1.43] | [-9.57, 1.76] |
| fR - f [clean] | 2.15 | [-0.26, 5.45] | [-0.17, 6.23] |
| fR - f [shift_avg] | 2.00 | [0.02, 4.76] | [-0.08, 5.63] |

## 5. Prespecified decisions (original README §5), based on point estimates

- **C1. Posterior head vs. regression — pass**
  - The selected posterior group was d (ES). The better regression group was b.
  - Margin = 40.05 − 34.98 = 5.08 m, ≥3 m.
  - Bootstrap intervals for d − b and d − a are [-11.71, 0.23] and [-13.03, 0.12]; both upper bounds are slightly above 0. On the 15-cell grid, they are [-12.75, 0.40] and [-13.93, 0.10].
  - The point estimate meets the cutoff. Both 95% intervals include 0.
- **C2. Backbone swap (e vs. d, both with ES head) — pass**
  - Margin = 34.98 − 31.13 = 3.84 m, ≥3 m.
  - Bootstrap interval for e − d is [-7.54, -0.57], or [-6.81, -1.08] with 15 cells. Both exclude 0.
- **C3. Strong augmentation (f vs. e) — fail**
  - Mean shift error fell from 41.58 to 36.10 m, a 13.2% reduction meeting the ≥10% threshold.
    The bootstrap interval for f − e on shift is [-9.46, -2.13], or [-10.64, -1.73] with 15 cells.
  - Clean validation error rose from 31.13 to 32.67 m, a 1.535 m increase exceeding the 1.5 m limit by 0.035 m.
    The bootstrap interval for f − e on clean is [0.31, 2.69], or [-0.01, 2.66] with 15 cells.
  - The clean-error cutoff determines the fail decision.

## 6. Other observations

- **The posterior head reduces shrinkage toward the centre.** East–west and north–south slopes progress from a 0.49/0.62 to d 0.67/0.87 to e 0.75/0.92. P90 goes from 86.1 to 60.1 and then 57.3 m.
- **ES outperforms CE.** Geometric-median errors were 35.0 vs. 37.1 m. Groups e and f use the ES head.
- **Posterior means score better on clean validation.** Mean decoding lowers error by 0.3–2.0 m in all 5 posterior groups.
  - Mean decoding is also better on aggregate shift except for e. Its posterior is diffuse on night images, with only 0.29 of the mass in the top 64 nodes, and geometric-median decoding performs better there.
  - The top 64 nodes contain 0.96–1.00 of the ES posterior mass on clean images. The full-support geometric median gives the same result.
  - The empirical results suggest imperfect posterior calibration. The geometric median's Bayes optimality assumes a calibrated posterior.
- **The f+R kNN mixture worsens error.** The f+R − f difference is 2.15 m [-0.26, 5.45] on clean and 2.00 m [0.02, 4.76] on shift.
- **g vs. f, with the same backbone and strong augmentation.** f has 2.14 m lower clean error and 2.98 m lower shift error. Both intervals include 0.
- **Baseline reproduction.** Model a has 39.8 m error at its best validation epoch (7). The teammate's model reported 38.8 m (epoch 5), about 1 m lower.
- **EMA.** Epoch-16 EMA and raw weights differ by ≤0.3 m. The best validation epoch can improve results by up to about 1 m.
- Limitations
  - One seed.
  - Validation contains only 15 independent dataset cells, producing wide intervals between groups.
  - The synthetic shift parameters fall inside the strong-augmentation range, so f's advantage on the shifted set is optimistic.
