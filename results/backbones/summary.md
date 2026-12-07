# Backbone comparison results (criteria in the original method README §13)

The decoder is the posterior mean. T minimizes the 3-seed mean error on the buffer over {0.5, 0.7, 1.0, 1.4, 2.0}. Validation uses the same T. Errors in metres average 3 seeds. Shift averages 5 synthetic shifts.

| Model | T | Clean | Shift | (Clean+shift)/2 | Scaled CPU (s) | Decision |
|---|---|---|---|---|---|---|
| f | 0.7 | 31.11 | 33.98 | 32.54 | 313.2 | Reference (lead's recomputation at T = 0.7 gives 31.11 / 33.98) |
| dinov2s | 0.7 | 29.99 | 31.48 | 30.73 | 328.4 | Fail |
| effv2s | 0.7 | 34.21 | 38.03 | 36.12 | 299.1 | Fail |

## Selection criteria

- dinov2s fails the clean cutoff (29.99 ≤ 29.11), passes shift (31.48 ≤ 31.98), passes CPU (328.4 s ≤ 420 s) and passes the equivalence gate. Overall fail.
- effv2s fails the clean cutoff (34.21 ≤ 29.11) and shift cutoff (38.03 ≤ 31.98). It passes CPU (299.1 s ≤ 420 s). Overall fail.
- The equivalence gate passed (`equivalence.txt`). Both arms finished all 3 seeds.
- Both arms failed the thresholds. The single-member submission stayed in place at this stage.
- The CPU estimates came from a 12-vCPU L4 VM (`cpu_estimate.txt`), whereas the reference ran on 2 vCPUs (39.0 s + 274.2 s). At about 17:27 UTC, the lead specified a 2-core retest (`taskset -c 0,1`) for any arm that met the accuracy thresholds. Both arms failed the accuracy thresholds, so neither advanced to the retest or stage 3. The 12-vCPU results are retained for reference.

## Additional comparisons

Paired bootstrap differences (arm minus f, negative favors the arm) use 2,000 resamples over 15 validation cells.

| Comparison | Δclean [95% CI] | Δshift [95% CI] |
|---|---|---|
| dinov2s − f | -1.12 [-3.38, +0.76] | -2.50 [-5.30, -0.17] |
| effv2s − f | +3.10 [+1.23, +5.46] | +4.05 [+1.76, +7.14] |

For each seed, pair f with the comparison arm, average the two posteriors with a common T selected on the buffer, and decode the mean. The table averages over 3 seed pairs.

| Model | T | Clean | Shift |
|---|---|---|---|
| f + dinov2s | 0.7 | 28.65 | 30.70 |
| f + effv2s | 0.5 | 30.75 | 33.72 |

## Per-seed results at the selected T

| Model | Seed | Clean | Shift |
|---|---|---|---|
| f | 42 | 31.40 | 34.91 |
| f | 1 | 31.45 | 34.00 |
| f | 2 | 30.47 | 33.01 |
| dinov2s | 42 | 31.73 | 33.61 |
| dinov2s | 1 | 29.38 | 30.57 |
| dinov2s | 2 | 28.85 | 30.25 |
| effv2s | 42 | 33.22 | 36.96 |
| effv2s | 1 | 35.08 | 38.34 |
| effv2s | 2 | 34.33 | 38.78 |

## Temperature sweep on the buffer (3-seed mean, m)

| Model | 0.5 | 0.7 | 1.0 | 1.4 | 2.0 |
|---|---|---|---|---|---|
| f | 21.61 | 21.43 | 21.83 | 24.57 | 32.98 |
| dinov2s | 22.70 | 22.60 | 22.76 | 24.31 | 32.74 |
| effv2s | 26.33 | 26.13 | 26.61 | 28.88 | 34.72 |
| f + dinov2s | 20.77 | 20.76 | 21.19 | 23.54 | 32.23 |
| f + effv2s | 21.65 | 21.72 | 22.59 | 25.51 | 32.96 |

## Lead's independent recomputation (2026-12-05, about 17:55 UTC)

- Independent recomputation agreed with the table for f (31.11 / 33.98), dinov2s (29.99 / 31.48) and effv2s (34.21 / 38.03), all at T = 0.7.
- Both arms failed the prespecified criteria, so the submission remained the same at this stage.
- **Exploratory f + dinov2s two-model ensemble**
  - The 3 seed pairs averaged 28.65 / 30.70, with T = 0.7 selected on the buffer.
  - Differences relative to f use a paired bootstrap (15 validation cells, 2,000 resamples). Clean −2.45 m [−3.59, −1.37], shift −3.28 m [−4.72, −2.08]. Both intervals exclude 0.
  - Results by seed pair

    | Seed | f | f + dinov2s |
    | --- | --- | --- |
    | 42 | 31.50 / 35.02 | 29.82 / 32.42 |
    | 1 | 31.45 / 34.00 | 28.46 / 30.15 |
    | 2 | 30.92 / 33.54 | 27.71 / 29.54 |

  - The 3-seed same-architecture ensemble improves over the single model by about 0.7 m.
  - On L4 (12 vCPUs), the ratio of DINOv2 to ConvNeXt-T inference times is 1.055. Scaling this measurement gives about 600 s for both models across all 1,989 images on 2 cores, exceeding the group's conservative threshold. Scaling to the leaderboard's 120 images gives about 36 s.
