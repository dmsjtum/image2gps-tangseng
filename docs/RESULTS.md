# Image2GPS results and sources

Paths beginning with `method_1205/`, `data_audit_1205/`, `cross_date_check_1204/` or `video_deck_1205/` refer to the original project records. Release-relative paths are linked where available. Reported values retain their original precision in the tables below.

## Data collection, cleaning and split

| Item | Value | Source |
| --- | --- | --- |
| Raw collection | 2,602 photos | `video_deck_1205/VIDEO_SCRIPT.md`, slide 5, line 25 |
| Batch removed | 605 iPhone 17 Pro photos, with Precise Location off, GPS off by about 3.8 km and only 5 distinct coordinates | `data_audit_1205/README.md`, line 16. The video script describes the setting as the likely cause |
| Other removals | 7 exact duplicates and 1 photo with missing GPS | `video_deck_1205/VIDEO_SCRIPT.md`, slide 5, line 25 |
| Retained photos | 1,989 | `video_deck_1205/VIDEO_SCRIPT.md`, slides 4–5, lines 21 and 25 |
| Retained photos on Oct 29 | 1,192 | `cross_date_check_1204/README.md`, line 15, and `video_deck_1205/figures/F2_coverage.png`, legend |
| Retained photos on Nov 28 | 268 | `cross_date_check_1204/README.md`, line 16, and `video_deck_1205/figures/F2_coverage.png`, legend |
| Retained photos on Dec 4 | 529 | `video_deck_1205/figures/F2_coverage.png`, legend |
| Spatial holdout | 20 m cells. Train 1,303, validation 351, buffer 335 | `video_deck_1205/DECK_SPEC.md`, slide 4, lines 49–50 |
| Buffer | A photo within 30 s or 5 m of any validation photo stays out of training | `video_deck_1205/DECK_SPEC.md`, line 50, and `video_deck_1205/VIDEO_SCRIPT.md`, line 25 |
| Phone-reported GPS accuracy | Median 12.6 m | `video_deck_1205/VIDEO_SCRIPT.md`, slide 14, line 65 |
| Suspect GPS labels | 29 total. 18 with reported accuracy > 30 m, 8 stale fixes, 3 GPS jumps | `data_audit_1205/README.md`, lines 7 and 17–19 |
| Walkway review list | 32 photos > 15 m from a mapped walkway. The audit initially counted 33, with 1 already on the proposed removal list | `data_audit_1205/README.md`, lines 8 and 21 |
| Visual-quality audit | 0 dark, blurry or duplicate photos among the retained photos | `data_audit_1205/README.md`, line 22 |
| Treatment of suspect labels | The 29 audit recommendations were not applied to the training data | `data_audit_1205/README.md`, lines 3, 7 and 51, and `method_1205/README.md` §15, lines 712–714 (refit on the retained data) |

## Model and loss

- Walkway points (OSM walkway and grid points; nodes in the code) total **1,172** on the training split and **1,375** on the full data. Source `method_1205/README.md` §1, lines 20–22.
- Energy score **ES(P, y) = E‖X − y‖ − ½ E‖X − X′‖**, where X and X′ are independent draws from the predicted distribution P. Sources `method_1205/README.md` §1, lines 23–27, and `video_deck_1205/DECK_SPEC.md`, slide 5, line 58.

## Results ladder

Errors in metres on the 20 m spatial holdout. Learned configurations average 3 seeds (or 3 same-seed pairs for the ensemble). Shift is the mean over 5 synthetic versions of the validation photos (night, dusk, fog, blur + JPEG, overcast); Clean uses the photos as taken. Sources for the protocol `video_deck_1205/DECK_SPEC.md`, slide 7, lines 65–76, and `method_1205/results/round2/round2_summary.md`, lines 3–4.

| Configuration | Clean | Shift | Source |
| --- | ---: | ---: | --- |
| Predict campus centre | 85.7 | 85.7 | `video_deck_1205/DECK_SPEC.md`, line 69 |
| Regression, ResNet-18 | 39.6 | 52.9 | `method_1205/results/round2/round2_summary.md` §1, line 10 |
| Walkway-point classifier, ResNet-18 | 36.1 | 49.1 | `method_1205/results/round2/round2_groups.csv`, line 4 (unrounded), and `video_deck_1205/DECK_SPEC.md`, line 71 |
| + ConvNeXt-T | 32.0 | 43.1 | `method_1205/results/round2/round2_summary.md` §1, line 14 |
| + strong augmentation | 32.8 | 35.8 | `method_1205/results/round2/round2_summary.md` §1, line 15 |
| + weighted-mean decoding | 31.1 | 34.1 | `method_1205/results/round2/round2_summary.md` §1, lines 17–24 |
| + DINOv2 ensemble (final) | 28.65 | 30.70 | `method_1205/results/backbone_1205/summary.md`, lines 28–32 and 63–65 |

- Rows 3–5 use top-64 geometric-median decoding. Source `method_1205/results/round2/round2_summary.md`, lines 3–4 and 8–15.
- The weighted-mean (probability-weighted mean) decoding row uses T = 1. Using the common T = 0.7 selected on the buffer gives 31.11 m clean and 33.98 m under shift. Sources `method_1205/results/round2/round2_summary.md` §1, lines 17–24, and `method_1205/results/backbone_1205/summary.md`, lines 3–7 and 49–56.
- Under the synthetic night shift, errors were 63.3 m with light augmentation and 42.9 m with strong augmentation. Source `method_1205/results/round2/round2_summary.md` §1, lines 26–35 (63.31 and 42.85 m as printed).

## Backbone comparison

Probability-weighted mean decoding, T = 0.7 (chosen on the buffer), mean over 3 seeds or 3 paired seeds. Errors in metres. Source `method_1205/results/backbone_1205/summary.md`, lines 3–9 and 28–32.

| Backbone | Clean | Shift | Source line in the backbone summary |
| --- | ---: | ---: | ---: |
| ConvNeXt-T | 31.11 | 33.98 | 7 |
| EfficientNetV2-S | 34.21 | 38.03 | 9 |
| DINOv2 ViT-S/14 | 29.99 | 31.48 | 8 |
| ConvNeXt-T + DINOv2 | 28.65 | 30.70 | 32, 64 |

| Comparison | Clean difference [95% CI] (m) | Shift difference [95% CI] (m) | Source |
| --- | ---: | ---: | --- |
| Ensemble minus ConvNeXt-T | −2.45 [−3.59, −1.37] | −3.28 [−4.72, −2.08] | `method_1205/results/backbone_1205/summary.md`, line 65 |
| DINOv2 minus ConvNeXt-T | −1.12 [−3.38, +0.76] | −2.50 [−5.30, −0.17] | `method_1205/results/backbone_1205/summary.md`, lines 21–25 |

- Both comparisons use paired spatial bootstrap 95% intervals. Source `method_1205/results/backbone_1205/summary.md`, lines 21–25 and 65.
- The seed-42 pair gives 29.82 m clean and 32.42 m shift. Source `method_1205/results/backbone_1205/summary.md`, line 70.
- The same-architecture, three-seed ConvNeXt-T ensemble improves on the single model by about 0.7 m. Source `method_1205/results/backbone_1205/summary.md`, line 74.
- ViT feature comparison, verbatim from [equivalence.txt](../results/backbones/equivalence.txt) (`method_1205/results/backbone_1205/equivalence.txt`, lines 1–5):

```text
dinov2s equivalence gate: 8 val images (val224 rows 0-7), fp32, eval, CPU, torch 2.14.1+cu130
max |ours - hub| = 0.000e+00
max |submission model.py backbone - hub| = 0.000e+00
max |hub feature| = 9.386
threshold 0.0001: PASS
```

## Learning curve

- Each doubling of training photos was associated with 7.0 m lower clean error (95% CI 4.3–10.9 m) and 8.5 m lower shift error. Sources `method_1205/README.md` §12.1 and `method_1205/results/learning_curve_fit.json`, lines 10–15 and 24–29.
- These fits describe the retained subset runs. The 50% and 75% subsets use one seed each, and fixed epochs give larger subsets more optimization steps. Source `method_1205/README.md` §12.1.

## Coverage

| Training photos within 30 m | Validation photos | Mean error (m) | Source |
| --- | ---: | ---: | --- |
| < 10 | 41 | 68.4 | `data_audit_1205/README.md`, lines 43–45 |
| 10–39 | 84 | 36.8 | `data_audit_1205/README.md`, line 46 |
| ≥ 40 | 226 | 24.8 | `data_audit_1205/README.md`, line 47 |

- Spearman correlation between density and per-photo error: −0.62. Source `data_audit_1205/README.md`, line 49.
- Mean errors by phone-reported GPS accuracy: 34.6 m for accuracy < 10 m and 32.1 m for accuracy 10–20 m. Source `data_audit_1205/README.md`, line 40.
- Mean error in the Dec 4 collection area was 55.7 m and in the Oct 29 area was 27.0 m. Source `data_audit_1205/README.md`, line 49.

## Cross-date check

- The team ResNet-18 full-fine-tuning configuration used 5 epochs and 1 seed per experiment. Sources `cross_date_check_1204/README.md`, lines 7–12 and 25–27, and `cross_date_check_1204/results/training_config_A.json` and `training_config_B.json`, lines 2–9.
- Training on Oct 29 and testing on Nov 28 gives 37.8 m. Sources `cross_date_check_1204/README.md`, lines 14–16 and 31, and `cross_date_check_1204/results/metrics_A.json`, line 4.
- At matched locations, mean error was 50.6 m on the same day and 47.5 m on a different day, with difference CI [−12, +5] m (rounded from [−12.1, +4.7] m). Sources `cross_date_check_1204/README.md`, lines 18–23, 32–33 and 39–40, and `cross_date_check_1204/results/metrics_B.json`, lines 12 and 20.

## Final submission and reference runs

| Item | Value | Source |
| --- | --- | --- |
| ConvNeXt-T member | Configuration f, seed 42, refit on all 1,989 photos and reused from the earlier package | `method_1205/README.md` §11, lines 418–421, and §15, line 713. `method_1205/results/ensemble_1206/submission_info.json`, lines 2–6, 12 and 19–24 |
| DINOv2 ViT-S/14 member | Seed 42, refit on all 1,989 photos with 1,375 walkway points | `method_1205/README.md` §15, line 714. `method_1205/results/ensemble_1206/submission_info.json`, lines 7–13 and 21 |
| Ensemble | Equal-weight mean of each member's softmax(z / 0.7), followed by probability-weighted mean decoding | `method_1205/README.md` §15, line 715. `method_1205/submission_ensemble/model.py`, lines 125–134 |
| Checkpoint | `model.pt`, 206,389,963 B | `method_1205/results/ensemble_1206/submission_info.json`, line 16, and `PACKAGE_VERIFIED.txt`, line 1 in the same directory |
| Package tests | T1–T4 passed under the historical test criteria | `method_1205/results/ensemble_1206/tests.txt`, lines 1–6 |
| Ensemble CPU runtime | 2 cores, 1,989 photos in 644 s. Linear scaling gives about 39 s for 120 photos | `method_1205/results/ensemble_1206/tests.txt`, lines 5–6 (644.3 s and 38.9 s). `method_1205/results/ensemble_1206/test_submission_vm.txt`, lines 10–20 |
| Leaderboard mean error | 26.05 m on 120 photos | Course leaderboard page (Hugging Face Space `cis5190-fall26/IMG2GPS`), read 2026-12-07 |
| Leaderboard submission date | 2026-12-06 | Course leaderboard page (Hugging Face Space `cis5190-fall26/IMG2GPS`), read 2026-12-07 |
| Leaderboard CPU total | 7.68 s | Course leaderboard page (Hugging Face Space `cis5190-fall26/IMG2GPS`), read 2026-12-07 |
| Leaderboard CPU per image | 63.98 ms/photo | Course leaderboard page (Hugging Face Space `cis5190-fall26/IMG2GPS`), read 2026-12-07 |
| Leaderboard baseline | 63.41 m | Course leaderboard page (Hugging Face Space `cis5190-fall26/IMG2GPS`), read 2026-12-07 |
| Leaderboard rank | 12 / 29 as of 2026-12-07 | Course leaderboard page (Hugging Face Space `cis5190-fall26/IMG2GPS`), read 2026-12-07 |
| Single-model course contract test | f, seed 42, 1,989 photos in 313 s on a 2-vCPU VM | `method_1205/README.md` §11, lines 416–428, and `method_1205/results/round2/final/test_submission_vm.txt`, lines 2–3 and 10–13 (313.2 s) |
| Teammate's full-fine-tuned ResNet-18 | 38.8 m on validation (team repo, not checked here) | Reported secondhand in `method_1205/README.md`, line 4, and `method_1205/results/round1_summary.md`, line 88 |
| Course baseline on the team validation set | 91.9 m (team repo, not checked here) | Team repository README (`project_a/`), reported secondhand; not re-checked here |

## Report outline

1. **Data collection, cleaning and split**
   - Numbers — 2,602 raw, removals of 605 / 7 / 1, 1,989 retained, date counts 1,192 / 268 / 529, train / val / buffer 1,303 / 351 / 335, 20 m cells, 30 s or 5 m buffer, GPS median 12.6 m.
   - Figures — `figures/F2_coverage.png`, `figures/F3_split.png`, `figures/F4_cleaning.png`.
   - Results — `analysis/data_audit/drop_list.csv`, `analysis/data_audit/review_list.csv`.
2. **Model design, iterations and final model**
   - Pipelines — training and inference, step by step with code locations: [README: Training](../README.md#training) and [README: Inference](../README.md#inference).
   - Numbers — 1,172 / 1,375 walkway points, energy score, top-64 decoder ablation, T = 0.7, equal-weight ConvNeXt-T + DINOv2 ensemble, night 63.3 → 42.9 m.
   - Figures — `figures/F12_overview.png` (final two-backbone model, as on slide 6 of the video; solid arrows are inference, dashed boxes are training only), `figures/F12_architecture.png` (detailed version with a real validation photo; vector copy `figures/F12_architecture.pdf`; node = walkway point, posterior = predicted probability), `figures/F13_training_curves.png` (training loss and validation error by epoch), `figures/F6_shifts.png`, `figures/F7_results.png`, `figures/F10_backbones.png`. `figures/F5_method.png` shows the earlier single-model (ConvNeXt-T only) pipeline.
   - Results — `results/round1/round1_summary.md`, `results/round2/round2_summary.md`, `results/backbones/summary.md`, `results/backbones/equivalence.txt`, `results/ensemble/submission_info.json`.
3. **Evaluation and leaderboard model selection**
   - Numbers — 20 m holdout and five synthetic shifts, ensemble 28.65 / 30.70 m, paired bootstrap intervals, seed-42 pair 29.82 / 32.42 m, T1–T4, leaderboard 26.05 m vs 63.41 m, 7.68 s on 120 photos.
   - Figures — `figures/F7_results.png`, `figures/F10_backbones.png`, `figures/F11_demo_4.png`, `figures/F11_demo_181.png`, `figures/F11_demo_349.png`.
   - Results — `results/round2/final_choice.json` (earlier single-model selection), `results/backbones/summary.md`, `results/ensemble/tests.txt`, `results/ensemble/test_submission_vm.txt`, `results/ensemble/PACKAGE_VERIFIED.txt`.
4. **Exploratory components**
   - Numbers — 7.0 m and 8.5 m reduction per doubling, coverage bins and Spearman −0.62, 29 suspect labels and 32 walkway-review labels, cross-date 37.8 m and matched same-day / cross-day 50.6 / 47.5 m with CI [−12, +5] m.
   - Figures — `figures/F4_cleaning.png`, `figures/F8_learning_curve.png`, `figures/F9_coverage_error.png`.
   - Results — `results/learning_curve/learning_curve.csv`, `results/learning_curve/learning_curve_fit.json`, `analysis/data_audit/drop_list.csv`, `analysis/data_audit/review_list.csv`, `analysis/cross_date/results/metrics_A.json`, `analysis/cross_date/results/metrics_B.json`.
5. **Member contributions**
   - [team members and contributions]
6. **AI-use disclosure**
   - [AI tool names, how each was used, and which parts it was used for]
