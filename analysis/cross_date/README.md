# Cross-date evaluation

This experiment compared Oct 29 and Nov 28 photos using the team's ImageNet-initialized ResNet-18 full-fine-tuning configuration. Each experiment used five epochs and one seed (42), with the epoch fixed in advance.

- A trained on all 1,192 Oct 29 photos and averaged 37.8 m Haversine error across 268 Nov 28 photos.
- B matched locations across dates within 8 m on the same phone. It held the test locations at least 20 m away from the 853 training photos. Mean error was 50.6 m for 180 same-day photos and 47.5 m for 123 cross-day photos. The 95% spatial bootstrap interval for cross-day minus same-day mean error was [−12.1, +4.7] m.
- The comparison covered one pair of dates and one test phone.

## Files

- `scripts/make_xdate_splits.py` generates the manifests.
- `scripts/colab_wrapper.py` uses the team's `project_a` code to train and evaluate.
- `scripts/verify_xdate.py` recomputes metrics from the predictions.
- `results/` contains predictions, metrics, training logs and environment records.
- `splits/` contains the available manifests. Paths are relative to the team's `dataset/xdate_A/` and `dataset/xdate_B/`. The archived `xdate_A/train.csv` was cloud-only during release preparation.
