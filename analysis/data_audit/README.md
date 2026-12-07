# Photo and GPS label audit

The audit covered the team's 1,989 retained photos and an audit table of 2,602 raw photos. The team had already removed 605 iPhone 17 Pro images with coarse geotags and only five distinct recorded positions.

- `drop_list.csv` proposes removing 29 suspect GPS labels (15 train, 12 buffer and 2 validation). The audit recommendations were not applied to the reported runs.
- `review_list.csv` lists 32 labels more than 15 m from mapped walkways after excluding one overlapping entry from the removal list. Some locations may be unmapped plazas.
- The audit of the retained set flagged 18 phone-reported GPS errors above 30 m, eight stale fixes and three GPS jumps. It found zero dark, blurry or duplicate images.

## Reproduce the audit

```bash
python3 make_clean_lists.py <repo>/dataset/metadata.csv <walkway-samples-coverage.npz> <output-dir>
```

The script flags large reported horizontal errors, repeated fixes far apart in time on the same phone, and jumps where the neighboring fixes agree. The walkway review uses the mapped walkway samples from `coverage.npz`, an external input.

The coverage comparison grouped validation photos by nearby training-photo density. Mean error was higher in the sparsely covered groups. See [RESULTS.md](../../docs/RESULTS.md) for the counts and errors.
