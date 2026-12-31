# Practice pack

Cases 01–04 are adapted apartment scans. Case 05 is a synthetic floor with drift, partial duplicate surfaces and an unscanned room. Each folder contains `scan.ply`, `model.json` and `answer.json`. Read `../brief.md` for the task and submission format.

Run from the practice directory with Python 3.11 or newer. The scorer uses only the standard library.

```sh
python ../score.py --case case_01 --edits ../results/case_01/edits.json
python ../score.py --cases . --results ../results
```

- Put each prediction at `../results/case_XX/edits.json`. The score for all five cases uses pooled counts.
- The answer key lists insufficient-evidence IDs as strings. Your output should include a reason for each ID and confidence for each edit as shown in the brief.
- The answer key's `not_scored` list contains short or ambiguous elements. The scorer ignores moves, deletions and insufficient-evidence flags for those IDs.
- Some rooms were deliberately omitted. Consider what evidence could distinguish a missing wall from missing coverage.

## Data credit

The scans and models in cases 01–04 are adapted from [HoloLens 2 apartment dataset for Scan-to-BIM](https://zenodo.org/records/24345251), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We merged, rotated and subsampled the scans, removed some rooms, refitted the models to the scans, and added errors on purpose.

Case 05 was generated procedurally for this exercise. It contains no source scan points from the apartment dataset.

## Compact distribution

All five scans retain every point. The points are spatially sorted for compression. Coordinates and normal components are rounded to multiples of 1/8192 in the original units. The largest measured change in 3D position is under 0.106 mm. Point order carries no semantic labels. The PLY layout, wall models, answers and scorer are unchanged.
