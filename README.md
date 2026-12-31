# 3D Geometry Take-home · Wall Scan-vs-Model Diff

Compares a 3D construction-site scan (`scan.ply`) against a wall model (`model.json`) and outputs the minimal set of edits (`move_wall`, `delete_wall`, `add_wall`) plus `insufficient_evidence` flags.

## Setup

Requires Python 3.11+ (CPU only, no network access at runtime):

```sh
python -m pip install -r requirements.txt
```

## Run

Single case:

```sh
python run.py --scan practice/case_01/scan.ply --model practice/case_01/model.json --out results/case_01/edits.json
python score.py --case practice/case_01 --edits results/case_01/edits.json
```

All five practice cases (PowerShell):

```powershell
foreach ($c in 'case_01','case_02','case_03','case_04','case_05') {
    python run.py --scan "practice\$c\scan.ply" --model "practice\$c\model.json" --out "results\$c\edits.json"
}
python score.py --cases practice --results results
```

All five practice cases (Linux/macOS bash):

```sh
for c in case_01 case_02 case_03 case_04 case_05; do
    python run.py --scan "practice/$c/scan.ply" --model "practice/$c/model.json" --out "results/$c/edits.json"
done
python score.py --cases practice --results results
```

Ablation (disable per-room drift compensation):

```sh
for c in case_01 case_02 case_03 case_04 case_05; do
    python run.py --no-drift --scan "practice/$c/scan.ply" --model "practice/$c/model.json" --out "results_nodrift/$c/edits.json"
done
python score.py --cases practice --results results_nodrift
```

## Practice Results (01–05 pooled)

| Variant | Precision | Recall | F0.5 | Insufficient F1 | Geometry / 18 | Brier | Total / 20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference (`brief.md`) | 0.91 | 0.40 | 0.72 | 0.93 | 13.88 | 0.108 | 14.7 |
| `run.py --no-drift` | 0.91 | 0.80 | 0.88 | 1.00 | 16.39 | 0.072 | 17.7 |
| `run.py` (full) | 0.95 | 0.84 | 0.93 | 1.00 | **17.01** | 0.039 | **18.6** |

See [report.md](report.md) and `figures/` for the decision rule, controlled drift ablation, failure diagnostics, and synthetic stress tests (`4.0 m` ceiling, `+37°` rotation, mirror copy, and wall tilt limits).

## Approach Summary

1. **Adaptive height slicing**: Estimate floor and ceiling Z from horizontal surface points (`|nz| > 0.85`), generalizing across ceiling heights up to 4+ m.
2. **Face peak extraction & double-wall deduplication**: For each wall, project vertical normal-aligned points (`|nz| < 0.25`, `|n_pt · n_wall| >= 0.88`) to signed centreline offset on `+n` and `-n` faces separately, extract distinct local peaks, and drop weaker duplicate surfaces 50–115 mm apart.
3. **Per-room 2D drift compensation**: Rasterize model walls into connected room regions, fit a robust Huber IRLS 2D translation `t_r` per room from near-zero wall faces (with consensus fallback for underconstrained rooms), and subtract `n_wall · t_r` from observed offsets.
4. **Priority decision rule**:
   - Skip walls shorter than `0.80 m` and `"anchor": true` walls.
   - Check offset `0` first (`|c_corr| <= 85 mm`, `cov >= 0.45`, `z_frac >= 0.50`) → **keep**.
   - Check shifted peak (`85–390 mm`, two-sided consistent or strong single-sided) → **`move_wall`**.
   - Check floor/ceiling continuity (`fc_under >= 0.65`, `fc_pos >= 0.65`, `fc_neg >= 0.65`, low wall coverage) → **`delete_wall`**.
   - Check absent wall and absent floor/ceiling (`cov0 <= 0.10`, all `fc < 0.25`) → **`insufficient_evidence`**.
5. **Missing wall extraction**: Mask out points explained by kept/anchor/moved/short walls, then iteratively extract unexplained vertical planar segments with 2-pass 2D PCA/SVD line refitting, vertical-span and height-distribution filtering (rejecting low furniture and header strips above openings), physical floor/ceiling separation filtering (rejecting interior clutter where floor/ceiling continues uninterrupted under and on both sides), and opposite-face pairing into centrelines (`0.10 m` default thickness if single-sided).
