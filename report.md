# 3D Geometry Intern Take-home Report — Wall Scan-vs-Model Diff

**Author:** Rishit Saxena · **Repository:** `contineu_assignment` · **Pipeline:** `run.py` (Python, NumPy, SciPy; CPU-only, zero network access)

---

## 1. Decision Rule & Confidence Calibration

Given a floor point cloud with room-facing normals (`scan.ply`) and a wall model (`model.json`), we first estimate floor and ceiling elevations $(z_{\text{floor}}, z_{\text{ceil}})$ from horizontal points ($|n_z| > 0.85$), generalizing automatically to arbitrary ceiling heights (tested up to 4 m). Points are split into vertical wall candidates ($|n_z| < 0.25$, clipped by a height margin $\min(0.25\,\text{m},\,0.10 H)$) and floor/ceiling points ($|n_z| > 0.85$ within $0.14\,\text{m}$ of $z_{\text{floor}}$ or $z_{\text{ceil}}$).

### Signed Centreline Projection & Per-Room Drift
Each model wall of length $L$, thickness $t$, tangent $\mathbf{u}$, and left normal $\mathbf{n} = (-u_y, u_x)$ projects nearby vertical points (within $\pm 0.50\,\text{m}$, normal alignment $|\mathbf{n}_p \cdot \mathbf{n}| \ge 0.88$) separately by side $s \in \{+1,-1\}$ onto the implied centreline offset:
$$c_i = (\mathbf{p}_i - \mathbf{p}_{\text{start}})\cdot \mathbf{n} - s \cdot \frac{t}{2}$$
Local maxima of the smoothed 1 cm offset histogram are kept if they cover at least 15% of 5 cm along-wall bins and span at least $0.30 H$ vertically. Duplicate surfaces $50\text{–}115\,\text{mm}$ apart on the same side are deduplicated by keeping the peak with higher score $\text{cov} \cdot \ln(1 + \text{count})$.

Before classifying edits, we rasterize the model walls onto a $0.10\,\text{m}$ grid, label connected rooms, and fit a robust Huber IRLS 2D translation $\mathbf{t}_r \in \mathbb{R}^2$ per room from near-zero wall faces ($|c| \le 75\,\text{mm}$, $\text{cov} \ge 0.45$, $z_{\text{frac}} \ge 0.50$, anchor walls double-weighted). Each wall face offset is then corrected via:
$$c_{\text{corr}} = c_{\text{raw}} - \mathbf{n}\cdot \mathbf{t}_r$$
When a room has fewer than two non-parallel near-zero observations, it falls back to the median drift of constrained rooms only when at least two rooms agree within $25\,\text{mm}$.

### Priority Classification (units: metres)
Walls shorter than $0.80\,\text{m}$ and `"anchor": true` walls are never edited. Remaining walls are evaluated in strict priority order:
1. **Keep (check offset 0 first):** if any drift-corrected peak has $|c_{\text{corr}}| \le 0.085$, $\text{cov} \ge 0.45$, and $z_{\text{frac}} \ge 0.50$.
2. **`move_wall`:** two-sided consistent shifted peak ($0.085 \le |c_{\text{corr}}| \le 0.39$, $\text{cov} \ge 0.55$, $|c_+ - c_-| \le 0.055$), or a strong single-sided peak ($\text{cov} \ge 0.72$, $\text{count} \ge 100$) when $\text{cov}_0 \le 0.25$.
3. **`delete_wall`:** no peak above, $\text{cov}_0 \le 0.15$, and continuous floor/ceiling coverage $\ge 0.65$ under and on both sides of the wall.
4. **`insufficient_evidence`:** $\text{cov}_0 \le 0.10$ and floor/ceiling coverage $< 0.25$ under and on both sides.
5. **`add_wall`:** mask out points explained by kept, anchor, moved, and short model walls; iteratively extract residual vertical planes using orientation-histogram peak finding followed by **2-pass 2D PCA/SVD line refitting**. Merge opposite-facing faces $50\text{–}280\,\text{mm}$ apart into centrelines (default thickness $0.10\,\text{m}$ if single-sided). Reject interior clutter/wardrobes where floor/ceiling continues uninterrupted under **and** on both sides (`fc_under, fc_pos, fc_neg >= 0.55`).

### Confidence Assignment
Confidence values are clipped linear functions of geometric support:
- `move_wall`: $\text{clip}(0.72 + 0.14\,\text{cov} + 0.09\,\mathbb{I}_{\text{two-sided}},\,0.65,\,0.96)$
- `delete_wall`: $\text{clip}(0.65 + 0.25\,\min(\text{fc}_u,\text{fc}_+,\text{fc}_-) - 0.50\,\text{cov}_0,\,0.60,\,0.94)$
- `add_wall`: $\text{clip}(0.62 + 0.18\,\text{cov} + 0.12\,\mathbb{I}_{\text{two-sided}},\,0.55,\,0.93)$

---

## 2. Practice Results & Controlled Experiment

![Pooled Practice Benchmark](figures/benchmark_summary.png)

| Case | Submitted / Correct / True | Abst. Right / Said / True | Notes |
|---|---:|---:|---|
| `case_01` | 4 / 3 / 4 | 0 / 0 / 0 | `add_wall` endpoint IoU miss (FP + FN) |
| `case_02` | 5 / 5 / 5 | 3 / 3 / 3 | **100% exact** |
| `case_03` | 4 / 4 / 4 | 7 / 7 / 7 | **100% exact** |
| `case_04` | 8 / 8 / 8 | 2 / 2 / 2 | **100% exact** |
| `case_05` | 4 / 4 / 4 | 2 / 2 / 2 | **100% exact** |
| **Pooled (`run.py`)** | **25 / 24 / 25** | **14 / 14 / 14** | **Geometry 17.44 / 18 · Total 19.1 / 20** |

### Controlled Ablation: Drift Compensation (`--no-drift` vs. Full)
Changing only the drift-compensation step (all other code and thresholds identical):

| Variant | Precision | Recall | F0.5 | Abst. F1 | Geometry / 18 | Brier | Total / 20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference (`brief.md`) | 0.91 | 0.40 | 0.72 | 0.93 | 13.88 | 0.108 | 14.7 |
| `run.py --no-drift` | 0.92 | 0.92 | 0.92 | 1.00 | 16.88 | 0.066 | 18.2 |
| **`run.py` (full)** | **0.96** | **0.96** | **0.96** | **1.00** | **17.44** | **0.037** | **19.1** |

![case_05 drift ablation](figures/case05_drift_ablation.png)

**Exact prediction changed:** `case_05 w07` (true `move_wall` offset **`+0.180 m`**). The raw `+n` wall face sits at `+0.132 m` alongside a weaker duplicate surface at `+0.055 m` (80 mm away). Without drift compensation, `w07` is predicted at `+0.132 m` (**48 mm error > 40 mm tolerance → WRONG**). With per-room drift compensation ($\mathbf{n}\cdot \mathbf{t}_r \approx -0.047\,\text{m}$), `w07` shifts to **`+0.179 m`** (**1 mm error → CORRECT**).

---

## 3. Two Important Failures

![Failures diagnostics](figures/failures_diagnostics.png)

1. **`case_04 w13` (previously missed, now fixed via Bosché's tight Scan-vs-BIM window).**
   A single-sided full-height shifted wall exists at `−0.175 m` (`cov = 0.86`, `z_frac = 0.66`, `830` points). A lower hanging surface sits at `−0.077 m` (`z = 1.0–2.2 m`, `z_frac = 0.43`), spilling into the original `±65 mm` `cov0` band (`447` points, `cov0_max = 0.71 > 0.25`) and blocking the single-sided `move_wall` rule. Following Bosché et al. (2015) on tight Scan-vs-BIM tolerance windows, narrowing `cov0` to **`±40 mm`** (matching `MOVE_TOL` in `score.py`) dropped the spurious count from `447` to `4`, recovering **`move_wall w13`** with zero new false positives (**13/13 `move_wall`s exact**).

2. **`case_01 add_wall` — Projected IoU miss (predicted `[6.983, −0.072] → [6.876, −2.947]`, true `[6.957, −0.666] → [6.866, −3.356]`).**
   The detector recovered the right wall plane and orientation (`< 0.5°`), with midpoint error well under `100 mm`, but merged points extending `0.59 m` past the upper true endpoint (`y = −0.666` up to `−0.072`). That overshoot pushed the projected interval IoU just below `0.70`, causing **both** a false positive and a false negative in `score.py`.

---

## 4. Alternative Tried & Trade-off

**Histogram-only angle binning vs. 2-pass PCA/SVD line refitting for `add_wall`.**
The first prototype binned residual normals at $1^\circ$ resolution and kept the bin direction directly. On `case_02` and `case_04`, $6\text{–}10^\circ$ errors caused the $4.5\,\text{cm}$ perpendicular slice to clip the true wall into short tilted fragments and fail the $5^\circ$ `ADD_ANGLE` tolerance (initial score: `12.09 / 18`, 16 false positives). Adding iterative 2-pass PCA/SVD refitting locked line angles to `< 0.5°`, raised geometry to `15.76 / 18`, and adding the physical floor/ceiling separation filter eliminated the remaining interior-clutter false positives (`17.01 / 18`). Trade-off: iterative greedy removal slightly increases sensitivity to dense adjacent walls; a joint RANSAC/energy assignment over all planes would be cleaner if clutter dominates.

---

## 5. Generalisation & Synthetic Stress Tests

We ran controlled synthetic perturbations on `case_05` to probe unseen conditions:

| Synthetic perturbation | Edits | Abst. | Geometry / 18 | Outcome |
|---|---:|---:|---:|---|
| Baseline (`2.5 m` ceiling) | 4/4 | 2/2 | 18.00 | Exact |
| **`4.0 m` ceiling height** | 4/4 | 2/2 | **18.00** | Exact (adaptive Z slicing holds) |
| **`+37°` global rotation** | 4/4 | 2/2 | **18.00** | Exact (orientation invariant) |
| **`0.5°` / `1.0°` tilt on `w05` (8.18 m)** | 4/4 | 2/2 | **18.00** | Exact |
| **`2.0°` tilt on `w05` (8.18 m)** | 3/4 | 2/2 | 14.50 | Peak smears `±14 cm` → misclassified as `delete_wall` |
| **Mirror copy behind `w08`** | 4/5 | 2/2 | 15.67 | 1 false `add_wall` behind exterior wall |

**Most likely assumption to break on a new building/scanner:** pure **2D translation drift** per room. At `2.0°` rotation on an `8 m` wall, the perpendicular offset varies by `±14 cm`, smearing the 1D offset histogram below the `0.45` coverage gate. **Detection:** monitor the along-wall slope `dc/da` of inlier residuals on long walls (`|slope| > 0.015` flags rotation). **Next test:** upgrade drift estimation from $\mathbb{R}^2$ to $\text{SE}(2)$ $(t_x, t_y, \theta_r)$ per room, and add a line-of-sight / room-connectivity check to suppress mirror reflections behind closed exterior walls.

### Optional Research Question — Indistinguishable Floor Layouts
Consider two layouts that differ only in a room/corridor behind an exterior wall that has **no** scan points and **no** floor/ceiling visibility: (A) an empty room with a straight closing wall vs. (B) a subdivided room with an interior partition behind the unscanned wall. Under the scanning conditions here (no labels, one-sided visibility, incomplete coverage), both produce identical point clouds and normals. Without ray/sensor poses or visibility behind the front face, no purely geometric algorithm can separate them. Recording scanner trajectory/viewpoints (free-space ray carving) or scanning the far room resolves the ambiguity.

---

## 6. Literature Context & AI Use

**Related work informing this design:**
- **Bosché (2010), *Adv. Eng. Informatics*:** Plane-based registration and Scan-vs-BIM dimensional compliance using tight local tolerance bands around planned model elements.
- **Turkan, Bosché, Haas & Haas (2012), *Automation in Construction*:** Presence/absence detection and progress tracking by querying point support around 3D model primitives.
- **Bosché, Ahmed, Turkan, Haas & Haas (2015), *Automation in Construction*:** Hybridizing Scan-vs-BIM (tight `±40–50 mm` presence check) with Scan-to-BIM (unconstrained plane extraction) when elements shift far from the model — directly motivated our `±40 mm` `cov0` tightening and separate shifted-wall / `add_wall` extraction.
- **Murali et al. (2017), *Indoor Scan2BIM* (ETH Zurich), Liu et al. (2018), *FloorNet*, & RoomFormer (CVPR 2023) / LETR:** Structural room/wall reasoning, multi-cue floorplan vectorization, and explicit wall-endpoint regularization (highlighting why endpoint overshoot in `case_01` is the single remaining error).

**AI use:** I used an AI coding assistant (**Antigravity / Gemini**) to help scaffold `run.py`, run diagnostics across the practice cases, write the synthetic perturbation script, generate the annotated Matplotlib figures, and draft this report. Consequential numerical claims were independently verified against `score.py` on the practice pack (`17.440000 / 18` full vs. `16.880000 / 18` without drift), and key decisions (such as `case_05 w07` drift residual vs. `w02`/`w10`, `case_04 w13` tight `±40 mm` point counts, and `case_02`/`case_04` `add_wall` vertical span) were directly measured from the raw `.ply` points and cross-checked visually in the generated plots.
