#!/usr/bin/env python3
"""Compare a 3D construction-site scan (scan.ply) against a wall model (model.json)
and output the minimal set of edits plus insufficient-evidence flags.

Usage:
    python run.py --scan scan.ply --model model.json --out edits.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

# ---------------------------------------------------------------------------
# Constants (metres / radians / fractions)
# ---------------------------------------------------------------------------
MIN_WALL_LEN = 0.80           # Rule 7: shorter walls are never errors
SEARCH_HALF = 0.50            # perpendicular half-window around model wall
HIST_BIN = 0.010              # 1 cm histogram bin for face peak detection
LEN_BIN = 0.050               # 5 cm bin along wall for coverage computation
NORMAL_DOT_THRESH = 0.88      # cos(~28 deg) alignment to wall normal
VERT_NZ_MAX = 0.25            # vertical surface normal |nz| limit
HORIZ_NZ_MIN = 0.85           # floor/ceiling surface normal |nz| limit
DRIFT_TOL = 0.085             # max residual attributed to scan drift (rule 3: ~60 mm)
DOUBLE_WALL_MIN = 0.050       # rule 9: duplicate surfaces 60-90 mm apart
DOUBLE_WALL_MAX = 0.115
MAX_REAL_SHIFT = 0.39         # rule 2: 100-300 mm real shift + up to ~60-90 mm drift
MOVE_MIN_SHIFT = 0.085        # minimum drift-corrected shift to report move_wall
ADD_GAP_BRIDGE = 1.25         # bridge doorway/window gaps along a missing wall
DEFAULT_THICKNESS = 0.10      # brief: assume 0.10 m if only one side is visible


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read XYZ and normal vectors from a binary_little_endian or ASCII PLY."""
    with open(path, "rb") as f:
        fmt = ""
        n_verts = 0
        props: list[tuple[str, str]] = []
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"Unexpected EOF in PLY header: {path}")
            line = raw.decode("ascii").strip()
            if line.startswith("format "):
                fmt = line
            elif line.startswith("element vertex "):
                n_verts = int(line.split()[-1])
            elif line.startswith("property "):
                parts = line.split()
                props.append((parts[1], parts[-1]))
            elif line == "end_header":
                break

        if "binary_little_endian" in fmt:
            dt_map = {
                "float": "<f4", "float32": "<f4",
                "double": "<f8", "float64": "<f8",
                "uchar": "u1", "uint8": "u1",
                "char": "i1", "int8": "i1",
                "short": "<i2", "int16": "<i2",
                "ushort": "<u2", "uint16": "<u2",
                "int": "<i4", "int32": "<i4",
                "uint": "<u4", "uint32": "<u4",
            }
            dtype = np.dtype([(name, dt_map[t]) for t, name in props])
            arr = np.fromfile(f, dtype=dtype, count=n_verts)
            pts = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
            nrm = np.column_stack([arr["nx"], arr["ny"], arr["nz"]]).astype(np.float64)
        elif "ascii" in fmt:
            names = [name for _, name in props]
            arr = np.loadtxt(f, max_rows=n_verts)
            pts = arr[:, [names.index("x"), names.index("y"), names.index("z")]].astype(np.float64)
            nrm = arr[:, [names.index("nx"), names.index("ny"), names.index("nz")]].astype(np.float64)
        else:
            raise ValueError(f"Unsupported PLY format: {fmt}")

    # Normalize normals defensively
    norms = np.linalg.norm(nrm, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-6
    pts = pts[valid]
    nrm = nrm[valid] / norms[valid]
    return pts, nrm


def wall_frame(w: dict) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Return (start, end, length, unit_tangent, unit_left_normal)."""
    s = np.asarray(w["start"], dtype=np.float64)
    e = np.asarray(w["end"], dtype=np.float64)
    d = e - s
    length = float(np.linalg.norm(d))
    u = d / length
    n = np.array([-u[1], u[0]], dtype=np.float64)
    return s, e, length, u, n


# ---------------------------------------------------------------------------
# Floor / ceiling height estimation
# ---------------------------------------------------------------------------
def estimate_floor_ceiling(pts: np.ndarray, nrm: np.ndarray, walls: list[dict]) -> tuple[float, float]:
    """Estimate floor and ceiling Z from horizontal surface points (works up to 4+ m)."""
    model_h = max((float(w.get("height", 2.5)) for w in walls), default=2.5)
    horiz = pts[np.abs(nrm[:, 2]) > HORIZ_NZ_MIN, 2]
    if len(horiz) < 500:
        return 0.0, model_h

    z_min, z_max = float(np.percentile(horiz, 0.5)), float(np.percentile(horiz, 99.5))
    low = horiz[horiz <= z_min + 0.35]
    high = horiz[horiz >= z_max - 0.35]
    z_floor = float(np.median(low)) if len(low) > 50 else 0.0
    z_ceil = float(np.median(high)) if len(high) > 50 else model_h
    if z_ceil - z_floor < 1.8:
        z_floor, z_ceil = 0.0, model_h
    return z_floor, z_ceil


# ---------------------------------------------------------------------------
# 2D room labeling via connected components of the wall-bounded floorplan
# ---------------------------------------------------------------------------
def build_room_map(walls: list[dict], pts_xy: np.ndarray, cell: float = 0.10):
    """Rasterize model walls and label connected interior/exterior regions."""
    coords = []
    for w in walls:
        coords.append(w["start"])
        coords.append(w["end"])
    coords = np.asarray(coords, dtype=np.float64)
    xy_min = np.minimum(coords.min(axis=0), pts_xy.min(axis=0)) - 1.5
    xy_max = np.maximum(coords.max(axis=0), pts_xy.max(axis=0)) + 1.5

    nx = int(math.ceil((xy_max[0] - xy_min[0]) / cell)) + 1
    ny = int(math.ceil((xy_max[1] - xy_min[1]) / cell)) + 1
    wall_mask = np.zeros((ny, nx), dtype=bool)

    for w in walls:
        s, e, L, u, n = wall_frame(w)
        n_steps = max(2, int(math.ceil(L / (cell * 0.4))))
        ts = np.linspace(0.0, L, n_steps)
        line = s[None, :] + ts[:, None] * u[None, :]
        ix = np.clip(((line[:, 0] - xy_min[0]) / cell).astype(int), 0, nx - 1)
        iy = np.clip(((line[:, 1] - xy_min[1]) / cell).astype(int), 0, ny - 1)
        wall_mask[iy, ix] = True

    labels, _ = ndimage.label(~wall_mask)

    def query(xy: np.ndarray) -> int:
        ix = int(np.clip((xy[0] - xy_min[0]) / cell, 0, nx - 1))
        iy = int(np.clip((xy[1] - xy_min[1]) / cell, 0, ny - 1))
        return int(labels[iy, ix])

    return query


# ---------------------------------------------------------------------------
# Face peak extraction
# ---------------------------------------------------------------------------
def _extract_side_peaks(
    along: np.ndarray,
    c_vals: np.ndarray,
    z_vals: np.ndarray,
    length: float,
    wall_h: float,
    side: int,
    search_half: float = SEARCH_HALF,
) -> list[dict]:
    """Find distinct planar peaks on one face (+1 or -1) of a wall."""
    if len(c_vals) < 25:
        return []

    edges = np.arange(-search_half, search_half + HIST_BIN, HIST_BIN)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist, _ = np.histogram(c_vals, bins=edges)
    kernel = np.array([1.0, 2.0, 1.0]) / 4.0
    smooth = np.convolve(hist.astype(np.float64), kernel, mode="same")

    # Find local maxima above a minimal count threshold
    raw_peaks: list[tuple[float, int]] = []
    for i in range(1, len(smooth) - 1):
        if smooth[i] >= 12.0 and smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            raw_peaks.append((float(smooth[i]), i))
    raw_peaks.sort(reverse=True)

    # Greedy non-maximum suppression at 4.5 cm separation
    chosen_idx: list[int] = []
    for _, idx in raw_peaks:
        if all(abs(idx - j) >= 5 for j in chosen_idx):
            chosen_idx.append(idx)
        if len(chosen_idx) >= 6:
            break

    n_lbins = max(1, int(math.ceil(length / LEN_BIN)))
    peaks: list[dict] = []
    for idx in chosen_idx:
        c0 = float(centers[idx])
        inlier = np.abs(c_vals - c0) <= 0.035
        cnt = int(inlier.sum())
        if cnt < 25:
            continue
        a_in = along[inlier]
        z_in = z_vals[inlier]
        c_in = c_vals[inlier]
        lbins = np.clip((a_in / LEN_BIN).astype(int), 0, n_lbins - 1)
        cov = float(len(np.unique(lbins)) / n_lbins)
        if cov < 0.15:
            continue
        z_span = float(np.percentile(z_in, 95) - np.percentile(z_in, 5))
        # Reject low clutter / furniture strips unless spanning meaningful height
        if z_span < 0.30 * wall_h:
            continue
        peaks.append({
            "side": side,
            "offset": float(np.median(c_in)),
            "cov": cov,
            "count": cnt,
            "z_span": z_span,
            "z_frac": z_span / max(wall_h, 1e-6),
            "density": cnt / max(length * cov, 0.1),
            "score": cov * math.log1p(cnt),
        })

    # Rule 9: deduplicate double-scanned surfaces 50-115 mm apart on the same side
    peaks.sort(key=lambda p: p["score"], reverse=True)
    deduped: list[dict] = []
    for p in peaks:
        is_dup = False
        for q in deduped:
            gap = abs(p["offset"] - q["offset"])
            if DOUBLE_WALL_MIN <= gap <= DOUBLE_WALL_MAX and q["score"] >= 1.15 * p["score"]:
                is_dup = True
                break
        if not is_dup:
            deduped.append(p)

    # SE(2) tilted-wall fallback: when room rotation (e.g. 1-4 deg) smears a long wall
    # across multiple 1D offset bins so no sharp histogram peak emerges, fit a 2D line
    # in (along, offset) space via robust PCA/SVD.
    if not deduped and length >= 1.5 and len(c_vals) >= 120:
        pts_ac = np.column_stack([along, c_vals])
        c_med = float(np.median(c_vals))
        coarse = np.abs(c_vals - c_med) <= 0.25
        if coarse.sum() >= 100:
            sub = pts_ac[coarse]
            mu = sub.mean(axis=0)
            _, _, vt = np.linalg.svd(sub - mu, full_matrices=False)
            dir_v = vt[0]
            if abs(dir_v[0]) >= 0.995:  # within ~5.7 deg of wall axis
                n_v = np.array([-dir_v[1], dir_v[0]], dtype=np.float64)
                res = np.abs((pts_ac - mu) @ n_v)
                inlier = res <= 0.035
                if inlier.sum() >= 100:
                    # Refit once on inliers
                    sub2 = pts_ac[inlier]
                    mu = sub2.mean(axis=0)
                    _, _, vt = np.linalg.svd(sub2 - mu, full_matrices=False)
                    dir_v = vt[0]
                    n_v = np.array([-dir_v[1], dir_v[0]], dtype=np.float64)
                    inlier = np.abs((pts_ac - mu) @ n_v) <= 0.035
                    slope = float(dir_v[1] / dir_v[0]) if abs(dir_v[0]) > 1e-6 else 0.0
                    if 0.008 <= abs(slope) <= 0.09:
                        a_in = along[inlier]
                        z_in = z_vals[inlier]
                        lbins = np.clip((a_in / LEN_BIN).astype(int), 0, n_lbins - 1)
                        cov = float(len(np.unique(lbins)) / n_lbins)
                        z_span = float(np.percentile(z_in, 95) - np.percentile(z_in, 5))
                        if cov >= 0.65 and z_span >= 0.45 * wall_h:
                            c_mid = float(mu[1] + slope * (0.5 * length - mu[0]))
                            deduped.append({
                                "side": side,
                                "offset": c_mid,
                                "cov": cov,
                                "count": int(inlier.sum()),
                                "z_span": z_span,
                                "z_frac": z_span / max(wall_h, 1e-6),
                                "density": float(inlier.sum()) / max(length * cov, 0.1),
                                "score": cov * math.log1p(int(inlier.sum())),
                                "slope": slope,
                            })
    return deduped


def analyze_wall(
    pts_v: np.ndarray,
    nrm_v: np.ndarray,
    pts_fc: np.ndarray,
    w: dict,
    z_floor: float,
    z_ceil: float,
    room_query,
) -> dict:
    s, e, length, u, n = wall_frame(w)
    half_t = 0.5 * float(w.get("thickness", DEFAULT_THICKNESS))
    wall_h = z_ceil - z_floor

    # Vertical points near wall
    rel = pts_v[:, :2] - s
    along = rel @ u
    perp = rel @ n
    mask = (along >= 0.0) & (along <= length) & (np.abs(perp) <= SEARCH_HALF)

    peaks_by_side: dict[int, list[dict]] = {1: [], -1: []}
    if np.any(mask):
        a_m = along[mask]
        p_m = perp[mask]
        z_m = pts_v[mask, 2]
        dot = nrm_v[mask, :2] @ n
        for side in (1, -1):
            sm = (side * dot) >= NORMAL_DOT_THRESH
            if np.any(sm):
                c_vals = p_m[sm] - side * half_t
                peaks_by_side[side] = _extract_side_peaks(
                    a_m[sm], c_vals, z_m[sm], length, wall_h, side
                )

    # Coverage right around offset 0 (for keep vs absent check)
    n_lbins = max(1, int(math.ceil(length / LEN_BIN)))
    cov0_by_side = {1: 0.0, -1: 0.0}
    cnt0_by_side = {1: 0, -1: 0}
    if np.any(mask):
        a_m = along[mask]
        p_m = perp[mask]
        dot = nrm_v[mask, :2] @ n
        for side in (1, -1):
            sm = (side * dot) >= NORMAL_DOT_THRESH
            if np.any(sm):
                c_vals = p_m[sm] - side * half_t
                hit = np.abs(c_vals) <= 0.040
                cnt0_by_side[side] = int(hit.sum())
                if cnt0_by_side[side] > 0:
                    lbins = np.clip((a_m[sm][hit] / LEN_BIN).astype(int), 0, n_lbins - 1)
                    cov0_by_side[side] = float(len(np.unique(lbins)) / n_lbins)

    # Floor/ceiling continuity across the wall (for delete_wall vs abstain)
    rel_fc = pts_fc[:, :2] - s
    along_fc = rel_fc @ u
    perp_fc = rel_fc @ n
    m_fc = (along_fc >= 0.0) & (along_fc <= length) & (np.abs(perp_fc) <= half_t + 0.40)

    def fc_cov(lo: float, hi: float) -> float:
        if not np.any(m_fc):
            return 0.0
        sel = along_fc[m_fc][(perp_fc[m_fc] >= lo) & (perp_fc[m_fc] <= hi)]
        if len(sel) == 0:
            return 0.0
        lbins = np.clip((sel / LEN_BIN).astype(int), 0, n_lbins - 1)
        return float(len(np.unique(lbins)) / n_lbins)

    fc_under = fc_cov(-half_t, half_t)
    fc_pos = fc_cov(half_t + 0.04, half_t + 0.35)
    fc_neg = fc_cov(-half_t - 0.35, -half_t - 0.04)

    # Room IDs on +n and -n sides (sample midpoint offset by 0.30 m)
    mid = 0.5 * (s + e)
    rooms = {
        1: room_query(mid + (half_t + 0.30) * n),
        -1: room_query(mid - (half_t + 0.30) * n),
    }

    return {
        "wall": w,
        "id": w["id"],
        "s": s, "e": e, "L": length, "u": u, "n": n,
        "half_t": half_t,
        "anchor": bool(w.get("anchor", False)),
        "peaks": peaks_by_side,
        "cov0_by_side": cov0_by_side,
        "cov0_max": max(cov0_by_side[1], cov0_by_side[-1]),
        "cnt0_max": max(cnt0_by_side[1], cnt0_by_side[-1]),
        "fc_under": fc_under,
        "fc_pos": fc_pos,
        "fc_neg": fc_neg,
        "rooms": rooms,
    }


# ---------------------------------------------------------------------------
# Per-room 2D translation drift estimation
# ---------------------------------------------------------------------------
def estimate_room_drifts(analyses: list[dict]) -> dict[int, np.ndarray]:
    """Estimate a 2D translation drift vector t_r per room from near-zero wall faces.

    Uses per-room robust Huber IRLS when a room has >= 2 non-parallel wall faces;
    for underconstrained rooms (e.g. a room with mostly shifted walls), falls back
    to the global consensus drift computed from all constrained rooms' observations.

    Sign convention:
        observed_offset = true_offset + (n_wall · t_room)
    So corrected_offset = observed_offset - (n_wall · t_room).
    """
    obs: dict[int, list[tuple[np.ndarray, float, float]]] = {}
    for a in analyses:
        if a["L"] < MIN_WALL_LEN:
            continue
        for side in (1, -1):
            pks = a["peaks"][side]
            if not pks:
                continue
            near = [p for p in pks if abs(p["offset"]) <= 0.075 and p["cov"] >= 0.45 and p["z_frac"] >= 0.50]
            if not near:
                continue
            best = max(near, key=lambda p: p["score"])
            rid = a["rooms"][side]
            weight = best["cov"] * math.sqrt(a["L"]) * (2.0 if a["anchor"] else 1.0)
            obs.setdefault(rid, []).append((a["n"], best["offset"], weight))

    def _fit_translation(items: list[tuple[np.ndarray, float, float]]) -> np.ndarray | None:
        if len(items) < 2:
            return None
        A = np.array([it[0] for it in items], dtype=np.float64)
        b = np.array([it[1] for it in items], dtype=np.float64)
        w = np.array([it[2] for it in items], dtype=np.float64)
        _, svals, _ = np.linalg.svd(A, full_matrices=False)
        if len(svals) < 2 or svals[1] < 0.35:
            return None
        t = np.zeros(2, dtype=np.float64)
        for _ in range(5):
            r = A @ t - b
            delta = 0.015
            hw = np.where(np.abs(r) <= delta, 1.0, delta / np.maximum(np.abs(r), 1e-9))
            sw = w * hw
            AtW = A.T * sw[None, :]
            try:
                t = np.linalg.solve(AtW @ A + 1e-6 * np.eye(2), AtW @ b)
            except np.linalg.LinAlgError:
                return None
        if np.linalg.norm(t) > 0.085:
            return None
        return t

    drifts: dict[int, np.ndarray] = {}
    for rid, items in obs.items():
        t = _fit_translation(items)
        if t is not None:
            drifts[rid] = t

    # Fallback for underconstrained rooms when multiple rooms agree on a global drift
    if len(drifts) >= 2:
        vecs = np.array(list(drifts.values()), dtype=np.float64)
        med = np.median(vecs, axis=0)
        if float(np.linalg.norm(med)) >= 0.020:
            agree = np.sum(np.linalg.norm(vecs - med[None, :], axis=1) <= 0.025)
            if agree >= 2:
                all_room_ids = {a["rooms"][s] for a in analyses for s in (1, -1)}
                for rid in all_room_ids:
                    if rid not in drifts and rid != 0:
                        drifts[rid] = med
    return drifts


# ---------------------------------------------------------------------------
# Wall decision logic
# ---------------------------------------------------------------------------
def _wall_drift_for_side(a: dict, side: int, drifts: dict[int, np.ndarray]) -> float:
    t = drifts.get(a["rooms"][side])
    if t is None:
        return 0.0
    return float(a["n"] @ t)


def decide_wall_edits(analyses: list[dict], drifts: dict[int, np.ndarray], use_drift: bool = True):
    edits: list[dict] = []
    absts: list[dict] = []
    wall_states: dict[str, dict] = {}

    for a in analyses:
        wid = a["id"]
        if a["L"] < MIN_WALL_LEN:
            wall_states[wid] = {"status": "short", "offset": 0.0}
            continue
        if a["anchor"]:
            wall_states[wid] = {"status": "anchor", "offset": 0.0}
            continue

        # Compute drift-corrected peaks on each side
        corr_peaks: dict[int, list[dict]] = {1: [], -1: []}
        for side in (1, -1):
            d_val = _wall_drift_for_side(a, side, drifts) if use_drift else 0.0
            for p in a["peaks"][side]:
                cp = dict(p)
                cp["raw_offset"] = p["offset"]
                cp["drift"] = d_val
                cp["offset"] = p["offset"] - d_val
                corr_peaks[side].append(cp)

        # --- Step A: Check offset 0 FIRST (model is right unless contradicted) ---
        near0 = [
            p for side in (1, -1) for p in corr_peaks[side]
            if abs(p["offset"]) <= DRIFT_TOL
            and p["cov"] >= 0.45
            and p["z_frac"] >= 0.50
        ]
        if near0:
            wall_states[wid] = {"status": "keep", "offset": 0.0}
            continue

        # --- Step B: Check for a real shifted wall (move_wall) ---
        # Gather strong shifted peaks (100-300 mm true, with margin for residual drift)
        cand_pos = [
            p for p in corr_peaks[1]
            if MOVE_MIN_SHIFT <= abs(p["offset"]) <= MAX_REAL_SHIFT
            and p["cov"] >= 0.55 and p["z_frac"] >= 0.42 and p["count"] >= 60
        ]
        cand_neg = [
            p for p in corr_peaks[-1]
            if MOVE_MIN_SHIFT <= abs(p["offset"]) <= MAX_REAL_SHIFT
            and p["cov"] >= 0.55 and p["z_frac"] >= 0.42 and p["count"] >= 60
        ]

        # Check two-sided consistent shift first (highest confidence)
        best_move = None
        if cand_pos and cand_neg:
            for pp in cand_pos:
                for pn in cand_neg:
                    if abs(pp["offset"] - pn["offset"]) <= 0.055:
                        sc = pp["score"] + pn["score"]
                        wsum = pp["count"] + pn["count"]
                        off = (pp["offset"] * pp["count"] + pn["offset"] * pn["count"]) / wsum
                        if best_move is None or sc > best_move["score"]:
                            best_move = {
                                "offset": float(off),
                                "score": sc,
                                "two_sided": True,
                                "cov": max(pp["cov"], pn["cov"]),
                                "min_cov": min(pp["cov"], pn["cov"]),
                                "count": wsum,
                            }

        # Single-sided strong shift (e.g., exterior wall or scanned from one room)
        if best_move is None:
            single_cands = cand_pos + cand_neg
            if single_cands:
                # Require stronger coverage when only one side confirms the shift,
                # and ensure the model position isn't already moderately supported.
                best_s = max(single_cands, key=lambda p: p["score"])
                if best_s["cov"] >= 0.72 and best_s["count"] >= 100 and a["cov0_max"] <= 0.25:
                    best_move = {
                        "offset": float(best_s["offset"]),
                        "score": best_s["score"],
                        "two_sided": False,
                        "cov": best_s["cov"],
                        "min_cov": best_s["cov"],
                        "count": best_s["count"],
                    }

        if best_move is not None:
            conf = 0.72 + 0.14 * best_move["cov"] + (0.09 if best_move["two_sided"] else 0.0)
            conf = float(np.clip(conf, 0.65, 0.96))
            edits.append({
                "op": "move_wall",
                "id": wid,
                "offset": round(best_move["offset"], 4),
                "confidence": round(conf, 3),
            })
            wall_states[wid] = {"status": "moved", "offset": best_move["offset"]}
            continue

        # --- Step C: Check for delete_wall (positive evidence of absence) ---
        if (
            a["cov0_max"] <= 0.15
            and a["fc_under"] >= 0.65
            and a["fc_pos"] >= 0.65
            and a["fc_neg"] >= 0.65
        ):
            conf = 0.65 + 0.25 * min(a["fc_under"], a["fc_pos"], a["fc_neg"]) - 0.5 * a["cov0_max"]
            conf = float(np.clip(conf, 0.60, 0.94))
            edits.append({
                "op": "delete_wall",
                "id": wid,
                "confidence": round(conf, 3),
            })
            wall_states[wid] = {"status": "deleted", "offset": 0.0}
            continue

        # --- Step D: Check for insufficient_evidence ---
        if (
            a["cov0_max"] <= 0.10
            and a["fc_under"] < 0.25
            and a["fc_pos"] < 0.25
            and a["fc_neg"] < 0.25
        ):
            reason = (
                f"no wall surface observed (cov={a['cov0_max']:.2f}) and "
                f"no floor/ceiling coverage across wall footprint "
                f"(under={a['fc_under']:.2f}, left={a['fc_pos']:.2f}, right={a['fc_neg']:.2f})"
            )
            absts.append({"id": wid, "reason": reason})
            wall_states[wid] = {"status": "abstain", "offset": 0.0}
            continue

        wall_states[wid] = {"status": "keep", "offset": 0.0}

    return edits, absts, wall_states


# ---------------------------------------------------------------------------
# Missing wall detection (add_wall)
# ---------------------------------------------------------------------------
def _explained_mask(pts_v: np.ndarray, nrm_v: np.ndarray, analyses: list[dict], wall_states: dict[str, dict]) -> np.ndarray:
    """Boolean mask of vertical points already explained by kept/anchor/moved/short model walls."""
    explained = np.zeros(len(pts_v), dtype=bool)
    xy = pts_v[:, :2]
    nxy = nrm_v[:, :2]

    for a in analyses:
        st = wall_states[a["id"]]
        if st["status"] in ("deleted", "abstain"):
            continue
        off = st["offset"]
        s = a["s"] + off * a["n"]
        u = a["u"]
        n = a["n"]
        L = a["L"]
        half_t = a["half_t"]

        rel = xy - s
        along = rel @ u
        perp = rel @ n
        dot = np.abs(nxy @ n)
        # Generous buffer to absorb slight drift/rotation and baseboards/trims
        m = (
            (along >= -0.15) & (along <= L + 0.15)
            & (np.abs(perp) <= half_t + 0.14)
            & (dot >= 0.78)
        )
        explained |= m
    return explained


def _split_contiguous_segments(along: np.ndarray, gap_tol: float = ADD_GAP_BRIDGE) -> list[tuple[float, float, np.ndarray]]:
    """Split sorted 1D coordinates into contiguous intervals separated by > gap_tol."""
    if len(along) == 0:
        return []
    order = np.argsort(along)
    a_sorted = along[order]
    breaks = np.where(np.diff(a_sorted) > gap_tol)[0] + 1
    chunks = np.split(order, breaks)
    segs = []
    for ch in chunks:
        if len(ch) < 40:
            continue
        t0, t1 = float(along[ch].min()), float(along[ch].max())
        segs.append((t0, t1, ch))
    return segs


def _overlap_with_model_wall(s: np.ndarray, e: np.ndarray, analyses: list[dict], wall_states: dict[str, dict]) -> bool:
    """True if candidate segment is parallel and very close to an existing kept/moved wall."""
    d = e - s
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return True
    u = d / L
    mid = 0.5 * (s + e)

    for a in analyses:
        st = wall_states[a["id"]]
        if st["status"] in ("deleted", "abstain"):
            continue
        off = st["offset"]
        ws = a["s"] + off * a["n"]
        # Angle check (within 10 deg)
        if abs(u[0] * a["n"][0] + u[1] * a["n"][1]) > math.sin(math.radians(10.0)):
            continue
        perp = abs(float((mid - ws) @ a["n"]))
        if perp > a["half_t"] + 0.22:
            continue
        # Along-wall overlap
        t0 = float((s - ws) @ a["u"])
        t1 = float((e - ws) @ a["u"])
        lo, hi = min(t0, t1), max(t0, t1)
        inter = min(hi, a["L"]) - max(lo, 0.0)
        if inter >= 0.40 * L:
            return True
    return False


def _fit_2d_line(xy: np.ndarray, ref_u: np.ndarray, ref_n_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a 2D line direction via PCA/SVD on inlier XY points."""
    centroid = np.mean(xy, axis=0)
    centered = xy - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    u = vt[0]
    if float(u @ ref_u) < 0:
        u = -u
    n = np.array([-u[1], u[0]], dtype=np.float64)
    if float(n @ ref_n_in) < 0:
        n = -n
    return centroid, u, n


def detect_missing_walls(
    pts_v: np.ndarray,
    nrm_v: np.ndarray,
    pts_fc: np.ndarray,
    analyses: list[dict],
    wall_states: dict[str, dict],
    z_floor: float,
    z_ceil: float,
) -> list[dict]:
    """Detect missing walls from unexplained vertical planar segments using
    iterative orientation-histogram peak finding + PCA line refitting."""
    explained = _explained_mask(pts_v, nrm_v, analyses, wall_states)
    rem_idx = np.where(~explained)[0]
    if len(rem_idx) < 150:
        return []

    pts_r = pts_v[rem_idx]
    nrm_r = nrm_v[rem_idx]
    wall_h = z_ceil - z_floor
    active = np.ones(len(pts_r), dtype=bool)
    cand_faces: list[dict] = []

    for _ in range(60):
        idx_a = np.where(active)[0]
        if len(idx_a) < 150:
            break
        pts_a = pts_r[idx_a]
        nrm_a = nrm_r[idx_a]

        angles = np.mod(np.arctan2(nrm_a[:, 1], nrm_a[:, 0]), math.pi)
        n_ang_bins = 180
        ang_hist, _ = np.histogram(angles, bins=n_ang_bins, range=(0.0, math.pi))
        ang_smooth = ndimage.gaussian_filter1d(ang_hist.astype(np.float64), sigma=1.5, mode="wrap")
        b = int(np.argmax(ang_smooth))
        if ang_smooth[b] < 30.0:
            break

        theta = (b + 0.5) * (math.pi / n_ang_bins)
        n_dir = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
        u_dir = np.array([-n_dir[1], n_dir[0]], dtype=np.float64)

        dot = nrm_a[:, :2] @ n_dir
        aligned = np.abs(dot) >= math.cos(math.radians(10.0))
        if aligned.sum() < 120:
            active[idx_a[aligned]] = False
            continue

        found_any = False
        for sign in (1, -1):
            sm_local = aligned & ((sign * dot) > 0)
            if sm_local.sum() < 120:
                continue
            sm_global = idx_a[sm_local]
            p_sub = pts_r[sm_global]
            d_vals = p_sub[:, :2] @ n_dir
            d_min, d_max = float(d_vals.min()), float(d_vals.max())
            if d_max - d_min < 0.005:
                active[sm_global] = False
                found_any = True
                continue

            d_edges = np.arange(d_min - 0.02, d_max + 0.03, 0.015)
            d_hist, _ = np.histogram(d_vals, bins=d_edges)
            d_smooth = ndimage.gaussian_filter1d(d_hist.astype(np.float64), sigma=0.8)
            pk_i = int(np.argmax(d_smooth))
            if d_smooth[pk_i] < 30.0:
                continue

            d0 = 0.5 * (d_edges[pk_i] + d_edges[pk_i + 1])
            in_p = np.abs(d_vals - d0) <= 0.06
            if in_p.sum() < 100:
                active[sm_global[in_p]] = False
                found_any = True
                continue

            # Refit line direction with 2D PCA on the actual inliers
            ref_n_in = sign * n_dir
            centroid, u_fit, n_fit = _fit_2d_line(p_sub[in_p, :2], u_dir, ref_n_in)

            # Re-collect all active points aligned with the refitted plane
            rel_all = pts_a[:, :2] - centroid
            perp_all = rel_all @ n_fit
            dot_all = nrm_a[:, :2] @ n_fit
            plane_local = (np.abs(perp_all) <= 0.045) & (dot_all >= math.cos(math.radians(10.0)))
            plane_global = idx_a[plane_local]
            if len(plane_global) < 120:
                active[sm_global[in_p]] = False
                found_any = True
                continue

            # Second PCA pass for sub-degree accuracy
            centroid, u_fit, n_fit = _fit_2d_line(pts_r[plane_global, :2], u_fit, n_fit)
            t_vals = (pts_r[plane_global, :2] - centroid) @ u_fit
            z_vals = pts_r[plane_global, 2]

            segs = _split_contiguous_segments(t_vals, gap_tol=ADD_GAP_BRIDGE)
            if not segs:
                active[plane_global] = False
                found_any = True
                continue

            for t0, t1, ch in segs:
                seg_global = plane_global[ch]
                active[seg_global] = False
                found_any = True

                L = t1 - t0
                if L < 0.90:
                    continue
                z_in = z_vals[ch]
                z_span = float(np.percentile(z_in, 95) - np.percentile(z_in, 5))
                if z_span < 0.55 * wall_h:
                    continue
                # Reject strips only above openings (Rule 8) or low furniture (Rule 6)
                z_low_frac = float(np.mean(z_in <= z_floor + 0.45 * wall_h))
                z_hi_frac = float(np.mean(z_in >= z_floor + 0.65 * wall_h))
                if z_low_frac < 0.15 or z_hi_frac < 0.15:
                    continue

                a_in = t_vals[ch]
                n_lbins = max(1, int(math.ceil(L / LEN_BIN)))
                lbins = np.clip(((a_in - t0) / LEN_BIN).astype(int), 0, n_lbins - 1)
                cov = float(len(np.unique(lbins)) / n_lbins)
                if cov < 0.60:
                    continue

                p_start = centroid + t0 * u_fit
                p_end = centroid + t1 * u_fit
                cand_faces.append({
                    "start": p_start,
                    "end": p_end,
                    "u": u_fit,
                    "n_in": n_fit,
                    "L": L,
                    "cov": cov,
                    "count": int(len(ch)),
                    "z_frac": z_span / wall_h,
                    "score": cov * math.log1p(len(ch)),
                })

        if not found_any:
            active[idx_a[aligned]] = False

    if not cand_faces:
        return []

    # Sort strongest first and pair opposite-facing faces into double-sided walls
    cand_faces.sort(key=lambda c: c["score"], reverse=True)
    used = [False] * len(cand_faces)
    walls_out: list[dict] = []

    for i, ci in enumerate(cand_faces):
        if used[i]:
            continue
        used[i] = True
        paired_j = None
        for j in range(i + 1, len(cand_faces)):
            if used[j]:
                continue
            cj = cand_faces[j]
            if abs(float(ci["u"] @ cj["u"])) < math.cos(math.radians(6.0)):
                continue
            if float(ci["n_in"] @ cj["n_in"]) > -0.90:
                continue
            mid_j = 0.5 * (cj["start"] + cj["end"])
            sep = float((ci["start"] - mid_j) @ ci["n_in"])
            if not (0.05 <= sep <= 0.28):
                continue
            s_j = float((cj["start"] - ci["start"]) @ ci["u"])
            e_j = float((cj["end"] - ci["start"]) @ ci["u"])
            lo, hi = min(s_j, e_j), max(s_j, e_j)
            inter = min(hi, ci["L"]) - max(lo, 0.0)
            if inter >= 0.45 * min(ci["L"], cj["L"]):
                paired_j = j
                break

        if paired_j is not None:
            cj = cand_faces[paired_j]
            used[paired_j] = True
            mid_j = 0.5 * (cj["start"] + cj["end"])
            sep = float((ci["start"] - mid_j) @ ci["n_in"])
            shift = -0.5 * sep * ci["n_in"]
            thickness = sep
            s_j = float((cj["start"] - ci["start"]) @ ci["u"])
            e_j = float((cj["end"] - ci["start"]) @ ci["u"])
            a_min = min(0.0, s_j, e_j)
            a_max = max(ci["L"], s_j, e_j)
            c_start = ci["start"] + shift + a_min * ci["u"]
            c_end = ci["start"] + shift + a_max * ci["u"]
            two_sided = True
            cov = max(ci["cov"], cj["cov"])
        else:
            shift = -0.5 * DEFAULT_THICKNESS * ci["n_in"]
            thickness = DEFAULT_THICKNESS
            c_start = ci["start"] + shift
            c_end = ci["end"] + shift
            two_sided = False
            cov = ci["cov"]

        if _overlap_with_model_wall(c_start, c_end, analyses, wall_states):
            continue

        # Physics check: reject interior clutter/wardrobes/curtains where floor/ceiling
        # continues uninterrupted underneath AND on both sides of the candidate segment.
        d_chk = c_end - c_start
        L_chk = float(np.linalg.norm(d_chk))
        if L_chk < 1e-6:
            continue
        u_chk = d_chk / L_chk
        n_chk = np.array([-u_chk[1], u_chk[0]], dtype=np.float64)
        rel_fc = pts_fc[:, :2] - c_start
        a_fc = rel_fc @ u_chk
        p_fc = rel_fc @ n_chk
        m_fc = (a_fc >= 0.0) & (a_fc <= L_chk)
        n_lb = max(1, int(math.ceil(L_chk / LEN_BIN)))

        def _fc_cov(lo: float, hi: float) -> float:
            sel = a_fc[m_fc & (p_fc >= lo) & (p_fc <= hi)]
            if len(sel) == 0:
                return 0.0
            return float(len(np.unique(np.clip((sel / LEN_BIN).astype(int), 0, n_lb - 1))) / n_lb)

        half_tc = 0.5 * thickness
        fc_u = _fc_cov(-half_tc, half_tc)
        fc_p = _fc_cov(half_tc + 0.04, half_tc + 0.35)
        fc_n = _fc_cov(-half_tc - 0.35, -half_tc - 0.04)
        if fc_u >= 0.55 and fc_p >= 0.55 and fc_n >= 0.55:
            continue

        is_dup = False
        d_new = c_end - c_start
        L_new = float(np.linalg.norm(d_new))
        u_new = d_new / L_new
        mid_new = 0.5 * (c_start + c_end)
        for prev in walls_out:
            ps = np.asarray(prev["start"])
            pe = np.asarray(prev["end"])
            pd = pe - ps
            pL = float(np.linalg.norm(pd))
            pu = pd / pL
            pn = np.array([-pu[1], pu[0]])
            if abs(float(u_new @ pn)) > math.sin(math.radians(8.0)):
                continue
            if abs(float((mid_new - ps) @ pn)) > 0.22:
                continue
            t0 = float((c_start - ps) @ pu)
            t1 = float((c_end - ps) @ pu)
            inter = min(max(t0, t1), pL) - max(min(t0, t1), 0.0)
            if inter >= 0.40 * min(L_new, pL):
                is_dup = True
                break
        if is_dup:
            continue

        conf = 0.62 + 0.18 * cov + (0.12 if two_sided else 0.0)
        conf = float(np.clip(conf, 0.55, 0.93))
        walls_out.append({
            "op": "add_wall",
            "start": [round(float(c_start[0]), 4), round(float(c_start[1]), 4)],
            "end": [round(float(c_end[0]), 4), round(float(c_end[1]), 4)],
            "thickness": round(float(thickness), 3),
            "confidence": round(conf, 3),
        })

    return walls_out


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def solve_case(scan_path: Path, model_path: Path, use_drift: bool = True) -> dict:
    model = json.loads(model_path.read_text(encoding="utf-8-sig"))
    walls = model["walls"]
    pts, nrm = read_ply(scan_path)

    z_floor, z_ceil = estimate_floor_ceiling(pts, nrm, walls)
    z_margin = min(0.25, 0.10 * (z_ceil - z_floor))

    # Split vertical (wall-like) and horizontal (floor/ceiling) points
    v_mask = (
        (np.abs(nrm[:, 2]) < VERT_NZ_MAX)
        & (pts[:, 2] >= z_floor + z_margin)
        & (pts[:, 2] <= z_ceil - z_margin)
    )
    fc_mask = (
        (np.abs(nrm[:, 2]) > HORIZ_NZ_MIN)
        & ((pts[:, 2] <= z_floor + 0.14) | (pts[:, 2] >= z_ceil - 0.14))
    )
    pts_v, nrm_v = pts[v_mask], nrm[v_mask]
    pts_fc = pts[fc_mask]

    room_query = build_room_map(walls, pts[:, :2])
    analyses = [analyze_wall(pts_v, nrm_v, pts_fc, w, z_floor, z_ceil, room_query) for w in walls]
    drifts = estimate_room_drifts(analyses) if use_drift else {}

    edits, absts, wall_states = decide_wall_edits(analyses, drifts, use_drift=use_drift)
    add_edits = detect_missing_walls(pts_v, nrm_v, pts_fc, analyses, wall_states, z_floor, z_ceil)
    edits.extend(add_edits)

    return {"edits": edits, "insufficient_evidence": absts}


def main():
    parser = argparse.ArgumentParser(description="Compare 3D scan against wall model.")
    parser.add_argument("--scan", required=True, type=Path, help="Path to scan.ply")
    parser.add_argument("--model", required=True, type=Path, help="Path to model.json")
    parser.add_argument("--out", required=True, type=Path, help="Path to output edits.json")
    parser.add_argument("--no-drift", action="store_true", help="Disable per-room drift compensation (for ablation)")
    args = parser.parse_args()

    result = solve_case(args.scan, args.model, use_drift=not args.no_drift)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
