#!/usr/bin/env python3
"""Score edits.json files against answer.json files. Standard library only.

One case:    python score.py --case practice/case_01 --edits edits.json
All cases:   python score.py --cases practice --results results
             (reads results/case_01/edits.json, results/case_02/edits.json, ...)

Counts are pooled over all cases. A missing or unreadable edits.json counts as no edits.
"""
import argparse, json, math, sys
from pathlib import Path

MOVE_TOL = 0.040                       # metres
ADD_DIST, ADD_ANGLE, ADD_OVERLAP = 0.100, 5.0, 0.70     # metres, degrees, share of length
EPS = 1e-9
FIELDS = {"move_wall": ("id", "offset"), "delete_wall": ("id",), "add_wall": ("start", "end")}


def is_num(v):
    try:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    except OverflowError:
        return False


def check_edit(e, ids):
    """Return a problem description, or None if the edit is usable."""
    if not isinstance(e, dict): return "edit is not an object"
    op = e.get("op")
    if not isinstance(op, str) or op not in FIELDS: return f"unknown op {op!r}"
    for f in FIELDS[op]:
        v = e.get(f)
        if f == "id":
            if not isinstance(v, str) or v not in ids: return f"{op}: unknown id {v!r}"
        elif f in ("start", "end"):
            if not (isinstance(v, list) and len(v) == 2 and all(map(is_num, v))): return f"{op}: {f} must be [x, y]"
        elif not is_num(v): return f"{op}: {f} must be a number"
    if op == "add_wall":
        length = math.dist(e["start"], e["end"])
        if not math.isfinite(length) or length < 1e-6: return "add_wall: invalid length"
    return None


def wall_matches(e, t):
    """Is added wall e close enough to true wall t?"""
    lt, le = math.dist(t["start"], t["end"]), math.dist(e["start"], e["end"])
    u = [(b - a) / lt for a, b in zip(t["start"], t["end"])]; v = [(b - a) / le for a, b in zip(e["start"], e["end"])]
    if abs(u[0] * v[1] - u[1] * v[0]) > math.sin(math.radians(ADD_ANGLE)) + EPS: return False
    along = lambda p: (p[0] - t["start"][0]) * u[0] + (p[1] - t["start"][1]) * u[1]
    off = lambda p: (p[1] - t["start"][1]) * u[0] - (p[0] - t["start"][0]) * u[1]
    a, b = sorted((along(e["start"]), along(e["end"])))
    inter, union = min(b, lt) - max(a, 0), max(b, lt) - min(a, 0)
    # sideways distance, measured at the predicted segment midpoint
    return abs(off(e["start"]) + off(e["end"])) / 2 <= ADD_DIST + EPS and inter / union >= ADD_OVERLAP - EPS


def matches(e, t):
    if e["op"] != t["op"]: return False
    if e["op"] == "add_wall": return wall_matches(e, t)
    if e["id"] != t["id"]: return False
    if e["op"] == "move_wall": return abs(e["offset"] - t["offset"]) <= MOVE_TOL + EPS
    return True


def score_case(model, answer, result):
    """Compare one result with its answer. Returns counts, confidence pairs and readable notes."""
    ids = {w["id"] for w in model["walls"]}; skip = set(answer.get("not_scored", []))
    c = dict(correct=0, submitted=0, injected=len(answer["edits"]), abst_right=0, abst_said=0, abst_true=len(answer["insufficient_evidence"])); conf, notes = [], []
    c["invalid"] = int(not isinstance(result, dict) or not all(isinstance(result.get(k), list) for k in ("edits","insufficient_evidence")))
    if not isinstance(result, dict): result = {}; notes.append("result is not a JSON object: counted as no edits")
    left = list(answer["edits"]); edits = result.get("edits", []); absts = result.get("insufficient_evidence", [])
    if not isinstance(edits, list): edits = []; notes.append("edits is not a list: counted as no edits")
    if not isinstance(absts, list): absts = []; notes.append("insufficient_evidence is not a list: ignored")
    edited = set()
    for e in edits:
        bad = check_edit(e, ids)
        if bad is None and e["op"] != "add_wall" and e.get("id") in skip: notes.append(f"ignored  {e['op']} {e['id']} (not scored)"); continue
        if bad is None and e["op"] != "add_wall":
            if e["id"] in edited: bad = f"repeated edit for {e['id']}"
            edited.add(e["id"])
        hit = None if bad else next((t for t in left if matches(e, t)), None)
        c["submitted"] += 1; name = bad or f"{e['op']} {e.get('id', '')}".strip()
        if hit is not None: left.remove(hit); c["correct"] += 1
        p = e.get("confidence") if isinstance(e, dict) else None
        if not is_num(p) or not 0 <= p <= 1: notes.append(f"confidence missing or outside 0-1 on {name}: using 0.5"); p = 0.5
        conf.append((p, hit is not None)); notes.append(("correct  " if hit is not None else "WRONG    ") + name)
    for t in left: notes.append("missed   " + t["op"] + " " + (t.get("id") or f"{t['start']} -> {t['end']}"))
    said = set()
    true = set(answer["insufficient_evidence"])
    for a in absts:
        wid = a.get("id") if isinstance(a, dict) else a
        if isinstance(wid,str) and wid in skip: continue
        c["abst_said"] += 1
        if not isinstance(wid,str) or wid in edited or wid in said:
            notes.append(f"WRONG    invalid or repeated insufficient_evidence ID {wid!r}")
            continue
        said.add(wid)
    c["abst_right"] = len(said & true)
    notes += [f"WRONG    insufficient_evidence {i}" for i in sorted(said - true)] + [f"missed   insufficient_evidence {i}" for i in sorted(true - said)]
    return c, conf, notes


def summary(c, conf):
    div = lambda a, b: a / b if b else 0.0
    P, R = div(c["correct"], c["submitted"]), div(c["correct"], c["injected"])
    p, r = div(c["abst_right"], c["abst_said"]), div(c["abst_right"], c["abst_true"])
    brier = sum((q - h) ** 2 for q, h in conf) / len(conf) if conf else None
    s = dict(precision=P, recall=R, f05=div(1.25 * P * R, .25 * P + R), abstain_f1=div(2 * p * r, p + r), brier=brier)
    # Only an explicit, valid empty edit list can earn clean-case credit.
    if c["submitted"] == c["injected"] == 0 and not c.get("invalid", 0):
        s["f05"] = 1.0
    s["edit_points"], s["abstain_points"] = 14 * s["f05"], 4 * s["abstain_f1"]
    s["geometry"] = s["edit_points"] + s["abstain_points"]
    s["geometry_max"] = 14 if c["abst_true"] == c["abst_said"] == 0 else 18
    s["maximum"] = s["geometry_max"] + (2 if c["injected"] or c["submitted"] else 0)
    s["confidence_points"] = 0.0 if brier is None else 2 * s["f05"] * max(0.0, 1 - 4 * brier)
    s["total"] = s["edit_points"] + s["abstain_points"] + s["confidence_points"]
    return s


def load(path):
    try: return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, OverflowError, RecursionError) as e: print(f"  cannot read {path}: {e}", file=sys.stderr); return None


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--case"); a.add_argument("--edits"); a.add_argument("--cases"); a.add_argument("--results"); a.add_argument("--quiet", action="store_true")
    o = a.parse_args()
    if o.case and o.edits: jobs = [(Path(o.case), Path(o.edits))]
    elif o.cases and o.results: jobs = [(d, Path(o.results) / d.name / "edits.json") for d in sorted(Path(o.cases).iterdir()) if (d / "answer.json").exists()]
    else: a.error("give --case and --edits, or --cases and --results")
    if not jobs: a.error("no cases with an answer.json found")
    tot, conf = {}, []
    for d, f in jobs:
        c, q, notes = score_case(json.loads((d / "model.json").read_text(encoding="utf-8-sig")), json.loads((d / "answer.json").read_text(encoding="utf-8-sig")), load(f))
        print(f"{d.name}: {c['correct']} correct of {c['submitted']} submitted, {c['injected']} errors; insufficient {c['abst_right']} right of {c['abst_said']} listed, {c['abst_true']} true")
        if not o.quiet: print("".join(f"    {n}\n" for n in notes), end="")
        conf += q; tot = {k: tot.get(k, 0) + v for k, v in c.items()}
    s = summary(tot, conf)
    if tot["submitted"] == tot["injected"] == 0:
        print(f"\nEdits         no edits expected or scored -> {s['edit_points']:.1f} / 14")
    else:
        print(f"\nEdits         precision {s['precision']:.2f}  recall {s['recall']:.2f}  F0.5 {s['f05']:.2f}  -> {s['edit_points']:.1f} / 14")
    none = tot["abst_true"] == tot["abst_said"] == 0        # nothing to find and nothing claimed: leave it out of the total
    print("Insufficient  n/a (no such elements here, and none listed)" if none else f"Insufficient  F1 {s['abstain_f1']:.2f}  -> {s['abstain_points']:.1f} / 4")
    print(f"Geometry      {s['geometry']:.6f} / {s['geometry_max']} (qualification metric)")
    print("Confidence    n/a" if s["maximum"] == s["geometry_max"] else f"Confidence    Brier {'n/a' if s['brier'] is None else format(s['brier'], '.3f')}  -> {s['confidence_points']:.1f} / 2")
    print(f"Total         {s['total']:.1f} / {s['maximum']}")


if __name__ == "__main__":
    main()
