# 3D Geometry Intern · Take-home assignment

**Contineu** · [sahil@contineu.ai](mailto:sahil@contineu.ai) · Version 2.1  
**Due Tuesday 5 January 2027 at 11:59 pm IST**

## The problem

A building model says where the walls should be. A 3D scan shows what is really there. The two often disagree, sometimes because the model is wrong and sometimes because the scan is noisy or incomplete.

**Write a program that compares the two and lists the smallest set of edits that makes the model correct.** Where the scan can't settle the question, your program should say so instead of guessing.

## Internship details

This is a **remote** internship with a stipend of **₹25,000 per month**. We expect **at least 20 hours per week for a minimum of three months**.

Before starting the assignment, please reply to the invitation with your earliest start date and the number of hours you can commit each week.

## Time and scope

Budget **6–8 hours in total**, including the report. Partial solutions are welcome. If you run out of time, tell us what you left out and why.

## What you get

The `practice` folder has five cases with answer keys. Use the keys to evaluate your predictions. We use the included `score.py` for evaluation.

**Your solution must generalise to unseen buildings.** For each case, derive predictions from the supplied scan and model alone. You may use public datasets for development and the practice keys to check your results. Do not hardcode predictions, match a case to a known floor plan or use an answer key, original scan or reference model for that building to generate edits or decide when to flag insufficient evidence.

| File | Contents |
|---|---|
| `scan.ply` | Point cloud of one floor: position and normal per point, no labels. Normals face into the room. |
| `model.json` | Walls, some of them wrong |
| `answer.json` | The correct edits (practice cases only) |

Units are metres, and Z is up.

```json
{
  "walls": [
    {"id": "w01", "start": [0.0, 0.0], "end": [4.2, 0.0],
     "thickness": 0.10, "height": 2.5, "anchor": true}
  ]
}
```

`start` and `end` are the ends of the wall's centreline.

## What can be wrong

| Error | Meaning |
|---|---|
| Shifted wall | The wall exists, but is offset sideways from its true position |
| Extra wall | In the model, but not in the building |
| Missing wall | In the building, but not in the model |

A case can have many errors or none.

## Rules you can rely on

1. **The scan and model share one coordinate system.** Each case has at least two non-parallel walls marked `"anchor": true`. Their positions in the model are correct.
2. **Real wall shifts are 100–300 mm.** This describes the true shift. The observed offset can be smaller or larger because of scan drift.
3. **Rooms in the scan can drift.** A whole room can be out of place by up to about 60 mm, and slightly rotated. If all of a room's walls are off by the same small amount, the scan drifted and the model is fine.
4. **Wall thickness and height in the model are correct.** Many walls were scanned from one side only.
5. **Doors, windows and openings are not in the model.** A wall in the model runs straight across them. An opening, a closed door or a window is not an error.
6. **Furniture, built-in wardrobes, curtains and clutter are in the scan.** They are not errors either.
7. **Small features don't count.** Columns, niches, boxed-in pipes and walls shorter than 0.8 m are never errors, and some are missing from the model.
8. **The strip of wall above an opening is not a missing wall.**
9. **Some scanned surfaces are false.** A wall scanned twice can show up as two surfaces 60–90 mm apart; the more complete one is correct. A mirror can show a copy of the room behind a wall.

## What your program outputs

```json
{
  "edits": [
    {"op": "move_wall", "id": "w07", "offset": 0.14, "confidence": 0.92},
    {"op": "delete_wall", "id": "w11", "confidence": 0.80},
    {"op": "add_wall", "start": [1.0, 2.0], "end": [3.5, 2.0],
     "thickness": 0.10, "confidence": 0.75}
  ],
  "insufficient_evidence": [
    {"id": "w12", "reason": "neither side of this wall was scanned"}
  ]
}
```

- `offset` is the sideways shift to apply. Positive is to the left when facing from `start` to `end`.
- Report a shifted wall as one `move_wall`, not a delete plus an add.
- Don't report neighbouring walls that only need trimming or extending to meet a moved wall.
- `confidence` is your estimate, from 0 to 1, that the edit is correct.
- For a missing wall, report the part the scan supports, running straight across openings. If you can see only one side, assume a thickness of 0.10 m. Thickness itself isn't scored.
- **First check for a shift.** A wall may have little support at its modelled position because the whole wall is offset. Look for the same wall nearby before deciding to delete or flag it.
- **Delete a wall** only if the scan provides positive evidence that it is absent. For example, floor and ceiling points may continue across the proposed wall along most of its length, with good coverage on both sides. A doorway or a gap in the points alone is insufficient.
- **Flag insufficient evidence** when almost none of a wall is visible (roughly under 10% of its length) and coverage is too limited to establish that the wall is absent. Give a reason. Partly observed walls that are too unclear to judge are excluded from scoring.
- **Use each model wall ID at most once across both lists.** The first valid edit takes priority over a flag on the same ID. Subsequent edits or repeated flags count as incorrect. An added wall has no existing ID.

- **Leaving an element out of both lists means you believe the scan supports it as drawn.**

### How edits are matched

| Edit | Tolerance |
|---|---|
| `move_wall` | Within 40 mm of the true position, not the drifted one |
| `delete_wall` | Correct wall `id` |
| `add_wall` | Predicted midpoint within 100 mm of the true centreline, direction within 5°, projected interval intersection over union of at least 70% |

## How we run it

```
python run.py --scan scan.ply --model model.json --out edits.json
```

- Linux, Python 3.11 or newer, CPU only, 16 GB RAM
- Up to 5 minutes per case
- **No network access**, so your program can't call a hosted model while it runs

Cases 01–04 use adapted apartment data. Case 05 is synthetic. The private evaluation uses unseen synthetic layouts with variations in room shape, ceiling height (up to 4 m), coverage, clutter, drift and false surfaces. Apply the same rules and program to every case. A correct result can have two empty lists.

## Score your work

Run these commands from the folder containing this brief. Create the results folder for each case first.

```sh
python run.py --scan practice/case_01/scan.ply --model practice/case_01/model.json --out results/case_01/edits.json
python score.py --case practice/case_01 --edits results/case_01/edits.json
```

Repeat the first command for the other four cases. Then run `python score.py --cases practice --results results`. Missing or unreadable predictions count as empty outputs. The scorer pools counts across cases before calculating the score. Each true edit can match once.

| Component | Points | Calculation |
|---|---:|---|
| Edits | 14 | 14 × F0.5, which weights precision more heavily than recall |
| Insufficient evidence | 4 | 4 × F1 on the wall IDs you flag |
| Confidence | 2 | 2 × F0.5 × max(0, 1 − 4 × Brier) |

Brier is the mean squared difference between each scored edit's confidence and its outcome (1 for correct, 0 for wrong). Missing or invalid confidence defaults to 0.5. With no correct edits you earn zero confidence points.

**Qualification uses the pooled geometry score only** (edit points plus insufficient-evidence points, up to 18). Your unrounded geometry score on the private cases must exceed the reference on those same cases. A tie does not qualify. Confidence contributes to the reported total out of 20 and helps us discuss calibration. It cannot change qualification.

When neither side lists scored insufficient-evidence IDs, the scorer omits those four points. If there are no expected or submitted edits, a valid result with both lists earns all 14 edit points and the two confidence points are omitted. A fully observed, unchanged case with two empty lists therefore scores 14/14 on its own. A missing or malformed result cannot earn that clean-case credit. Every private case needs a readable output with both lists.

### Practice reference

Our reference scores **13.88/18 for geometry** and **14.7/20 overall** across all five practice cases. These are practice results. The private benchmark is scored separately.

| Practice cases | Edit precision | Edit recall | F0.5 | Insufficient-evidence F1 | Brier |
|---|---:|---:|---:|---:|---:|
| 01–05 pooled | 0.91 | 0.40 | 0.72 | 0.93 | 0.108 |

## What to submit

**Submit your work in a private GitHub repository only.** Invite [sahil@contineu.ai](mailto:sahil@contineu.ai) to the repository and email the repository link to the same address by the deadline. Include both items below in the repository.

1. **Runnable code and a README.** Pin dependencies, include setup steps and give the exact commands to reproduce your results.
2. **A report of up to three pages.** Use a compact table or annotated crop wherever it makes the evidence easier to inspect.

### What the report should show

- **Your decision rule.** Give the geometry or mathematics behind one important decision. State the assumptions, units and thresholds. Explain how you assign confidence.
- **Results and one controlled experiment.** Include all five cases and the pooled result. Change one assumption, threshold or component while keeping the rest fixed. Show before and after numbers and explain one specific prediction that changed or why none did.
- **Two important failures.** Give the case and wall ID or coordinates, prediction, expected result and likely cause. Support each diagnosis with a measurement, plot or small reproducible test. If you have fewer than two errors, use a controlled perturbation to find a limit and label it as synthetic.
- **An alternative and its trade-off.** Explain what you tried or rejected, why and what evidence would change your mind.
- **Generalisation.** Identify the assumption most likely to break on a new building or scanner. Say how you would detect that failure and what you would test next.
- **AI use.** State which tools you used, what they contributed and how you independently checked a consequential result. If you used none, say so.

**Optional research question** · Within the same page limit, describe two physically different floor layouts that would produce indistinguishable observations under the scanning conditions above. What prevents your algorithm from choosing between them? What extra observation would resolve the ambiguity?

## AI tools and other resources

You may use AI assistants, open-source libraries and papers while building. Tell us which existing projects you built on. You need to understand your code well enough to debug and change it live.

For more data, try the [HoloLens 2 apartment dataset](https://zenodo.org/records/24345251) (CC BY 4.0). Some reference walls sit several centimetres from the scan. Don't treat them as perfect ground truth.

## How we assess it

| Part | How it counts |
|---|---|
| Private cases, including knowing when evidence is insufficient | Qualifying step only. Beat the reference on pooled private geometry points. |
| Report and code | 25% of the assignment evaluation |
| Assignment discussion | 75% of the assignment evaluation |

Wrong edits cost more than missed ones. A small, correct set of edits beats a long list of guesses.

## Interview process

Shortlisted candidates progress through three rounds.

1. **Assignment discussion (30 minutes total).** Spend 10 minutes walking us through your approach, 15 minutes investigating one unfamiliar case and 5 minutes explaining your findings. You may use AI tools during the 15-minute investigation. The opening and closing discussions are without AI. We assess your reasoning even if you leave the fix unfinished.
2. **Technical interview.** We'll discuss machine learning fundamentals, mathematical reasoning, problem-solving and your previous projects.
3. **Culture fit.** We'll talk about collaboration, ownership, working style and what you want from the internship.

## Your work stays yours

We use your submission only to assess your application. We won't use your code in our products.
