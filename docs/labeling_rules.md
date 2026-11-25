# Labeling rules

Version 1 written before labeling started. Any changes go in the "Changes log" at the bottom, with the date and why.

## Class

One class: `screw`.
Definition: metal machine screw, M3 to M8, 8 to 50 mm long, with a head and a straight threaded shank with a flat end.

## Rules

| # | Situation | Decision | Reason |
|---|-----------|----------|--------|
| 1 | Box tightness | Touch the outermost edge of head and tip | Tight boxes give the model a clean, consistent target. |
| 2 | Partly hidden screw | Label only if head and thread are all visible |
| 3 | Blurry screw | Label if head and thread are distinguishable |
| 4 | Very tiny screw | Label if the box is at least [N] px wide in the original image |
| 5 | Touching or overlapping screws | One box per screw, boxes may overlap |
| 6 | Pile where screws can't be separated | Box all under class "pile" |
| 7 | Screw in wood, or with a nut sitting on it | Label only if head and thread are visible |
| 8 | Nails, nuts, washers, paperclips, pens, keys, coins | No box (not a screw) |
| 9 | Screw cut off by the image edge | Label only if head and thread are visible |
| 10 | Upright screw seen end-on (only a round head visible) | No Box |

## Quality checks

- Labeling happens in scene order, so lighting and surface stay consistent.
- After labeling each scene, view 3 random images with their boxes drawn and check for missing or loose boxes.
- If I'm unsure about a case, I apply the closest rule above and add it to the edge-case log below.

## Edge-case log

| Date | Image | What was unclear | What I decided |
|------|-------|------------------|----------------|
| | | | |

## Changes log

| Date | Rule changed | From -> to | Images affected |
|------|--------------|-----------|-----------------|
| | | | |