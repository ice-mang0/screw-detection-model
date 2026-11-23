# Labeling rules

Version 1 written before labeling started. Any changes go in the "Changes log" at the bottom, with the date and why.

## Class

One class: `screw`.
Definition: metal machine screw, M3 to M8, 8 to 50 mm long, with a head and a straight threaded shank with a flat end.

## Rules

| # | Situation | Decision | Reason |
|---|-----------|----------|--------|
| 1 | Box tightness | Touch the outermost edge of head and tip | Tight boxes give the model a clean, consistent target. |
| 2 | Partly hidden screw | Label if it looks like a screw at first glance | A quick visual test is fast enough to apply consistently across hundreds of images. |
| 3 | Blurry screw | Label if I can still tell it is a screw at a glance | Only screws that are recognizable as screws should be labeled, so blurry non-screw objects are not taught as screws. |
| 4 | Very tiny screw | Label if the box is at least [N] px wide in the original image | Screws smaller than [N] px are barely visible or recognizable as screws. |
| 5 | Touching or overlapping screws | One box per screw, boxes may overlap | One box per screw keeps labels matching the per-screw count the app reports. |
| 6 | Pile where screws can't be separated | Box each distinguishable screw in a pile | Labels match the per-screw count. Screws I cannot separate stay unlabeled, so I will avoid dense piles in photos. (draft) |
| 7 | Screw driven into wood, or with a nut sitting on it | Label if distinguishable as a screw, including with a nut on it while the screw is still visible | These are still screws, and the app should find them in real scenes. (draft) |
| 8 | Nails, nuts, washers, paperclips, pens, keys, coins | No box (not a screw) | Brief lists these as non-screws. |
| 9 | Screw cut off by the image edge | Label if it looks like a screw at first glance | If too much is cut off, it is no longer recognizable as a screw. |
| 10 | Upright screw seen end-on (only a round head visible) | Label if distinguishable as a screw | A screw is a screw in any orientation. Risk: end-on heads look like nuts or buttons, so I will log these cases to stay consistent. (draft) |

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