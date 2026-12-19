# Manual digitising protocol (Step 4)

The rater clicks. This sheet contains no MediaPipe angles.

## Before you start (checklist)

- [ ] Rater decided: a second rater, or the first rater for both rounds (then report as a limitation).
- [ ] Rater has NOT opened `manual/key_round1.csv`, `manual/key_round2.csv`, anything in `outputs/`, or Figure A/B.
- [ ] Fiji or ImageJ installed (macOS). Free; runs locally. Nothing is uploaded.
- [ ] Hip and knee tie-break rules below agreed and written down BEFORE round 1. Do not change them for round 2.
- [ ] Quiet 30 to 40 minutes for all 20 frames in one sitting.
- [ ] Round 1 date and time written here: ______________________
- [ ] Round 2 not before (round 1 + 48 h): ______________________

## Landmark rule (fixed for both rounds)

Near leg only: the leg closest to the camera, the one in front of the other leg.

| Click | Landmark | Where to click on these frames |
|---|---|---|
| 1 | Hip | Thigh axis point (see tie-break H) |
| 2 | Knee: lateral knee joint line | **Must be the second click.** Black leggings hide the joint line. See tie-break K. |
| 3 | Ankle: lateral malleolus | The bony bump on the outside of the ankle, just below the legging hem and above the heel. On the near foot, not the far heel behind it. |

### Tie-breaks (student to confirm or change before round 1)

- **H (thigh axis).** The angle uses only the thigh direction, so the hip click must lie on the thigh's long axis. Find the midline of the thigh (halfway between its upper and lower edges). Click on that midline at the tunic edge, the most proximal place where both thigh edges are still clearly visible. Do not guess under the tunic.
- **K (knee, the vertex).** Click midway between the front edge (over the kneecap) and the back edge (the crease behind the knee), at the level where the top contour bends. Take most care with the front-to-back midpoint, because an error there changes the angle most. On extended frames, use the small step in the contour over the kneecap to find the level.
- **A (ankle).** If the legging hem covers part of the malleolus, click the centre of the visible bump at the hem edge. If the far foot overlaps, click on the near foot only.

## ImageJ / Fiji sequence

1. Analyze > Set Measurements. Tick **Display label**. Click OK.
2. File > Import > Image Sequence. Choose `manual/round1_images`. Tick **Use virtual stack** (the 20 frames are 2160 x 3840 px; a virtual stack avoids running out of memory). OK. The stack opens in order R1_01 ... R1_20.
3. Zoom so the whole near leg is on screen (`+` / `-`; hold the space bar and drag to pan).
4. Select the **Angle tool** in the toolbar.
5. Frame R1_01: click hip, then knee, then ankle. The third click finishes the angle. You can drag any of the three handles to adjust before recording.
6. Press **m** to record. One row appears in the Results window.
7. Move the slider (or press `>`) to the next frame. Repeat steps 5 and 6 for all 20 frames.
8. Check the Results window has exactly 20 rows, one per frame, labels R1_01 ... R1_20 in order. If you recorded a wrong one, select that row in Results, Edit > Clear, and re-measure that frame.
9. In the Results window: File > Save As > `manual/round1_results.csv`.
10. Do not save the images or any overlay. Close without saving.
11. After at least 48 hours: repeat with `manual/round2_images`, save `manual/round2_results.csv`. Do not look at round 1 results first.
