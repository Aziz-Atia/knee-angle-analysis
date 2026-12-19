# Steps to get the numbers for the abstracts

Abstract A (ISBS 2027): left and right knee asymmetry.
Abstract B (ISB 2027): privacy filters before pose estimation.
Do one step at a time. After each step, show the summary and stop.

---

## Step 0: Set up

1. Create a virtual environment `.venv` with Python 3.11 (use 3.12 if 3.11 is not installed).
2. Install: `mediapipe==0.10.21 opencv-python numpy pandas scipy matplotlib pingouin`.
3. If `a2_code/` needs other packages, install them too.
4. Write `outputs/versions.txt`.
5. Create `.gitignore` so that videos, frames and images are never committed.
6. Check that `videos/left.mp4` and `videos/right.mp4` exist. Print frame count, duration and resolution for each. Look at one frame from each video and confirm it is a sagittal view of the correct leg, then log that in `outputs/versions.txt`.

---

## Step 1: Reproduce Assignment 2 (baseline check)

Script: `scripts/01_baseline.py`

1. Run the Assignment 2 method on both videos.
2. Save one per-frame CSV per side: `outputs/frames_left.csv`, `outputs/frames_right.csv`.
   Columns: `frame_idx, t_s, hip_x, hip_y, knee_x, knee_y, ankle_x, ankle_y, vis_hip, vis_knee, vis_ankle, valid, angle_deg, angle_smooth_deg`.
3. Compare with the Assignment 2 values:

| Value | Left | Right |
| --- | --- | --- |
| Frames | 504 | 448 |
| Peak extension (mean +- SD) | 165.8 +- 4.4 | 169.4 +- 5.7 |
| Range of motion (mean +- SD) | 73.8 +- 6.7 | 71.4 +- 9.9 |
| Repetitions reaching 160 deg | 4 of 5 | 5 of 5 |

4. Print a table: Assignment 2 value, new value, difference.
5. STOP if any difference is more than 0.5 deg or the counts differ. Find the cause and explain it before you continue. Compare the MediaPipe version string and the landmark visibility distributions against the Assignment 2 environment before assuming a code fault. Record the outcome in `outputs/baseline_diagnosis.md`. If the code is confirmed correct and only the build differs, report it as a machine difference and carry on with the new values.

---

## Step 2: Asymmetry measures (Abstract A)

Script: `scripts/02_asymmetry.py` (uses the Step 1 CSV files)

1. For each repetition, save to `outputs/reps.csv`:
   `side, rep, start_frame, peak_frame, end_frame, start_t, peak_t, end_t, min_before_deg, peak_deg, rom_deg, deficit_deg, peak_ext_vel_deg_s, time_to_peak_s, duration_s, reached_160`.
   - `deficit_deg` = 180 - peak_deg.
   - `peak_ext_vel_deg_s` = largest positive angular velocity between the minimum and the peak. Use the smoothed angle and central differences with the real timestamps.
2. Save `outputs/summary_A.csv` with one row per measure (peak, ROM, deficit, peak velocity, time to peak, duration):
   `measure, left_mean, left_sd, right_mean, right_sd, abs_diff, LSI_pct`.
   - LSI_pct = (lower mean / higher mean) x 100. For deficit, time to peak and duration, where a lower value is better, use (lower / higher) x 100 and add a note.
3. Save `outputs/curves.csv`: each repetition from its start minimum to its end minimum, resampled to 101 points (0 to 100%).
4. Figure `outputs/figures/figure_A_curves`: x = % of repetition, y = knee angle (deg). Left mean = solid line, right mean = dashed line, each with a light grey +- SD band. Dotted horizontal line at 160 deg. Legend. 300 dpi.
5. Print summary_A.csv.

---

## Step 3: Export frames for manual digitising

Script: `scripts/03_export_frames.py`

1. For each repetition on each side, export 2 frames: the peak frame and the minimum frame before the peak. That is 5 reps x 2 sides x 2 = 20 frames.
2. Read each exact frame by its `frame_idx` and save it as PNG at full resolution. No skeleton, no lines, no text on the image.
3. Make two rounds with different random orders (fixed random seeds 1 and 2):
   - `manual/round1_images/R1_01.png` ... `R1_20.png`
   - `manual/round2_images/R2_01.png` ... `R2_20.png`
4. Save the keys: `manual/key_round1.csv`, `manual/key_round2.csv` with `code, side, rep, frame_type, frame_idx, t_s`. Do not put MediaPipe angles in the key files, and do not print them, so the rater stays blind.
5. Open the 20 round 1 images and list any that are blurred, cropped, or where the knee or ankle is not clearly visible. Say which frame codes need re-exporting.

---

## Step 4: Manual digitising (the rater clicks)

Tool: ImageJ or Fiji (free, runs on macOS). Kinovea runs only on Windows.

1. Before any clicking, do the prep: print the checklist, state the landmark rule below, and set out the ImageJ sequence step by step.
2. Look at the first three frames the student is about to digitise. Confirm the hip, knee and ankle are each identifiable, and say what to click.
3. When the student reports their first three readings, check each against the frame and flag any that look off by more than about 5 deg, with the reason.
4. Then let the student continue alone. Do not print MediaPipe angles at any point.

ImageJ sequence:
1. Analyze > Set Measurements. Tick "Display label". Click OK.
2. File > Import > Image Sequence. Select `manual/round1_images`. This opens all 20 frames as one stack.
3. Select the Angle tool (toolbar). For each frame: click the hip, then the knee, then the ankle. The knee MUST be the second click. Press `m` to record the angle.
4. Use the slider to go to the next frame. Repeat for all 20 frames.
5. In the Results window: File > Save As > `manual/round1_results.csv`.
6. Wait at least 48 hours. Do round 2 the same way with `manual/round2_images`, and save `manual/round2_results.csv`.
7. Use the same landmark rule every time. Write it down, for example: hip = greater trochanter, knee = lateral knee joint line, ankle = lateral malleolus.

---

## Step 5: Agreement with manual digitising (Abstract A and B)

Script: `scripts/05_agreement.py` (run after both rounds exist)

1. Read the two ImageJ result files. Match each row to the key by the image name in the Label column. ImageJ gives the angle between the two lines (0 to 180 deg), which is the same as our knee angle.
2. Intra-rater: round 1 against round 2. Report n, mean difference, mean absolute difference, and ICC(3,1) with 95% CI (pingouin).
3. Reference = mean of round 1 and round 2.
4. Bland-Altman, MediaPipe (smoothed angle at the same frame_idx) against the reference: n, bias, SD of differences, 95% limits of agreement (bias +- 1.96 SD). Report for all points, for peaks only and for minima only.
5. LSI of peak extension from the manual reference.
6. Save `outputs/agreement.csv`.
7. Figure `outputs/figures/figure_bland_altman`: x = mean of the two methods, y = MediaPipe minus manual. Solid line = bias, dashed lines = limits. Circle = left, triangle = right. 300 dpi.

---

## Step 6: Privacy filter sweep (Abstract B)

Script: `scripts/06_filters.py`

1. First, use the Assignment 2 filter code to reproduce Assignment 2 Table 3 (face blur, pixelation 192 px and 96 px, background removal, silhouette). Print new against old. STOP if the values do not agree, and explain why.
2. Then test these conditions on both videos:
   - raw (no filter)
   - face blur at 3 strengths: the Assignment 2 kernel, 2 x and 4 x that kernel
   - pixelation at 384, 256, 192, 128 and 96 px (use the Assignment 2 definition of "pixelated to N px")
   - background removal (Assignment 2 method)
   - silhouette (Assignment 2 method)
3. For each condition and side, report:
   - detection rate (% of frames with a valid near-knee angle)
   - MAE against raw (frames where both are valid)
   - mean peak error against raw (per repetition)
   - MAE against the manual reference at the digitised frames (only if Step 5 is done, else NOT AVAILABLE)
   - face leakage: % of frames in which a face detector still finds a face. Use a DIFFERENT face detector from the one that placed the blur (for example OpenCV YuNet or a Haar cascade). Write which one you used.
   - median inference time per frame (ms) and the CPU model
4. Save `outputs/filters.csv`.
5. Figure `outputs/figures/figure_B_tradeoff`: x = face leakage (%), y = MAE against raw (deg). One marker shape per filter type, one point per strength level, labelled. Add the post-pose skeleton point at (0, 0). Average the two sides, or one panel per side. 300 dpi.

---

## Step 7: Results sheet

Script: `scripts/07_results_sheet.py`

Write `outputs/RESULTS_FOR_ABSTRACTS.md` with every number from Steps 1 to 6, in plain tables:

- Methods details: versions, CPU, number of frames, number of repetitions, number of digitised points, filter levels tested, face detector used.
- Abstract A: summary_A.csv values (mean +- SD, LSI), Bland-Altman results, intra-rater results.
- Abstract B: the full filters.csv table.
- A list of any value that is NOT AVAILABLE, with the reason.

No interpretation. Numbers and plain descriptions only.