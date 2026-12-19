"""Step 1: reproduce the Assignment 2 method (a2_code/knee_pipeline.py) and compare numbers.
Imports the A2 functions directly so the settings are identical. Reads video only through
MediaPipe; no frame is saved or shown."""
import sys, json, platform
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "a2_code"))
import knee_pipeline as kp

A2 = {  # values given in STEPS.md
    "left":  dict(frames=504, peak=(165.8, 4.4), rom=(73.8, 6.7), r160=4),
    "right": dict(frames=448, peak=(169.4, 5.7), rom=(71.4, 9.9), r160=5),
}
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
rows_cmp = []
for side in ("left", "right"):
    ex = kp._extract_landmarks(ROOT / "videos" / f"{side}.mp4")
    lms, t, W, H = ex["landmarks"], ex["t"], ex["width"], ex["height"]
    n = len(lms)
    ang_raw, vis_min, _ = kp._leg_series(lms, side, W, H)
    hi, ki, ai = kp.LANDMARK_NAMES[side]
    cols = {k: np.full(n, np.nan) for k in
            ["hip_x","hip_y","knee_x","knee_y","ankle_x","ankle_y","vis_hip","vis_knee","vis_ankle"]}
    for i, lm in enumerate(lms):
        if lm is None: continue
        p = lm.landmark
        for nm, idx in (("hip", hi), ("knee", ki), ("ankle", ai)):
            cols[f"{nm}_x"][i] = p[idx].x * W; cols[f"{nm}_y"][i] = p[idx].y * H
            cols[f"vis_{nm}"][i] = p[idx].visibility
    angle = np.round(ang_raw, 2)                      # A2 rounds to 2 dp before rep detection
    reps, smooth = kp.detect_reps(t, angle)           # A2: 5-frame median, prom 30, 1 s apart
    valid = (cols["vis_hip"] >= 0.5) & (cols["vis_knee"] >= 0.5) & (cols["vis_ankle"] >= 0.5)
    df = pd.DataFrame({"frame_idx": np.arange(n), "t_s": t, **cols, "valid": valid,
                       "angle_deg": angle, "angle_smooth_deg": smooth})
    df.to_csv(OUT / f"frames_{side}.csv", index=False)

    pk = kp._stats([r["peak_deg"] for r in reps]); rm = kp._stats([r["rom_deg"] for r in reps])
    n160 = sum(r["peak_deg"] >= 160 for r in reps)
    a = A2[side]
    new = {"Frames": n, "Peak mean": pk["mean"], "Peak SD": pk["sd"],
           "ROM mean": rm["mean"], "ROM SD": rm["sd"], "Reps": len(reps), "Reps >=160": n160}
    old = {"Frames": a["frames"], "Peak mean": a["peak"][0], "Peak SD": a["peak"][1],
           "ROM mean": a["rom"][0], "ROM SD": a["rom"][1], "Reps": 5, "Reps >=160": a["r160"]}
    for k in new:
        rows_cmp.append(dict(side=side, value=k, a2=old[k], new=new[k], diff=round(new[k]-old[k], 4)))
    # extra diagnostics
    a2csv = pd.read_csv(ROOT / "a2_code/outputs" / f"Sagital_{side}" / f"Sagital_{side}_knee_angle_data.csv")
    m = min(len(a2csv), n)
    print(f"[{side}] decoded frames {n} (container says {ex['container_frame_count']}), "
          f"max |angle - A2 csv angle| = {np.nanmax(np.abs(a2csv.knee_angle_deg.values[:m]-angle[:m])):.4f} deg, "
          f"max |t diff| = {np.max(np.abs(a2csv.time_s.values[:m]-t[:m])):.4f} s")
    print(f"[{side}] frames pose missing: {int(np.isnan(angle).sum())}; frames with any vis<0.5: {int((~valid).sum())} "
          f"({(~valid).mean()*100:.1f}%); read failures {ex['read_failures']}")
    print(f"[{side}] reps:", [(r['start_frame'], r['peak_frame'], r['end_frame'], r['peak_deg'], r['rom_deg']) for r in reps])

cmp = pd.DataFrame(rows_cmp)
cmp.to_csv(OUT / "baseline_comparison.csv", index=False)
print("\n", cmp.to_string(index=False))
bad = cmp[cmp["diff"].abs() > 0.5]
print("\nRESULT:", "ALL within 0.5 deg and counts equal" if bad.empty else f"MISMATCH in {len(bad)} rows")
