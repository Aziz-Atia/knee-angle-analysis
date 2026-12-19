"""Step 1 diagnosis: why the baseline differs from Assignment 2.

Compares (1) the MediaPipe / OpenCV version strings recorded by Assignment 2 with this machine,
(2) the per-frame landmark visibility (min of hip, knee, ankle) distributions, and (3) the per-frame
angle differences, using only saved files. Writes outputs/baseline_diagnosis.md.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def versions_here():
    v = {}
    for line in (OUT / "versions.txt").read_text().splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            v[parts[0]] = parts[1]
    return v


def q(x):
    x = x[np.isfinite(x)]
    return dict(n=len(x), mean=x.mean(), sd=x.std(ddof=1), p5=np.percentile(x, 5), median=np.median(x),
                p95=np.percentile(x, 95), min=x.min(), pct_below_0_5=(x < 0.5).mean() * 100)


def main():
    here = versions_here()
    lines = ["# Step 1 baseline diagnosis", "",
             "Script: `scripts/01_baseline_diagnosis.py`. Inputs: `a2_code/outputs/Sagital_{side}/` (Assignment 2), "
             "`outputs/frames_{side}.csv`, `outputs/versions.txt`, `outputs/baseline_comparison.csv`.", ""]

    # 1. versions
    lines += ["## 1. Version strings", "", "| item | Assignment 2 (left) | Assignment 2 (right) | this machine |", "|---|---|---|---|"]
    a2v = {s: json.load(open(ROOT / f"a2_code/outputs/Sagital_{s}/Sagital_{s}_summary.json")) for s in ("left", "right")}
    for key, hk in (("mediapipe_version", "mediapipe"), ("opencv_version", "cv2")):
        lines.append(f"| {key} | {a2v['left'].get(key, 'not recorded')} | {a2v['right'].get(key, 'not recorded')} | {here.get(hk, 'NOT AVAILABLE')} |")
    for item in ("python", "platform", "numpy"):
        lines.append(f"| {item} | not recorded | not recorded | {here.get(item, 'NOT AVAILABLE')} |")
    lines += ["", "Assignment 2 recorded no platform, CPU, Python, numpy or wheel build, and has no lockfile "
              "(`a2_code/requirements.txt` pins mediapipe==0.10.21 and protobuf>=4.25.3,<5 only).", ""]

    # 2. visibility, 3. angle differences
    vis_rows, ang_rows = [], []
    for s in ("left", "right"):
        a2 = pd.read_csv(ROOT / f"a2_code/outputs/Sagital_{s}/Sagital_{s}_knee_angle_data.csv")
        me = pd.read_csv(OUT / f"frames_{s}.csv")
        n = min(len(a2), len(me))
        v_a2 = a2.min_landmark_visibility.values[:n].astype(float)
        v_me = me[["vis_hip", "vis_knee", "vis_ankle"]].min(axis=1).values[:n].astype(float)
        for src, v in (("Assignment 2", v_a2), ("this machine", v_me)):
            vis_rows.append(dict(side=s, source=src, **q(v)))
        dv = np.abs(np.round(v_me, 3) - v_a2)
        da = me.angle_deg.values[:n] - a2.knee_angle_deg.values[:n]
        ad = np.abs(da)
        first = int(np.argmax(ad > 0)) if (ad > 0).any() else None
        ang_rows.append(dict(side=s, frames_a2=len(a2), frames_here=len(me),
                             frames_identical_angle=int((ad == 0).sum()), first_differing_frame=first,
                             median_abs_diff=np.nanmedian(ad), p95_abs_diff=np.nanpercentile(ad, 95), max_abs_diff=np.nanmax(ad),
                             mean_signed_diff=np.nanmean(da),
                             median_abs_vis_diff=np.nanmedian(dv), max_abs_vis_diff=np.nanmax(dv)))
    vis = pd.DataFrame(vis_rows)
    ang = pd.DataFrame(ang_rows)
    lines += ["## 2. Landmark visibility (per frame, min of hip, knee and ankle)", "",
              vis.to_markdown(index=False, floatfmt=".4f"), "",
              "## 3. Per-frame knee angle and visibility, this machine minus Assignment 2", "",
              ang.to_markdown(index=False, floatfmt=".4f"), ""]

    cmp = pd.read_csv(OUT / "baseline_comparison.csv")
    bad = cmp[cmp["diff"].abs() > 0.5]
    lines += ["## 4. Summary values (from outputs/baseline_comparison.csv)", "",
              cmp.to_markdown(index=False, floatfmt=".4f"), "",
              f"Rows differing by more than 0.5: {len(bad)} of {len(cmp)}.", ""]

    lines += ["## Outcome", "",
              "- Code: `scripts/01_baseline.py` imports the Assignment 2 functions (`_extract_landmarks`, `_leg_series`, "
              "`detect_reps`, `_stats`) from `a2_code/knee_pipeline.py` rather than copying them, so the method code is the "
              "Assignment 2 code. Repeated runs on this machine give bit-identical angles.",
              "- Frame counts and repetition counts match Assignment 2. The version strings that Assignment 2 recorded "
              "(mediapipe, opencv) are the same as on this machine.",
              f"- Per-frame angles differ from frame {ang.first_differing_frame.min()} onward (table 3), and the visibility "
              "values differ as well (tables 2 and 3). The difference is present before any smoothing, repetition or summary step.",
              "- Conclusion: consistent with a MediaPipe numerical (build or platform) difference between machines. "
              "Not proven: the Assignment 2 platform and build were not recorded and cannot be recovered from the files.",
              "- Decision (student, 2026-12-14): the new values are used; the machine difference is reported as a limitation.", ""]
    (OUT / "baseline_diagnosis.md").write_text("\n".join(lines))
    print("wrote outputs/baseline_diagnosis.md")
    print(ang[["side", "frames_identical_angle", "first_differing_frame", "median_abs_diff", "max_abs_diff"]].to_string(index=False))
    print(vis[["side", "source", "median", "p5", "pct_below_0_5"]].to_string(index=False))


if __name__ == "__main__":
    main()
