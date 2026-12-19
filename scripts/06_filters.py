"""Step 6: privacy filter sweep (Abstract B).

Each condition is the ONLY image MediaPipe Pose sees. Filters, pose settings and the face box come from
Assignment 2 (a2_code/ablation, comparison, anonymization/anonymization_test.py), imported, not copied:
  Pose: static_image_mode=False, model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5,
        one Pose instance per condition (as in A2).
  Face box for blurring: MediaPipe Face Detection (model_selection=1, conf 0.5) on the raw frame,
        largest face, box 1.6 x face, last box held for 15 frames (A2 _face_box, FACE_HOLD_FRAMES).
  Face blur x k: Gaussian blur sigma = k * max(3, box width / 10), then box pixelated to 8 px (A2 k = 1).
  Pixelate N: whole frame reduced to N px on the long side (INTER_AREA), enlarged back (INTER_NEAREST) (A2 _pixelate).
  Background removed / silhouette: MediaPipe Selfie Segmentation model 0, mask > 0.5, grey 128 / mask * 170 (A2).
Angle: A2 calculate_angle on near-leg landmarks (left 23/25/27, right 24/26/28), pixel coordinates, rounded to 2 dp
as in A2 before rep detection. Valid frame: hip, knee and ankle visibility all >= 0.5.

Face leakage, two detectors on the filtered image:
  face_detectable_table3: MediaPipe Face Detection (model_selection=1, conf 0.5), every 3rd frame — the A2 Table 3
        probe (same model family that placed the blur).
  face_yunet: OpenCV YuNet (models/face_detection_yunet_2023mar.onnx; score 0.7, NMS 0.3, top_k 5000), every frame,
        image resized to 1280 px on the long side. Score threshold 0.7, not the model-zoo default 0.9: on raw frames
        (every 25th frame, both videos, 39 frames) YuNet scored the side-view face 0.83-0.93; at 0.9 it found 1 of 39,
        at 0.7 it found 39 of 39. Chosen on raw frames only, before any filtered result was seen.

Usage:
  python scripts/06_filters.py --condition NAME [--side left|right]   # writes outputs/filters/frames/{side}_{NAME}.csv
  python scripts/06_filters.py --timing 150                           # serial timing pass, first 150 frames per side,
                                                                      # one condition at a time (run with nothing else on the CPU)
  python scripts/06_filters.py --merge                                # writes outputs/filters.csv
  python scripts/06_filters.py --list
"""
import argparse, math, platform, subprocess, sys, time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[1]
A2DIR = ROOT / "a2_code" / "ablation, comparison, anonymization"
sys.path.insert(0, str(A2DIR))
import anonymization_test as at                      # noqa: E402
from knee_pipeline import LANDMARK_NAMES, calculate_angle, detect_reps, mp, mp_pose  # noqa: E402

OUT = ROOT / "outputs" / "filters"
FRAMES = OUT / "frames"
YUNET = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_LONG = 1280
YUNET_SCORE = 0.7
VIS_MIN = 0.5

CONDITIONS = {
    "raw": ("raw", None),
    "face_blur_x1": ("face_blur", 1), "face_blur_x2": ("face_blur", 2), "face_blur_x4": ("face_blur", 4),
    "pixelate_384": ("pixelate", 384), "pixelate_256": ("pixelate", 256), "pixelate_192": ("pixelate", 192),
    "pixelate_128": ("pixelate", 128), "pixelate_96": ("pixelate", 96),
    "background_removed": ("background_removed", None),
    "silhouette": ("silhouette", None),
}
# conditions that exist in A2 Table 3 (run 1 column names) -> checked frame by frame at merge
A2_EQUIV = {"raw": "raw", "face_blur_x1": "face_blur", "pixelate_192": "pixelate_192",
            "pixelate_96": "pixelate_96", "background_removed": "background_removed", "silhouette": "silhouette"}


def face_blur(rgb, box, k):
    out = rgb.copy()
    if box is not None:
        x0, y0, x1, y1 = box
        if x1 > x0 and y1 > y0:
            roi = out[y0:y1, x0:x1]
            out[y0:y1, x0:x1] = at._pixelate(cv2.GaussianBlur(roi, (0, 0), k * max(3, (x1 - x0) / 10)), 8)
    return out


def yunet_hit(det, rgb):
    h, w = rgb.shape[:2]
    s = YUNET_LONG / max(h, w)
    img = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (int(round(w * s)), int(round(h * s))),
                     interpolation=cv2.INTER_AREA)
    det.setInputSize((img.shape[1], img.shape[0]))
    _, faces = det.detect(img)
    return int(faces is not None and len(faces) > 0)


def run(side, cond, max_frames=None, out_dir=None):
    kind, param = CONDITIONS[cond]
    h_i, k_i, a_i = LANDMARK_NAMES[side]
    cap = cv2.VideoCapture(str(ROOT / "videos" / f"{side}.mp4"))
    if not cap.isOpened():
        raise SystemExit(f"cannot open videos/{side}.mp4")
    pose = mp_pose.Pose(static_image_mode=False, model_complexity=1,
                        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    probe = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
    face_det = (mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
                if kind == "face_blur" else None)
    seg = (mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)
           if kind in ("background_removed", "silhouette") else None)
    yn = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), YUNET_SCORE, 0.3, 5000)
    rows, times = [], []
    last_box, box_age = None, 10 ** 9
    fails, prev_t, n = 0, None, 0
    try:
        while max_frames is None or n < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                fails += 1
                if fails >= at.MAX_CONSECUTIVE_READ_FAILS:
                    break
                continue
            fails = 0
            t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)   # same timestamp rule as anonymization_test.py
            if not math.isfinite(t_ms) or (prev_t is not None and t_ms <= prev_t):
                t_ms = (prev_t + 1000 / 30) if prev_t is not None else 0.0
            prev_t = t_ms
            times.append(t_ms)
            H, W = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            del frame
            box_used = np.nan
            if kind == "raw":
                img = rgb
            elif kind == "face_blur":
                box = at._face_box(face_det.process(rgb).detections, W, H)
                if box is not None:
                    last_box, box_age = box, 0
                else:
                    box_age += 1
                use_box = last_box if box_age <= at.FACE_HOLD_FRAMES else None
                box_used = int(use_box is not None)
                img = face_blur(rgb, use_box, param)
            elif kind == "pixelate":
                img = at._pixelate(rgb, param)
            else:
                mask_u8 = (seg.process(rgb).segmentation_mask > 0.5).astype(np.uint8)
                if kind == "background_removed":
                    img = np.full_like(rgb, 128)
                    cv2.copyTo(rgb, mask_u8, img)
                else:
                    img = cv2.merge([mask_u8 * 170] * 3)
            t0 = time.perf_counter()
            try:
                lm = pose.process(img).pose_landmarks
            except Exception:
                lm = None
            infer_ms = (time.perf_counter() - t0) * 1000
            r = dict(frame_idx=n, infer_ms=infer_ms, face_box_used=box_used,
                     angle_deg=np.nan, vis_hip=np.nan, vis_knee=np.nan, vis_ankle=np.nan, pose_found=int(lm is not None))
            if lm is not None:
                p = lm.landmark
                r["angle_deg"] = round(float(calculate_angle((p[h_i].x * W, p[h_i].y * H), (p[k_i].x * W, p[k_i].y * H),
                                                              (p[a_i].x * W, p[a_i].y * H))), 2)
                r["vis_hip"], r["vis_knee"], r["vis_ankle"] = p[h_i].visibility, p[k_i].visibility, p[a_i].visibility
            r["face_mp_probe"] = (int(bool(probe.process(img).detections))
                                  if n % at.PRIVACY_SAMPLE_EVERY == 0 else np.nan)
            r["face_yunet"] = yunet_hit(yn, img)
            rows.append(r)
            n += 1
    finally:
        cap.release(); pose.close(); probe.close()
        if face_det: face_det.close()
        if seg: seg.close()
    df = pd.DataFrame(rows)
    df.insert(1, "t_s", (np.array(times) - times[0]) / 1000.0)
    df["valid"] = (df.vis_hip >= VIS_MIN) & (df.vis_knee >= VIS_MIN) & (df.vis_ankle >= VIS_MIN)
    od = Path(out_dir) if out_dir else FRAMES
    od.mkdir(parents=True, exist_ok=True)
    df.to_csv(od / f"{side}_{cond}.csv", index=False)
    print(f"[{side} {cond}] frames {n}, pose found {df.pose_found.mean()*100:.1f}%, valid {df.valid.mean()*100:.1f}%, "
          f"YuNet face {df.face_yunet.mean()*100:.1f}%, median infer {df.infer_ms.median():.1f} ms")


def cpu_model():
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor() or "NOT AVAILABLE"


def mae_manual(mref, side, angle, valid):
    """MAE of the condition's smoothed valid series against the manual reference (Step 5) at the digitised frames
    of this side; only frames where the condition itself is valid are used."""
    if mref is None:
        return dict(mae_vs_manual_deg="NOT AVAILABLE: Step 5 manual reference not done", manual_frames_used=0)
    sm = smooth_valid(angle, valid)
    r = mref[mref.side == side]
    if sm is None:
        return dict(mae_vs_manual_deg="NOT AVAILABLE: fewer than 5 valid frames", manual_frames_used=0)
    use = valid[r.frame_idx.values]
    if use.sum() == 0:
        return dict(mae_vs_manual_deg="NOT AVAILABLE: condition not valid at any digitised frame", manual_frames_used=0)
    err = sm[r.frame_idx.values[use]] - r.manual_ref.values[use]
    return dict(mae_vs_manual_deg=float(np.abs(err).mean()), manual_frames_used=int(use.sum()))


def peak_errors(t, raw_angle, cond_angle, cond_valid):
    """A2 rep detection on the raw series; condition peak = max of its 5-frame-median smoothed valid series."""
    reps, _ = detect_reps(t, raw_angle)
    a = np.where(cond_valid, cond_angle, np.nan)
    ok = np.isfinite(a)
    if ok.sum() < 5 or not reps:
        return reps, [np.nan] * len(reps)
    idx = np.arange(len(a))
    sm = median_filter(np.interp(idx, idx[ok], a[ok]), size=5, mode="nearest")
    errs = []
    for r in reps:
        w = slice(r["start_frame"], r["end_frame"] + 1)
        errs.append(float(sm[w].max()) - r["peak_deg"] if ok[w].sum() >= 5 else np.nan)
    return reps, errs


def timing(n):
    td = OUT / "timing_frames"
    rows = []
    for cond in CONDITIONS:
        for side in ("left", "right"):
            run(side, cond, max_frames=n, out_dir=td)
            d = pd.read_csv(td / f"{side}_{cond}.csv")
            rows.append(dict(side=side, condition=cond, frames_timed=len(d), median_infer_ms_serial=d.infer_ms.median()))
    pd.DataFrame(rows).to_csv(OUT / "timing_serial.csv", index=False)
    print(f"wrote {OUT / 'timing_serial.csv'}")


def smooth_valid(angle, valid):
    """A2 detect_reps smoothing on the valid frames: interpolate gaps, 5-frame median, mode nearest."""
    a = np.where(valid, angle, np.nan)
    ok = np.isfinite(a)
    if ok.sum() < 5:
        return None
    idx = np.arange(len(a))
    return median_filter(np.interp(idx, idx[ok], a[ok]), size=5, mode="nearest")


def merge(manual_ref_path=None, out_path=None):
    cpu = cpu_model()
    mref_p = Path(manual_ref_path) if manual_ref_path else ROOT / "outputs" / "manual_reference.csv"
    mref = pd.read_csv(mref_p) if mref_p.exists() else None
    tser = OUT / "timing_serial.csv"
    tser = pd.read_csv(tser).set_index(["side", "condition"]) if tser.exists() else None
    rows, checks = [], []
    for side in ("left", "right"):
        raw = pd.read_csv(FRAMES / f"{side}_raw.csv")
        t = raw.t_s.values
        yunet_raw_pct = raw.face_yunet.mean() * 100   # detector sensitivity: face found on unfiltered frames
        run1 = pd.read_csv(ROOT / "outputs/step6_repro/run1" / f"{side}_ablation_frames.csv")
        for cond in CONDITIONS:
            f = FRAMES / f"{side}_{cond}.csv"
            if not f.exists():
                rows.append(dict(side=side, condition=cond, note="NOT AVAILABLE: per-frame file missing"))
                continue
            d = pd.read_csv(f)
            assert len(d) == len(raw), f"{side} {cond}: {len(d)} frames vs raw {len(raw)}"
            v = d.valid.values.astype(bool)
            both = v & raw.valid.values.astype(bool)
            err = d.angle_deg.values[both] - raw.angle_deg.values[both]
            reps, perr = peak_errors(t, raw.angle_deg.values, d.angle_deg.values, v)
            pe = np.array(perr, dtype=float)
            row = dict(side=side, condition=cond, frames=len(d),
                       pose_found_pct=d.pose_found.mean() * 100,
                       detection_valid_pct=v.mean() * 100,
                       paired_frames=int(both.sum()),
                       mae_vs_raw_deg=float(np.abs(err).mean()) if both.sum() else np.nan,
                       bias_vs_raw_deg=float(err.mean()) if both.sum() else np.nan,
                       raw_reps=len(reps), reps_with_peak=int(np.isfinite(pe).sum()),
                       peak_err_mean_deg=float(np.nanmean(pe)) if np.isfinite(pe).any() else np.nan,
                       peak_err_abs_mean_deg=float(np.nanmean(np.abs(pe))) if np.isfinite(pe).any() else np.nan,
                       **mae_manual(mref, side, d.angle_deg.values, v),
                       face_detectable_table3_pct=d.face_mp_probe.mean() * 100,
                       face_leakage_yunet_pct=d.face_yunet.mean() * 100,
                       yunet_score_threshold=YUNET_SCORE,
                       yunet_raw_sensitivity_pct=yunet_raw_pct,
                       median_infer_ms=(float(tser.loc[(side, cond), "median_infer_ms_serial"]) if tser is not None
                                        else "NOT AVAILABLE: serial timing pass not run"),
                       median_infer_ms_sweep_parallel=d.infer_ms.median(), cpu=cpu, note="")
            if v.sum() == 0:
                row["note"] = "NOT AVAILABLE: 0 valid frames (pose not detected on this input)"
            elif both.sum() == 0:
                row["note"] = "NOT AVAILABLE: no frames valid in both condition and raw"
            rows.append(row)
            if cond in A2_EQUIV:
                ref = run1[f"angle_{A2_EQUIV[cond]}"].values
                mine = d.angle_deg.values
                nan_mis = int((np.isnan(ref) ^ np.isnan(mine)).sum())
                m = ~np.isnan(ref) & ~np.isnan(mine)
                checks.append(dict(side=side, condition=cond, frames=len(d), nan_pattern_mismatch=nan_mis,
                                   max_abs_diff_vs_a2_script_run1=float(np.abs(ref[m] - mine[m]).max()) if m.any() else 0.0))
    df = pd.DataFrame(rows)
    df.to_csv(Path(out_path) if out_path else ROOT / "outputs" / "filters.csv", index=False)
    ck = pd.DataFrame(checks)
    ck.to_csv(OUT / "check_vs_a2_script.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["side", "condition", "detection_valid_pct", "mae_vs_raw_deg", "peak_err_abs_mean_deg",
            "face_detectable_table3_pct", "face_leakage_yunet_pct", "median_infer_ms", "note"]
    print(df[cols].to_string(index=False))
    print(f"\nCPU: {cpu}")
    print("\nSame-condition check against A2 script run 1 (angle per frame):")
    print(ck.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=list(CONDITIONS))
    ap.add_argument("--side", choices=["left", "right"])
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--manual_ref", default=None, help="tests only: manual reference CSV (default outputs/manual_reference.csv)")
    ap.add_argument("--merge_out", default=None, help="tests only: write the merged table here instead of outputs/filters.csv")
    ap.add_argument("--timing", type=int, default=None, metavar="N")
    ap.add_argument("--max_frames", type=int, default=None, help="smoke tests only; writes to --out_dir")
    ap.add_argument("--out_dir", default=None)
    a = ap.parse_args()
    if a.list:
        print("\n".join(CONDITIONS)); return
    if a.merge:
        merge(a.manual_ref, a.merge_out); return
    if a.timing:
        timing(a.timing); return
    if not a.condition:
        ap.error("give --condition, --merge or --list")
    for side in ([a.side] if a.side else ["left", "right"]):
        run(side, a.condition, a.max_frames, a.out_dir)


if __name__ == "__main__":
    main()
