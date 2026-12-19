"""Step 3: export frames for manual digitising (blind).

For each repetition in outputs/reps.csv, export 2 frames per side: the minimum before
the peak (start_frame, frame_type = "min") and the peak (peak_frame, frame_type = "peak").
5 reps x 2 sides x 2 = 20 frames per round.

Frames are decoded sequentially exactly as a2_code/knee_pipeline.py does (cap.read() in a
loop, frame_idx = index of the successfully decoded frame), so frame_idx matches
outputs/frames_*.csv. No seeking (the videos can have a variable frame rate). Each frame is
written as a lossless full-resolution PNG with nothing drawn on it.

Two rounds with different random orders: round 1 seed 1, round 2 seed 2.
Keys: manual/key_round{1,2}.csv with code, side, rep, frame_type, frame_idx, t_s.
NO MediaPipe angles are read into the keys or printed (rater blinding).

Usage:
  python scripts/03_export_frames.py              # both sides
  python scripts/03_export_frames.py --side left  # one side only (keys are written either way)
"""
import argparse, math
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "manual"
SEEDS = {1: 1, 2: 2}
MAX_CONSECUTIVE_READ_FAILS = 30  # same idea as a2_code: trailing failures = end of file


def build_frame_list():
    # Only the frame/timing columns are read; the angle columns are never loaded.
    reps = pd.read_csv(ROOT / "outputs/reps.csv",
                       usecols=["side", "rep", "start_frame", "peak_frame", "start_t", "peak_t"])
    rows = []
    for r in reps.itertuples(index=False):
        rows.append(dict(side=r.side, rep=int(r.rep), frame_type="min",
                         frame_idx=int(r.start_frame), t_s=float(r.start_t)))
        rows.append(dict(side=r.side, rep=int(r.rep), frame_type="peak",
                         frame_idx=int(r.peak_frame), t_s=float(r.peak_t)))
    frames = pd.DataFrame(rows).sort_values(["side", "rep", "frame_type"]).reset_index(drop=True)
    assert len(frames) == 20, f"expected 20 frames, got {len(frames)}"
    return frames


def build_keys(frames):
    keys = {}
    for rnd, seed in SEEDS.items():
        order = np.random.default_rng(seed).permutation(len(frames))
        k = frames.iloc[order].reset_index(drop=True)
        k.insert(0, "code", [f"R{rnd}_{i + 1:02d}" for i in range(len(k))])
        keys[rnd] = k
    return keys


def export_side(side, keys):
    targets = {}  # frame_idx -> list of (round, code, expected t_s)
    for rnd, k in keys.items():
        for row in k[k.side == side].itertuples(index=False):
            targets.setdefault(row.frame_idx, []).append((rnd, row.code, row.t_s))
    cap = cv2.VideoCapture(str(ROOT / "videos" / f"{side}.mp4"))
    if not cap.isOpened():
        raise SystemExit(f"cannot open videos/{side}.mp4")
    c_fps = cap.get(cv2.CAP_PROP_FPS)
    nominal_dt_ms = 1000.0 / (c_fps if (c_fps and math.isfinite(c_fps) and c_fps > 0) else 30.0)
    idx, fails, prev_t, written, last = 0, 0, None, [], max(targets)
    t0_ms = None  # a2_code normalises: t = (t - t[0]) / 1000
    while idx <= last:
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            fails += 1
            if fails >= MAX_CONSECUTIVE_READ_FAILS:
                break
            continue
        fails = 0
        t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if not math.isfinite(t_ms) or (prev_t is not None and t_ms <= prev_t):
            t_ms = prev_t + nominal_dt_ms if prev_t is not None else 0.0
        prev_t = t_ms
        if t0_ms is None:
            t0_ms = t_ms
        t_s = (t_ms - t0_ms) / 1000.0
        if idx in targets:
            for rnd, code, t_exp in targets[idx]:
                if abs(t_s - t_exp) > 1e-6:
                    raise SystemExit(f"{side} frame {idx}: decoder t {t_s:.6f} s != key t {t_exp:.6f} s")
                out = MAN / f"round{rnd}_images" / f"{code}.png"
                if not cv2.imwrite(str(out), frame):
                    raise SystemExit(f"failed to write {out}")
                written.append((code, idx, frame.shape[1], frame.shape[0]))
        idx += 1
    cap.release()
    missing = set(targets) - {w[1] for w in written}
    if missing:
        raise SystemExit(f"{side}: frames not decoded: {sorted(missing)}")
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=["left", "right"], default=None)
    args = ap.parse_args()
    frames = build_frame_list()
    keys = build_keys(frames)
    for rnd, k in keys.items():
        (MAN / f"round{rnd}_images").mkdir(parents=True, exist_ok=True)
        k.to_csv(MAN / f"key_round{rnd}.csv", index=False)
    sides = [args.side] if args.side else ["left", "right"]
    for side in sides:
        w = export_side(side, keys)
        sizes = sorted({(a, b) for _, _, a, b in w})
        print(f"[{side}] wrote {len(w)} PNGs (10 frames x 2 rounds), sizes {sizes}")
    print("keys: manual/key_round1.csv, manual/key_round2.csv (20 rows each; "
          "columns code, side, rep, frame_type, frame_idx, t_s; no angles)")
    same = (keys[1].sort_values(["side", "rep", "frame_type"])[["side", "rep", "frame_type", "frame_idx"]].values
            == keys[2].sort_values(["side", "rep", "frame_type"])[["side", "rep", "frame_type", "frame_idx"]].values).all()
    n_same_pos = int((keys[1][["side", "rep", "frame_type"]].values == keys[2][["side", "rep", "frame_type"]].values).all(axis=1).sum())
    print(f"same 20 frames in both rounds: {same}; codes with the same frame in both rounds: {n_same_pos} of 20")


if __name__ == "__main__":
    main()
