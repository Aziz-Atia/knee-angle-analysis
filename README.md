# Knee-angle analysis code: asymmetry and privacy filters

Code for two conference abstracts on markerless sagittal knee-angle measurement with MediaPipe Pose:
left/right asymmetry with agreement against manual digitising, and the effect of privacy filters applied
before pose estimation.

This repository holds code and the digitising protocol only. It contains no videos, frames, images or
per-frame data. The recordings are not shared.

## Contents
- `scripts/`: the analysis, one script per step (`00` to `07`). `STEPS.md` describes each step and its outputs.
- `a2_code/`: the earlier pipeline that the scripts import for the fixed method (angle calculation,
  repetition detection, filter functions). Its method is used unchanged.
- `protocol/DIGITISING_PROTOCOL.md`: landmark rule, tie-breaks and ImageJ sequence for the manual reference.

## Fixed method
- MediaPipe Pose 0.10.21 (`mp.solutions.pose`), model_complexity 1.
- Knee angle: theta = arccos((u . v) / (|u| |v|)), u = hip - knee, v = ankle - knee, in pixel coordinates; 180 deg = full extension.
- Near leg only: landmarks 23/25/27 (left view), 24/26/28 (right view).
- Valid frame: hip, knee and ankle visibility all >= 0.5. Smoothing: 5-frame median filter.
- Peaks: prominence >= 30 deg, >= 1 s apart. Decoder timestamps, not frame index / fps.
- Face-leakage detector for the filter test: OpenCV YuNet (`face_detection_yunet_2023mar.onnx`, score threshold 0.7),
  which differs from the detector that places the blur (MediaPipe Face Detection).

## Setup
    python3.11 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

For `scripts/06_filters.py`, download `face_detection_yunet_2023mar.onnx` from the OpenCV Model Zoo
(`opencv/opencv_zoo`, `models/face_detection_yunet`) into `models/`.

## Running
Put the two side-view recordings at `videos/left.mp4` and `videos/right.mp4`, then run each step from the repository root,
for example `python scripts/01_baseline.py`. Every script is deterministic on one machine and prints a short summary.
`scripts/01_baseline.py` and `01_baseline_diagnosis.py` also compare against the earlier pipeline's stored outputs,
which are not included here.
