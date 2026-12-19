"""Step 7: build outputs/RESULTS_FOR_ABSTRACTS.md from the Step 1-6 output files.

Every number is read or computed from files; nothing is typed in by hand.
Missing inputs give NOT AVAILABLE with a reason. Deterministic (no dates, no random numbers).
Stdout prints only counts and the output path (no angle values).

Usage:
  python scripts/07_results_sheet.py
"""
from pathlib import Path
import math
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "RESULTS_FOR_ABSTRACTS.md"
NA = "NOT AVAILABLE"
na_items = []  # (where, item, reason)
n_sections = 0
L = []


def rel(p):
    return str(Path(p).relative_to(ROOT))


def read(path, **kw):
    p = ROOT / path
    if not p.exists():
        return None
    return pd.read_csv(p, **kw)


def isnum(x):
    try:
        return x is not None and not (isinstance(x, float) and math.isnan(x)) and not pd.isna(x)
    except Exception:
        return False


def f(x, d):
    if not isnum(x):
        return ""
    return f"{float(x):.{d}f}"


def cell(x):
    return "" if not isnum(x) else str(x).replace("|", "/")


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return out


def add(*lines):
    L.extend(lines)


def section(title, level=2):
    global n_sections
    if level == 2:
        n_sections += 1
    add("", "#" * level + " " + title, "")


def source(*paths):
    add("", "Source: " + "; ".join(paths), "")


def na(where, item, reason):
    na_items.append((where, item, reason))
    return f"{NA}: {reason}"


def disp_col(name, v):
    """Format one filters.csv value by column name."""
    if not isnum(v):
        return ""
    if name in ("side", "condition", "cpu", "note") or isinstance(v, str):
        return str(v)
    if name in ("frames", "paired_frames", "raw_reps", "reps_with_peak"):
        return str(int(v))
    if name.endswith("_pct"):
        return f(v, 1)
    if "_ms" in name:
        return f(v, 1)
    return f(v, 2)


# ---------------------------------------------------------------- load
ver = {}
vp = ROOT / "outputs/versions.txt"
if vp.exists():
    for line in vp.read_text().splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            ver[parts[0]] = parts[1]
fr = {s: read(f"outputs/frames_{s}.csv") for s in ("left", "right")}
reps = read("outputs/reps.csv")
summ = read("outputs/summary_A.csv")
base = read("outputs/baseline_comparison.csv")
t3 = read("outputs/step6_repro/table3_vs_run1.csv")
rep2 = read("outputs/step6_repro_repeat.csv")
filt = read("outputs/filters.csv")
key = read("manual/key_round1.csv")
r1 = read("manual/round1_results.csv")
r2 = read("manual/round2_results.csv")
agree = read("outputs/agreement.csv")

add("# Results sheet for abstracts A and B", "",
    "**Contains MediaPipe angles. The manual rater must not open this file before both digitising rounds are finished.**",
    "", "Rounded for display; full precision in the source files.")

# ---------------------------------------------------------------- status (from file existence only)
def exists(path):
    return (ROOT / path).exists()

STATUS = [  # (step, item, files that must all exist)
    ("0", "Setup, versions", ["outputs/versions.txt"]),
    ("1", "Baseline vs Assignment 2", ["outputs/frames_left.csv", "outputs/frames_right.csv", "outputs/baseline_comparison.csv"]),
    ("1", "Baseline diagnosis", ["outputs/baseline_diagnosis.md"]),
    ("2", "Asymmetry measures", ["outputs/reps.csv", "outputs/summary_A.csv", "outputs/curves.csv"]),
    ("2", "Figure A (angle curves)", ["outputs/figures/figure_A_curves.png", "outputs/figures/figure_A_curves.pdf"]),
    ("2", "Figure A (skeleton + velocity)", ["outputs/figures/figure_A.png", "outputs/figures/figure_A.pdf", "outputs/curves_velocity.csv"]),
    ("3", "Frames and blind keys", ["manual/key_round1.csv", "manual/key_round2.csv"]),
    ("4", "Manual digitising, round 1", ["manual/round1_results.csv"]),
    ("4", "Manual digitising, round 2", ["manual/round2_results.csv"]),
    ("5", "Agreement (intra-rater, Bland-Altman, manual LSI)", ["outputs/agreement.csv", "outputs/manual_reference.csv"]),
    ("5", "Figure Bland-Altman", ["outputs/figures/figure_bland_altman.png", "outputs/figures/figure_bland_altman.pdf"]),
    ("6", "Filter sweep", ["outputs/filters.csv"]),
    ("6", "Figure B", ["outputs/figures/figure_B_tradeoff.png", "outputs/figures/figure_B_tradeoff.pdf"]),
    ("7", "Results sheet", ["scripts/07_results_sheet.py"]),
]
section("Status")
add(*table(["Step", "Item", "Status", "Missing file(s)"],
           [(st, it, "done" if all(exists(x) for x in fs) else "not done",
             ", ".join(x for x in fs if not exists(x)) or "") for st, it, fs in STATUS]))
add("", "Status is taken from the presence of the output files listed in the scripts.")

# ---------------------------------------------------------------- 1 methods
section("1. Methods details")
rows = []
for name in ("python", "platform", "mediapipe", "cv2", "numpy", "pandas", "scipy"):
    if name in ver:
        rows.append((name, ver[name], "outputs/versions.txt"))
    else:
        rows.append((name, na("1", f"{name} version", "outputs/versions.txt missing or line absent"), "outputs/versions.txt"))
if filt is not None and "cpu" in filt:
    rows.append(("CPU", " / ".join(sorted(set(filt["cpu"].dropna().astype(str)))), "outputs/filters.csv"))
else:
    rows.append(("CPU", na("1", "CPU", "outputs/filters.csv missing or no cpu column"), "outputs/filters.csv"))
for s in ("left", "right"):
    d = fr[s]
    src = f"outputs/frames_{s}.csv"
    if d is None:
        for it in ("frames decoded", "recording duration (s)", "mean frame rate (frames/s)", "valid frames"):
            rows.append((f"{s}: {it}", na("1", f"{s}: {it}", f"{src} not found"), src))
        continue
    n = len(d)
    last = float(d["t_s"].iloc[-1])
    nv = int((d["valid"].astype(str) == "True").sum())
    rows.append((f"{s}: frames decoded", n, src))
    rows.append((f"{s}: recording duration (s)", f(last, 3), src))
    rows.append((f"{s}: mean frame rate (frames/s)", f((n - 1) / last, 2) if last > 0 else "", src))
    rows.append((f"{s}: valid frames, n (%)", f"{nv} ({f(100 * nv / n, 1)} %)", src))
for s in ("left", "right"):
    if reps is None:
        rows.append((f"{s}: repetitions", na("1", f"{s}: repetitions", "outputs/reps.csv not found"), "outputs/reps.csv"))
        continue
    d = reps[reps["side"] == s]
    n160 = int((d["reached_160"].astype(str) == "True").sum())
    rows.append((f"{s}: repetitions", len(d), "outputs/reps.csv"))
    rows.append((f"{s}: repetitions with reached_160 True", f"{n160} of {len(d)}", "outputs/reps.csv"))
rows += [
    ("Pose model", "MediaPipe Pose 0.10.21, model_complexity 1", "method constant"),
    ("Knee angle", "theta = arccos((u . v) / (\\|u\\| \\|v\\|)), u = hip - knee, v = ankle - knee, pixel coordinates; 180 deg = full extension", "method constant"),
    ("Leg analysed", "near leg only; landmarks 23/25/27 (left video), 24/26/28 (right video)", "method constant"),
    ("Valid frame", "hip, knee and ankle visibility all >= 0.5", "method constant"),
    ("Smoothing", "5-frame median filter", "method constant"),
    ("Peaks", "prominence >= 30 deg and >= 1 s apart", "method constant"),
]
# digitised points
if key is not None:
    for s in ("left", "right"):
        for ft in ("peak", "min"):
            n = int(((key["side"] == s) & (key["frame_type"] == ft)).sum())
            rows.append((f"Digitised points planned per round: {s}, {ft}", n, "manual/key_round1.csv"))
    rows.append(("Digitised points planned per round: total", len(key), "manual/key_round1.csv"))
else:
    rows.append(("Digitised points planned per round", na("1", "planned digitised points", "manual/key_round1.csv not found"), "manual/key_round1.csv"))
for nm, d in (("round 1", r1), ("round 2", r2)):
    p = f"manual/round{nm[-1]}_results.csv"
    if d is None:
        rows.append((f"Digitised so far, {nm}", na("1", f"digitised points {nm}", f"{p} not found: Step 4 digitising not done"), p))
    else:
        rows.append((f"Digitised so far, {nm}", len(d), p))
rows += [
    ("Manual landmark rule", "hip = thigh axis point (midline of the thigh at the tunic edge); knee = midway between front and back knee edges at the level of the bend; ankle = lateral malleolus; ImageJ Angle tool; two rounds at least 48 h apart", "method constant"),
]
if filt is not None:
    conds = list(dict.fromkeys(filt["condition"].astype(str)))
    rows.append(("Filter conditions tested", ", ".join(conds), "outputs/filters.csv"))
    thr = sorted(set(f(x, 2) for x in filt["yunet_score_threshold"].dropna()))
    rows.append(("Blur placement detector", "MediaPipe Face Detection (model_selection 1, confidence 0.5)", "method constant"))
    rows.append(("Leakage detector", f"OpenCV YuNet face_detection_yunet_2023mar.onnx, score threshold {', '.join(thr)}, image resized to 1280 px long side, every frame", "outputs/filters.csv"))
    for s in ("left", "right"):
        v = filt[(filt["side"] == s) & (filt["condition"] == "raw")]["yunet_raw_sensitivity_pct"]
        rows.append((f"YuNet sensitivity on raw frames: {s} (%)", f(v.iloc[0], 1) if len(v) else NA, "outputs/filters.csv"))
    rows.append(("Table 3 comparison probe", "MediaPipe Face Detection every 3rd frame (column face_detectable_table3_pct)", "method constant"))
else:
    rows.append(("Filter conditions tested", na("1", "filter conditions", "outputs/filters.csv not found"), "outputs/filters.csv"))
rows.append(("Inference timing", "median_infer_ms is from a serial pass, first 150 frames per side, one condition at a time, Pose call only", "method constant"))
add(*table(["Item", "Value", "Source"], rows))

# ---------------------------------------------------------------- 2 abstract A
section("2. Abstract A (ISBS 2027, left/right asymmetry)")
section("2a. Summary", 3)
if summ is not None:
    rows = []
    for _, r in summ.iterrows():
        m = str(r["measure"])
        d = 3 if "(s)" in m else 2
        rows.append((m, f"{f(r['left_mean'], d)} ± {f(r['left_sd'], d)}", f"{f(r['right_mean'], d)} ± {f(r['right_sd'], d)}",
                     f(r["abs_diff"], d), f(r["LSI_pct"], 2), cell(r["note"])))
    add(*table(["Measure", "Left mean ± SD", "Right mean ± SD", "Abs diff", "LSI %", "Note"], rows))
else:
    add(na("2a", "summary_A", "outputs/summary_A.csv not found"))
source("outputs/summary_A.csv")

section("2b. Per-repetition values", 3)
if reps is not None:
    rows = []
    for _, r in reps.iterrows():
        rows.append((r["side"], int(r["rep"]), f(r["min_before_deg"], 2), f(r["peak_deg"], 2), f(r["rom_deg"], 2),
                     f(r["deficit_deg"], 2), f(r["peak_ext_vel_deg_s"], 2), f(r["time_to_peak_s"], 3),
                     f(r["duration_s"], 3), r["reached_160"]))
    add(*table(["Side", "Rep", "min_before_deg", "peak_deg", "rom_deg", "deficit_deg", "peak_ext_vel_deg_s",
                "time_to_peak_s", "duration_s", "reached_160"], rows))
else:
    add(na("2b", "per-repetition table", "outputs/reps.csv not found"))
source("outputs/reps.csv")


def agreement_block(code, title, what):
    section(title, 3)
    if agree is not None:
        rows = [[(disp_col(c, r[c]) if isnum(r[c]) and not isinstance(r[c], str) else cell(r[c])) for c in agree.columns]
                for _, r in agree.iterrows()]
        # plain table; numeric cells shown with 2 decimals
        add(*table(list(agree.columns), rows))
    else:
        add(na(code, what, "outputs/agreement.csv not found: Step 4 digitising and Step 5 not done"))
    source("outputs/agreement.csv")


agreement_block("2c", "2c. Intra-rater agreement (round 1 vs round 2)", "intra-rater agreement")
agreement_block("2d", "2d. Bland-Altman, MediaPipe vs manual", "Bland-Altman MediaPipe vs manual")
agreement_block("2e", "2e. LSI of peak extension from manual reference", "LSI of peak extension from manual reference")

# ---------------------------------------------------------------- 3 abstract B
section("3. Abstract B (ISB 2027, privacy filters before pose estimation)")
section("3a. Filter test table (all rows, all columns)", 3)
if filt is not None:
    cols = list(filt.columns)
    mid = cols.index("yunet_score_threshold")
    part1 = ["side", "condition"] + [c for c in cols[2:] if cols.index(c) < mid and c not in ("side", "condition")]
    part2 = ["side", "condition"] + [c for c in cols[mid:]]
    for part in (part1, part2):
        rows = [[disp_col(c, r[c]) if isnum(r[c]) else "" for c in part] for _, r in filt.iterrows()]
        add(*table(part, rows))
        add("")
    for _, r in filt.iterrows():
        n = r["note"]
        if isinstance(n, str) and n.startswith(NA):
            na_items.append((f"3a filters.csv {r['side']} {r['condition']}", "note", n))
    if "mae_vs_manual_deg" in filt:
        for _, r in filt.iterrows():
            v = r["mae_vs_manual_deg"]
            if isinstance(v, str) and v.startswith(NA):
                na_items.append((f"3a filters.csv {r['side']} {r['condition']}", "mae_vs_manual_deg", v))
            elif not isnum(v):
                na_items.append((f"3a filters.csv {r['side']} {r['condition']}", "mae_vs_manual_deg", "empty in outputs/filters.csv"))
else:
    add(na("3a", "filters table", "outputs/filters.csv not found"))
add("", "median_infer_ms_sweep_parallel: measured while 11 conditions ran at once on the CPU; not a valid timing, kept for transparency only. Use median_infer_ms.")
source("outputs/filters.csv")

section("3b. Agreement with Assignment 2 Table 3", 3)
DEG = ["mae_deg", "bias_deg", "loa_low_deg", "loa_high_deg", "max_abs_err_deg", "rep_peak_mae_deg"]
if t3 is not None:
    t3 = t3.copy()
    a, n_ = pd.to_numeric(t3["a2"], errors="coerce"), pd.to_numeric(t3["new"], errors="coerce")
    t3["a2n"], t3["newn"] = a, n_
    t3["d"] = (t3["newn"] - t3["a2n"]).abs()
    both = t3[t3["a2n"].notna() & t3["newn"].notna()]
    rows = [("Rows in file", len(t3)),
            ("Values compared (both present)", len(both)),
            ("Exactly equal", int((both["a2n"] == both["newn"]).sum())),
            ("Present in Assignment 2 only", int((t3["a2n"].notna() & t3["newn"].isna()).sum())),
            ("Present in this run only", int((t3["a2n"].isna() & t3["newn"].notna()).sum())),
            ("Absent in both", int((t3["a2n"].isna() & t3["newn"].isna()).sum()))]
    add(*table(["Count", "Value"], rows))
    add("")

    def block(label, metrics):
        d = both[both["metric"].isin(metrics)]
        if len(d) == 0:
            return (label, 0, "", "", "", "")
        w = d.loc[d["d"].idxmax()]
        return (label, len(d), int((d["d"] <= 0.5).sum()), int((d["d"] > 0.5).sum()), f(w["d"], 2),
                f"{w['side']} / {w['condition']} / {w['metric']}")
    add(*table(["Metric set (both values present)", "n", "n within 0.5 deg", "n outside", "max abs diff (deg)", "max at side / condition / metric"],
               [block("Degree-valued metrics: " + ", ".join(DEG), DEG),
                block("mae_deg and rep_peak_mae_deg", ["mae_deg", "rep_peak_mae_deg"])]))
else:
    add(na("3b", "Table 3 agreement", "outputs/step6_repro/table3_vs_run1.csv not found"))
source("outputs/step6_repro/table3_vs_run1.csv")

section("3c. Repeatability on this machine (run 1 vs run 2)", 3)
if rep2 is not None:
    fd = rep2[rep2["level"] == "frame"]
    sd = rep2[rep2["level"] == "summary_row"]
    nfc = len(fd[["side", "item"]].drop_duplicates())
    rows = [("Per-frame columns compared (side x column)", nfc),
            ("Per-frame values differing", int(fd["n_differ"].sum())),
            ("NaN-pattern mismatches (all rows)", int(rep2["nan_mismatch"].sum())),
            ("Summary rows compared", len(sd)),
            ("Summary rows differing", int((sd["n_differ"] > 0).sum()))]
    add(*table(["Count", "Value"], rows))
else:
    add(na("3c", "repeatability", "outputs/step6_repro_repeat.csv not found"))
source("outputs/step6_repro_repeat.csv")

# ---------------------------------------------------------------- 4 baseline
section("4. Step 1 baseline vs Assignment 2")
if base is not None:
    rows = [(r["side"], r["value"], f(r["a2"], 1), f(r["new"], 1), f(r["diff"], 1)) for _, r in base.iterrows()]
    add(*table(["Side", "Value", "Assignment 2", "This run", "Diff"], rows))
    add("", f"Rows with |diff| > 0.5: {int((base['diff'].abs() > 0.5).sum())} of {len(base)}",
        "", "Values at 1 decimal: Assignment 2's `_stats` rounds mean and SD to 1 decimal, and Step 1 compared at that precision.")
else:
    add(na("4", "baseline comparison", "outputs/baseline_comparison.csv not found"))
source("outputs/baseline_comparison.csv")

# ---------------------------------------------------------------- 5 NA list
# Build the list text now; the list itself is part of the sheet.
section("5. NOT AVAILABLE items")
seen, rows = set(), []
for w, it, rs in na_items:
    k = (w, it, rs)
    if k in seen:
        continue
    seen.add(k)
    rows.append((w, it, rs.replace(NA + ": ", "")))
if rows:
    add(*table(["Where", "Item", "Reason"], rows))
else:
    add("None.")
n_na_total = len(rows)
add("", "Source: collected by the script from all sections above")

# ---------------------------------------------------------------- next steps and checklist
section("6. Next steps")
steps = []
if not exists("manual/round1_results.csv"):
    steps.append("Digitise round 1 in ImageJ (manual/round1_images) and save manual/round1_results.csv (manual/DIGITISING_PROTOCOL.md).")
if not exists("manual/round2_results.csv"):
    steps.append("At least 48 h after round 1: digitise round 2 (manual/round2_images), save manual/round2_results.csv.")
if not exists("outputs/agreement.csv"):
    steps.append("Run python scripts/05_agreement.py (Step 5).")
if not exists("outputs/manual_reference.csv") or any(isinstance(x, str) and x.startswith(NA) for x in
        (read("outputs/filters.csv")["mae_vs_manual_deg"] if exists("outputs/filters.csv") else [])):
    steps.append("Run python scripts/06_filters.py --merge to fill mae_vs_manual_deg, then python scripts/06_figure_B.py.")
steps.append("Run python scripts/07_results_sheet.py to refresh this sheet.")
add(*[f"{i}. {t}" for i, t in enumerate(steps, 1)])

section("7. Requirements checklist (STEPS.md outputs)")
CHECK = [("Step 1", "per-frame CSV per side", ["outputs/frames_left.csv", "outputs/frames_right.csv"]),
         ("Step 1", "baseline diagnosis", ["outputs/baseline_diagnosis.md"]),
         ("Step 2", "reps.csv, summary_A.csv, curves.csv", ["outputs/reps.csv", "outputs/summary_A.csv", "outputs/curves.csv"]),
         ("Step 2", "Figure A, PNG and PDF", ["outputs/figures/figure_A_curves.png", "outputs/figures/figure_A_curves.pdf"]),
         ("Step 3", "20 frames per round and keys", ["manual/key_round1.csv", "manual/key_round2.csv"]),
         ("Step 4", "round 1 and round 2 results", ["manual/round1_results.csv", "manual/round2_results.csv"]),
         ("Step 5", "agreement.csv", ["outputs/agreement.csv"]),
         ("Step 5", "Figure Bland-Altman, PNG and PDF", ["outputs/figures/figure_bland_altman.png", "outputs/figures/figure_bland_altman.pdf"]),
         ("Step 6", "filters.csv", ["outputs/filters.csv"]),
         ("Step 6", "Figure B, PNG and PDF", ["outputs/figures/figure_B_tradeoff.png", "outputs/figures/figure_B_tradeoff.pdf"]),
         ("Step 7", "RESULTS_FOR_ABSTRACTS.md", ["scripts/07_results_sheet.py"]),
         ("All", "versions.txt", ["outputs/versions.txt"])]
add(*table(["Step", "Requirement", "Met"],
           [(st, it, "yes" if all(exists(x) for x in fs) else "no") for st, it, fs in CHECK]))

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print(f"Sections written: {n_sections}")
print(f"NOT AVAILABLE items: {n_na_total}")
print(f"Output: {rel(OUT)}")
