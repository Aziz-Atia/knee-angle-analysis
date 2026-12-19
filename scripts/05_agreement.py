"""Step 5: agreement with manual digitising (Abstracts A and B).

Inputs: manual/round1_results.csv and manual/round2_results.csv (ImageJ Results, Angle tool), keys
manual/key_round{1,2}.csv, MediaPipe outputs/frames_{side}.csv. Refuses to run if either round file is missing
or fails validation: no placeholder values are ever used.

Outputs (default locations):
  outputs/manual_reference.csv   one row per digitised frame: side, rep, frame_type, frame_idx, round1, round2,
                                 manual_ref (mean of rounds), mediapipe_smooth_deg
  outputs/agreement.csv          long format: section, group, metric, value
  outputs/figures/figure_bland_altman.png / .pdf

Methods (STEPS.md Step 5):
  intra-rater: round 2 minus round 1, n, mean difference, mean absolute difference, ICC(3,1) with 95% CI (pingouin)
  reference = mean of round 1 and round 2
  Bland-Altman: MediaPipe smoothed angle at the same frame_idx minus reference: n, bias, SD, 95% LoA (bias +- 1.96 SD),
                for all points, left, right, peaks, minima
  LSI of peak extension from the manual reference: lower mean / higher mean x 100 over the 5 peak frames per side

Usage: python scripts/05_agreement.py [--r1 PATH --r2 PATH --out_dir DIR --fig_dir DIR]
"""
import argparse, re, sys, datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
import pingouin as pg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
MIN_DEG, MAX_DEG = 60, 185


def load_round(path, rnd):
    path = Path(path)
    if not path.exists():
        sys.exit(f"NOT AVAILABLE: {path} not found (round {rnd} not digitised). Nothing computed.")
    r = pd.read_csv(path)
    errors = []
    if "Label" not in r.columns or "Angle" not in r.columns:
        sys.exit(f"{path}: needs ImageJ columns 'Label' and 'Angle' (tick Display label); found {list(r.columns)}")
    codes = [m.group(0) if (m := re.search(rf"R{rnd}_\d\d", str(x))) else None for x in r.Label]
    r = r.assign(code=codes)
    expected = [f"R{rnd}_{i:02d}" for i in range(1, 21)]
    if len(r) != 20:
        errors.append(f"{len(r)} rows, expected 20")
    # Rows are matched by label, so order does not matter (a redone frame lands at the end).
    if sorted(c for c in r.code if c) != expected:
        missing = sorted(set(expected) - set(r.code))
        errors.append(f"labels must be R{rnd}_01..R{rnd}_20, each once; missing: {missing}")
    if r.code.duplicated().any():
        errors.append(f"duplicate labels: {sorted(r.code[r.code.duplicated()].astype(str))}")
    bad = r[r.Angle.isna() | (r.Angle < MIN_DEG) | (r.Angle > MAX_DEG)]
    if len(bad):
        errors.append(f"{len(bad)} angle(s) blank or outside {MIN_DEG}-{MAX_DEG} deg")
    if errors:
        print(f"{path} FAILED validation:")
        for e in errors:
            print("  -", e)
        cols = [c for c in (" ", "Label", "Angle", "code") if c in r.columns]
        print(r[cols].to_string())
        sys.exit(1)
    return r[["code", "Angle"]].rename(columns={"Angle": f"round{rnd}"}), path.stat().st_mtime


def ba(diff):
    d = np.asarray(diff, float)
    sd = d.std(ddof=1) if len(d) > 1 else np.nan
    return dict(n=len(d), bias=d.mean(), sd=sd, loa_low=d.mean() - 1.96 * sd, loa_high=d.mean() + 1.96 * sd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1", default=str(ROOT / "manual/round1_results.csv"))
    ap.add_argument("--r2", default=str(ROOT / "manual/round2_results.csv"))
    ap.add_argument("--out_dir", default=str(ROOT / "outputs"))
    ap.add_argument("--fig_dir", default=str(ROOT / "outputs/figures"))
    a = ap.parse_args()
    out, figd = Path(a.out_dir), Path(a.fig_dir)
    out.mkdir(parents=True, exist_ok=True); figd.mkdir(parents=True, exist_ok=True)

    r1, t1 = load_round(a.r1, 1)
    r2, t2 = load_round(a.r2, 2)
    gap_h = (t2 - t1) / 3600
    k1 = pd.read_csv(ROOT / "manual/key_round1.csv").merge(r1, on="code")
    k2 = pd.read_csv(ROOT / "manual/key_round2.csv").merge(r2, on="code")
    key = ["side", "rep", "frame_type", "frame_idx"]
    m = k1[key + ["round1"]].merge(k2[key + ["round2"]], on=key, how="outer", validate="one_to_one")
    assert len(m) == 20 and m[["round1", "round2"]].notna().all().all(), "rounds do not cover the same 20 frames"
    m["manual_ref"] = (m.round1 + m.round2) / 2
    mp = []
    for _, row in m.iterrows():
        f = pd.read_csv(ROOT / f"outputs/frames_{row.side}.csv", usecols=["frame_idx", "angle_smooth_deg"])
        mp.append(float(f.set_index("frame_idx").loc[row.frame_idx, "angle_smooth_deg"]))
    m["mediapipe_smooth_deg"] = mp
    m = m.sort_values(["side", "rep", "frame_type"]).reset_index(drop=True)
    m.to_csv(out / "manual_reference.csv", index=False)

    rows = []
    def add(section, group, **kv):
        for k, v in kv.items():
            rows.append(dict(section=section, group=group, metric=k, value=v))

    add("info", "all", round1_saved=dt.datetime.fromtimestamp(t1).isoformat(timespec="seconds"),
        round2_saved=dt.datetime.fromtimestamp(t2).isoformat(timespec="seconds"), hours_between_rounds=gap_h,
        rounds_48h_apart=bool(gap_h >= 48))

    # intra-rater
    d = m.round2 - m.round1
    long = pd.concat([m.assign(rater="round1", rating=m.round1), m.assign(rater="round2", rating=m.round2)])
    long["item"] = long.side + "_" + long.rep.astype(str) + "_" + long.frame_type
    icc = pg.intraclass_corr(data=long, targets="item", raters="rater", ratings="rating")
    # ICC(3,1) (Shrout & Fleiss: two-way mixed, consistency, single rater). pingouin >= 0.6 labels it "ICC(C,1)"
    # (McGraw & Wong); older pingouin labels it "ICC3".
    it = icc.set_index("Type")
    row_name = "ICC(C,1)" if "ICC(C,1)" in it.index else "ICC3"
    i3 = it.loc[row_name]
    ci = i3["CI95"] if "CI95" in i3.index else i3["CI95%"]
    add("intra_rater", "all", n=len(d), mean_diff_r2_minus_r1=d.mean(), mean_abs_diff=d.abs().mean(),
        icc_3_1=float(i3["ICC"]), icc_ci95_low=float(ci[0]), icc_ci95_high=float(ci[1]),
        icc_pingouin_row=f"{row_name} (pingouin {pg.__version__})")

    # Bland-Altman MediaPipe - manual reference
    m["diff_mp_minus_manual"] = m.mediapipe_smooth_deg - m.manual_ref
    m["mean_mp_manual"] = (m.mediapipe_smooth_deg + m.manual_ref) / 2
    groups = {"all": m, "left": m[m.side == "left"], "right": m[m.side == "right"],
              "peak": m[m.frame_type == "peak"], "min": m[m.frame_type == "min"]}
    for g, sub in groups.items():
        add("bland_altman", g, **ba(sub.diff_mp_minus_manual))

    # LSI of peak extension, manual reference
    pk = m[m.frame_type == "peak"].groupby("side").manual_ref.mean()
    add("lsi_manual", "peak_extension", left_mean_deg=pk["left"], right_mean_deg=pk["right"],
        lsi_pct=min(pk) / max(pk) * 100)

    ag = pd.DataFrame(rows)
    ag.to_csv(out / "agreement.csv", index=False)

    # Figure
    b = ba(m.diff_mp_minus_manual)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for side, mk in (("left", "o"), ("right", "^")):
        s = m[m.side == side]
        ax.scatter(s.mean_mp_manual, s.diff_mp_minus_manual, marker=mk, s=45, facecolor="white", edgecolor="black",
                   linewidth=1)
    ax.axhline(b["bias"], color="black", ls="-", lw=1.2)
    ax.axhline(b["loa_low"], color="black", ls="--", lw=1)
    ax.axhline(b["loa_high"], color="black", ls="--", lw=1)
    ax.axhline(0, color="0.6", ls=":", lw=0.8)
    ax.set_xlabel("Mean of MediaPipe and manual (deg)")
    ax.set_ylabel("MediaPipe minus manual (deg)")
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec="black", label="Left knee"),
               Line2D([], [], marker="^", ls="", mfc="white", mec="black", label="Right knee"),
               Line2D([], [], color="black", ls="-", label="Bias"),
               Line2D([], [], color="black", ls="--", label="95% limits of agreement"),
               Line2D([], [], color="0.6", ls=":", label="Zero")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figd / f"figure_bland_altman.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(f"rounds saved {gap_h:.1f} h apart ({'>= 48 h' if gap_h >= 48 else 'LESS THAN 48 h'})")
    print(ag[ag.section != "info"].to_string(index=False))
    print(f"wrote {out / 'manual_reference.csv'}, {out / 'agreement.csv'}, {figd / 'figure_bland_altman'}.png/.pdf")


if __name__ == "__main__":
    main()
