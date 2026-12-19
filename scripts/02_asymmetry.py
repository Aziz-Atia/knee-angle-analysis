"""Step 2: per-repetition measures, left/right summary, LSI, curves and Figure A.
Uses outputs/frames_{left,right}.csv from Step 1 and the A2 detect_reps() for repetitions."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "a2_code"))
import knee_pipeline as kp
OUT = ROOT / "outputs"

reps_rows, curves = [], {}
for side in ("left", "right"):
    df = pd.read_csv(OUT / f"frames_{side}.csv")
    t = df.t_s.values
    reps, smooth = kp.detect_reps(t, df.angle_deg.values)       # same rule as Step 1 / A2
    vel = np.gradient(smooth, t)                                # central differences, real timestamps
    for r in reps:
        s, p, e = r["start_frame"], r["peak_frame"], r["end_frame"]
        peak = float(smooth[p]); mn = float(smooth[s])
        reps_rows.append(dict(
            side=side, rep=r["rep"], start_frame=s, peak_frame=p, end_frame=e,
            start_t=t[s], peak_t=t[p], end_t=t[e], min_before_deg=mn, peak_deg=peak,
            rom_deg=peak - mn, deficit_deg=180 - peak,
            peak_ext_vel_deg_s=float(vel[s:p + 1].max()),
            time_to_peak_s=t[p] - t[s], duration_s=t[e] - t[s],
            reached_160=bool(round(peak, 1) >= 160)))          # A2 rule: rounded peak >= 160
        tt = (t[s:e + 1] - t[s]) / (t[e] - t[s]) * 100
        curves.setdefault(side, []).append(np.interp(np.linspace(0, 100, 101), tt, smooth[s:e + 1]))
reps_df = pd.DataFrame(reps_rows); reps_df.to_csv(OUT / "reps.csv", index=False)

measures = [("peak_deg", "Peak extension (deg)", False), ("rom_deg", "Range of motion (deg)", False),
            ("deficit_deg", "Extension deficit (deg)", True), ("peak_ext_vel_deg_s", "Peak extension velocity (deg/s)", False),
            ("time_to_peak_s", "Time to peak (s)", True), ("duration_s", "Repetition duration (s)", True)]
rows = []
for col, name, lower_better in measures:
    L = reps_df[reps_df.side == "left"][col]; R = reps_df[reps_df.side == "right"][col]
    lm, rm = L.mean(), R.mean()
    rows.append(dict(measure=name, left_mean=lm, left_sd=L.std(ddof=1), right_mean=rm, right_sd=R.std(ddof=1),
                     abs_diff=abs(lm - rm), LSI_pct=min(lm, rm) / max(lm, rm) * 100,
                     note="lower value is better; LSI = lower/higher x 100 as specified" if lower_better else ""))
summ = pd.DataFrame(rows); summ.to_csv(OUT / "summary_A.csv", index=False)

cv = pd.DataFrame({"pct": np.linspace(0, 100, 101)})
for side in curves:
    for i, c in enumerate(curves[side], 1): cv[f"{side}_rep{i}"] = c
cv.to_csv(OUT / "curves.csv", index=False)

x = cv.pct.values
fig, ax = plt.subplots(figsize=(6, 4))
for side, ls, hatch, lab in (("left", "-", None, "Left (mean)"), ("right", "--", "///", "Right (mean)")):
    a = np.array(curves[side]); m, sd = a.mean(0), a.std(0, ddof=1)
    ax.fill_between(x, m - sd, m + sd, facecolor="0.85", edgecolor="0.5" if hatch else "none",
                    hatch=hatch, alpha=0.6, linewidth=0, label=f"{lab} ± SD")
    ax.plot(x, m, "k" + ls, lw=1.8, label=lab)
ax.axhline(160, color="k", ls=":", lw=1, label="160 deg")
ax.set_xlabel("Repetition (%)"); ax.set_ylabel("Knee angle (deg)"); ax.set_xlim(0, 100)
ax.legend(fontsize=8, loc="lower center", ncol=2); fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / "figures" / f"figure_A_curves.{ext}", dpi=300)
pd.set_option("display.width", 200); pd.set_option("display.float_format", lambda v: f"{v:.4f}")
print(reps_df.to_string(index=False)); print(); print(summ.drop(columns="note").to_string(index=False))
print("\nNote: deficit, time to peak and duration are lower-is-better; LSI = lower/higher x 100.")
