"""Figure A (two panels) for Abstract A.

(a) Near-leg skeleton (hip-knee-ankle, MediaPipe landmarks from outputs/frames_{side}.csv) at the peak-extension
    frame of each of the 5 repetitions, on a black background, left and right view side by side. Each repetition is
    translated so the knee is at (0, 0); pixel coordinates, image y axis pointing down. No image pixels are used.
(b) Knee angular velocity over the repetition (0-100 %), mean +- SD of the 5 repetitions per side. Velocity is the
    Step 2 definition: central differences of the 5-frame median smoothed angle with the real timestamps
    (np.gradient(angle_smooth_deg, t_s)). Each repetition (start minimum to end minimum, outputs/reps.csv) is
    resampled to 101 points. Resampling lowers single-frame velocity peaks; peak velocity values come from reps.csv.

Writes outputs/curves_velocity.csv and outputs/figures/figure_A.png / .pdf (300 dpi).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
reps = pd.read_csv(OUT / "reps.csv")
pct = np.linspace(0, 100, 101)
REP_STYLE = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]
REP_MARK = ["o", "s", "^", "D", "v"]

vel_curves, legs = {}, {}
for side in ("left", "right"):
    f = pd.read_csv(OUT / f"frames_{side}.csv")
    t, sm = f.t_s.values, f.angle_smooth_deg.values
    vel = np.gradient(sm, t)
    for r in reps[reps.side == side].itertuples():
        s, e = r.start_frame, r.end_frame
        tt = (t[s:e + 1] - t[s]) / (t[e] - t[s]) * 100
        vel_curves[f"{side}_rep{r.rep}"] = np.interp(pct, tt, vel[s:e + 1])
        p = f.loc[r.peak_frame]
        legs.setdefault(side, []).append(np.array([[p.hip_x - p.knee_x, p.hip_y - p.knee_y], [0.0, 0.0],
                                                   [p.ankle_x - p.knee_x, p.ankle_y - p.knee_y]]))
cv = pd.DataFrame({"pct": pct, **vel_curves})
cv.to_csv(OUT / "curves_velocity.csv", index=False)

fig = plt.figure(figsize=(11, 4.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.9], wspace=0.35)
lim = max(np.abs(np.concatenate([np.concatenate(v) for v in legs.values()])).max() * 1.08, 1)
for j, side in enumerate(("left", "right")):
    ax = fig.add_subplot(gs[0, j])
    ax.set_facecolor("black")
    for i, L in enumerate(legs[side]):
        ax.plot(L[:, 0], L[:, 1], color="white", lw=1.4, ls=REP_STYLE[i], marker=REP_MARK[i], ms=4,
                mfc="white", mec="white")
    ax.set_xlim(-lim, lim); ax.set_ylim(lim, -lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(("(a) " if j == 0 else "") + f"{side.capitalize()} view, peak extension", fontsize=9, loc="left")
    ax.text(0.03, 0.03, "knee at centre; hip-knee-ankle", color="white", fontsize=7, transform=ax.transAxes)

axb = fig.add_subplot(gs[0, 2])
for side, ls, hatch in (("left", "-", None), ("right", "--", "///")):
    a = np.array([cv[c].values for c in cv.columns if c.startswith(side)])
    m, sd = a.mean(0), a.std(0, ddof=1)
    axb.fill_between(pct, m - sd, m + sd, facecolor="0.85", edgecolor="0.5" if hatch else "none", hatch=hatch,
                     alpha=0.6, linewidth=0)
    axb.plot(pct, m, color="black", ls=ls, lw=1.8)
axb.axhline(0, color="0.5", ls=":", lw=0.8)
axb.set_xlim(0, 100)
axb.set_xlabel("Repetition (%)")
axb.set_ylabel("Knee angular velocity (deg/s)")
axb.set_title("(b) Angular velocity, mean ± SD (n = 5 per side)", fontsize=9, loc="left")
h = [Line2D([], [], color="black", ls="-", lw=1.8, label="Left, mean"),
     Patch(facecolor="0.85", edgecolor="none", label="Left, ± SD"),
     Line2D([], [], color="black", ls="--", lw=1.8, label="Right, mean"),
     Patch(facecolor="0.85", edgecolor="0.5", hatch="///", label="Right, ± SD"),
     Line2D([], [], color="0.5", ls=":", label="0 deg/s")]
h += [Line2D([], [], color="black", ls=REP_STYLE[i], marker=REP_MARK[i], ms=4, label=f"(a) Rep {i + 1}")
      for i in range(5)]
axb.legend(handles=h, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8)
for ext in ("png", "pdf"):
    fig.savefig(OUT / "figures" / f"figure_A.{ext}", dpi=300, bbox_inches="tight")
print(f"wrote outputs/curves_velocity.csv ({len(vel_curves)} repetitions x 101 points) and outputs/figures/figure_A.png/.pdf")
peak_check = {s: [float(cv[f"{s}_rep{i}"].max()) for i in range(1, 6)] for s in ("left", "right")}
rv = reps.set_index(["side", "rep"]).peak_ext_vel_deg_s
diff = max(abs(peak_check[s][i - 1] - rv[(s, i)]) for s in ("left", "right") for i in range(1, 6))
print(f"note: resampled curve peaks are up to {diff:.3f} deg/s below reps.csv peak_ext_vel_deg_s, because resampling to "
      "101 points steps over single-frame velocity spikes. Panel (b) shows the curve shape; report peak velocity from reps.csv.")
