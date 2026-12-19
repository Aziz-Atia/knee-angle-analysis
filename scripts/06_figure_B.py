"""Figure B: face leakage (YuNet) vs. angle error (MAE vs raw) for each image filter.

Reads outputs/filters.csv (one row per side and condition) and writes
outputs/figures/figure_B_tradeoff.png (300 dpi) and figure_B_tradeoff.pdf.
Black and grey only; marker shape and line style carry the meaning.
Rows with an empty mae_vs_raw_deg (no valid pose frames) are left out and listed in the summary.
Deterministic: no random numbers, fixed PDF creation date.

Usage:
  python scripts/06_figure_B.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "filters.csv"
FIGDIR = ROOT / "outputs" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
OUT_STEM = FIGDIR / "figure_B_tradeoff"

X_COL, Y_COL, N_COL = "face_leakage_yunet_pct", "mae_vs_raw_deg", "paired_frames"
THIN_N = 50  # points with fewer paired frames get "(n=..)" in the label

LABEL = {
    "raw": "raw",
    "face_blur_x1": "blur x1", "face_blur_x2": "blur x2", "face_blur_x4": "blur x4",
    "pixelate_384": "384 px", "pixelate_256": "256 px", "pixelate_192": "192 px",
    "pixelate_128": "128 px", "pixelate_96": "96 px",
    "background_removed": "bg removed",
}
# one marker shape per filter type
MARKER = {"raw": "D", "blur": "o", "pixel": "s", "bg": "^"}
TYPE_NAME = {"raw": "Raw (no filter)", "blur": "Face blur (circle)",
             "pixel": "Pixelation (square)", "bg": "Background removal (triangle)"}
BLUR_SERIES = ["face_blur_x1", "face_blur_x2", "face_blur_x4"]
PIX_SERIES = ["pixelate_384", "pixelate_256", "pixelate_192", "pixelate_128", "pixelate_96"]

# Manual label placement: (dx, dy) in points from the marker, alignment, leader line flag.
PLACE = {
    ("left", "raw"): (0, 9, "center", "bottom", False),
    ("right", "raw"): (-6, 5, "right", "bottom", False),
    ("left", "background_removed"): (-6, 0, "right", "center", False),
    ("right", "background_removed"): (-6, 0, "right", "center", False),
    ("left", "face_blur_x1"): (14, 6, "left", "bottom", True),
    ("left", "face_blur_x2"): (14, -8, "left", "center", True),
    ("left", "face_blur_x4"): (14, 14, "left", "bottom", True),
    ("right", "face_blur_x1"): (22, 10, "left", "center", True),
    ("right", "face_blur_x2"): (22, -2, "left", "center", True),
    ("right", "face_blur_x4"): (22, -14, "left", "center", True),
    ("left", "pixelate_384"): (0, 9, "center", "bottom", False),
    ("left", "pixelate_256"): (0, 7, "center", "bottom", False),
    ("left", "pixelate_192"): (6, 6, "left", "bottom", False),
    ("left", "pixelate_128"): (6, 0, "left", "center", False),
    ("left", "pixelate_96"): (6, 0, "left", "center", False),
    ("right", "pixelate_384"): (8, -2, "left", "center", False),
    ("right", "pixelate_256"): (6, 0, "left", "center", False),
    ("right", "pixelate_192"): (6, 0, "left", "center", False),
    ("right", "pixelate_128"): (6, 0, "left", "center", False),
    ("right", "pixelate_96"): (6, 0, "left", "center", False),
}


# Left-knee cluster near 0 % leakage: label positions in data coordinates (empty space to the right)
DATA_POS = {
    ("left", "pixelate_128"): (20, 12.2),
    ("left", "face_blur_x4"): (20, 10.0),
    ("left", "face_blur_x1"): (20, 7.8),
    ("left", "pixelate_192"): (20, 5.6),
    ("left", "face_blur_x2"): (20, 3.4),
    ("left", "pixelate_256"): (20, 1.2),
}


def kind(cond):
    if cond == "raw":
        return "raw"
    if cond.startswith("face_blur"):
        return "blur"
    if cond.startswith("pixelate"):
        return "pixel"
    if cond == "background_removed":
        return "bg"
    return None


df = pd.read_csv(SRC)
df["side"] = df["side"].str.strip().str.lower()
df["condition"] = df["condition"].str.strip()

# Rows left out: empty angle error or leakage value
left_out = []  # (side, condition, reason)
keep = df[df[Y_COL].notna() & df[X_COL].notna()]
for r in df[~df.index.isin(keep.index)].itertuples(index=False):
    note = str(r.note) if isinstance(r.note, str) else ""
    left_out.append((r.side, r.condition,
                     f"{Y_COL} empty ({note.strip() or 'no value'})"))

# Shared y-limit: max over both sides plus 10 % headroom
ymax = keep[Y_COL].max() * 1.10
YLIM = (-2, ymax)
XLIM = (-5, 105)

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
panel_titles = {"left": "(a) Left knee", "right": "(b) Right knee"}
summary_lines = []

for ax, side in zip(axes, ("left", "right")):
    sub = keep[keep.side == side].set_index("condition")
    pts = {}
    for cond in sub.index:
        r = sub.loc[cond]
        pts[cond] = (float(r[X_COL]), float(r[Y_COL]), float(r[N_COL]))

    # strength series: thin solid (blur) and thin dashed (pixelation)
    for series, ls in ((BLUR_SERIES, "-"), (PIX_SERIES, "--")):
        present = [c for c in series if c in pts]
        if len(present) > 1:
            ax.plot([pts[c][0] for c in present], [pts[c][1] for c in present],
                    color="black", lw=0.8, ls=ls, zorder=2)

    # filter points
    for cond, (x, y, n) in pts.items():
        k = kind(cond)
        ax.scatter([x], [y], s=60, marker=MARKER[k], facecolors="white",
                   edgecolors="black", linewidths=0.9, zorder=3)
        text = LABEL[cond]
        if n < THIN_N:
            text += f" (n={int(n)})"
        leader_kw = dict(arrowstyle="-", lw=0.5, color="black", shrinkA=0, shrinkB=3)
        if (side, cond) in DATA_POS:  # crowded cluster: label in empty space, leader line
            xt, yt = DATA_POS[(side, cond)]
            ax.annotate(text, xy=(x, y), xytext=(xt, yt), textcoords="data",
                        ha="left", va="center", fontsize=8, zorder=4, arrowprops=leader_kw)
        else:
            dx, dy, ha, va, leader = PLACE[(side, cond)]
            ax.annotate(text, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va=va, fontsize=8, zorder=4,
                        arrowprops=leader_kw if leader else None)

    # post-pose skeleton point, by construction at (0, 0)
    ax.scatter([0], [0], s=150, marker="*", facecolors="none", edgecolors="black",
               linewidths=0.9, zorder=3)
    ax.annotate("skeleton (post-pose, by construction)", xy=(0, 0), xytext=(10, -4),
                textcoords="offset points", ha="left", va="center", fontsize=8)

    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xlabel("Face leakage, YuNet (% of frames)")
    ax.set_title(panel_titles[side], loc="left")
    ax.set_ylabel("MAE vs raw (deg)" if side == "left" else "")
    summary_lines.append(f"{panel_titles[side]}: {len(pts)} filter points plotted "
                         f"(+ skeleton marker at (0, 0))")
    thin = [f"{LABEL[c]} n={int(pts[c][2])}" for c in pts if pts[c][2] < THIN_N]
    if thin:
        summary_lines.append(f"    labelled with n (paired_frames < {THIN_N}): " + ", ".join(thin))

handles = [Line2D([], [], marker=MARKER[k], linestyle="none", markerfacecolor="white",
                  markeredgecolor="black", markersize=7, label=TYPE_NAME[k])
           for k in ("raw", "blur", "pixel", "bg")]
handles += [Line2D([], [], color="black", lw=0.8, ls="-", label="Face blur strength (x1 to x4)"),
            Line2D([], [], color="black", lw=0.8, ls="--", label="Pixelation strength (384 to 96 px)")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8,
           bbox_to_anchor=(0.5, 0.075))
fig.text(0.5, 0.012, "Silhouette not shown: 0 valid pose frames (NOT AVAILABLE).",
         ha="center", va="bottom", fontsize=8)
fig.tight_layout(rect=(0, 0.2, 1, 1))

fig.savefig(str(OUT_STEM) + ".png", dpi=300)
fig.savefig(str(OUT_STEM) + ".pdf", dpi=300, metadata={"CreationDate": None})
plt.close(fig)

print("Figure B written:")
print(f"  {OUT_STEM.with_suffix('.png')}")
print(f"  {OUT_STEM.with_suffix('.pdf')}")
for line in summary_lines:
    print(line)
if left_out:
    print("Conditions left out (no valid value):")
    for side, cond, reason in left_out:
        print(f"  {side} / {cond}: {reason}")
else:
    print("No conditions left out.")
