"""Report charts: occupancy timeline, congestion level, calibration fit, top-view heatmap."""
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOS_ORDER = "ABCDEF"
LOS_HEX = {"A": "#4caf50", "B": "#8bc34a", "C": "#ffeb3b", "D": "#ff9800", "E": "#ff5722", "F": "#f44336"}


def make_charts(out_dir, summary, grid=None, cum=None, bev_bg=None):
    rows = list(csv.DictReader(open(os.path.join(out_dir, "per_frame_metrics.csv"))))
    t = np.array([float(r["time_s"]) for r in rows])
    n = np.array([int(r["people_in_view"]) for r in rows])
    ff = np.array([int(r["unique_footfall_so_far"]) for r in rows])
    los = [r["los"] for r in rows]

    fig, ax = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    ax[0].fill_between(t, n, step="mid", alpha=0.25, color="#1f6feb")
    ax[0].plot(t, n, color="#1f6feb", lw=1, drawstyle="steps-mid", label="People in view")
    ax2 = ax[0].twinx()
    ax2.plot(t, ff, color="#d6336c", lw=1.6, label="Cumulative unique footfall")
    ax[0].set_ylabel("People in view"); ax2.set_ylabel("Unique footfall", color="#d6336c")
    ax[0].spines[["top"]].set_visible(False); ax2.spines[["top"]].set_visible(False)
    h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax[0].legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=8)
    for i in range(len(t)):
        ax[1].axvspan(t[i] - 0.05, t[i] + 0.05 + (t[1] - t[0] if len(t) > 1 else 0.1), color=LOS_HEX[los[i]], lw=0)
    ax[1].set_yticks([]); ax[1].set_ylabel("LOS", rotation=0, labelpad=14, va="center")
    ax[1].set_xlabel("Time (s)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=LOS_HEX[c]) for c in LOS_ORDER]
    ax[1].legend(handles, list(LOS_ORDER), ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.9), frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chart_timeline.png"), dpi=170)
    plt.close(fig)

    sp = os.path.join(out_dir, "calibration_samples.npy")
    cal = summary.get("calibration", {})
    if os.path.exists(sp) and "slope" in cal:
        s = np.load(sp)
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.scatter(s[:, 0], s[:, 1], s=3, alpha=0.2, color="#888", label="each detected person")
        if cal.get("band_y"):
            ax.scatter(cal["band_y"], cal["band_h"], s=46, color="#1f6feb", zorder=3, label="median per image band")
        ys = np.linspace(cal["y_horizon"], s[:, 0].max() + 20, 50)
        ax.plot(ys, cal["slope"] * ys + cal["intercept"], color="#d6336c", lw=2,
                label=f"fit: camera height = {cal['cam_height_m']:.1f} m")
        ax.axhline(0, color="#999", lw=0.8)
        ax.set_xlabel("Foot position y (pixels from top)"); ax.set_ylabel("Person height (pixels)")
        ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "chart_calibration.png"), dpi=170); plt.close(fig)

    if grid is not None and cum is not None:
        fig, ax = plt.subplots(figsize=(5.4, 5))
        ext = [grid.x0, grid.x1, grid.z0, grid.z1]
        if bev_bg is not None:
            ax.imshow(bev_bg[..., ::-1], extent=ext, alpha=0.55)
        m = np.ma.masked_less(cum, cum.max() * 0.06 if cum.max() > 0 else 1)
        im = ax.imshow(m, extent=ext, cmap="turbo", alpha=0.75, vmax=np.percentile(cum[cum > 0], 99.5))
        cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("Footfall heat (person-seconds per m²)")
        ax.set_xlabel("Lateral position X (m)"); ax.set_ylabel("Distance from camera Z (m)")
        ax.set_title("Top-view footfall density map", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "chart_topview_heatmap.png"), dpi=170); plt.close(fig)
