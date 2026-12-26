"""
Builds the README figures from the result files in results/.

Usage:
    python make_figures.py
Requires: numpy, matplotlib, opencv-python
"""

import csv
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RES, MEDIA = ROOT / "results", ROOT / "media"
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00b894", "#9aa0a6"
FLIGHTS = "ABC"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.edgecolor": "#cccccc", "axes.labelcolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666"})


def read(name):
    with open(RES / name) as f:
        rows = list(csv.DictReader(f))
    return rows


def method_comparison():
    # Correct detections out of 150 frames, from the course checker output
    methods = ["Canny + Hough\n(baseline)", "HSV colour\nmask", "Multiscale Hough\n+ ellipse check",
               "v2 + colour &\ntemporal check"]
    correct = np.array([67, 87, 114, 148])
    pct = correct / 150 * 100
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    colours = [GREY, GREY, GREY, BLUE]
    bars = ax.bar(methods, pct, color=colours, width=0.6)
    for b, p, c in zip(bars, pct, correct):
        ax.text(b.get_x() + b.get_width() / 2, p + 1.5, f"{p:.1f}%  ({c}/150)",
                ha="center", color="#191919", fontsize=10)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Frames with the pad found correctly")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Landing-pad detection: each version of the classical pipeline", x=0.08,
                 ha="left", fontsize=14, color="#191919")
    fig.savefig(MEDIA / "method_comparison.png", dpi=150, bbox_inches="tight", facecolor="white")


def distances():
    stereo = {r["frame"]: r["distance_m"] for r in read("my_distances_stereo.csv")}
    size = {r["frame"]: r["distance_m"] for r in read("my_distances_size.csv")}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, fl in zip(axes, FLIGHTS):
        frames = [f"{fl}_{i:03d}" for i in range(50)]
        def series(d):
            return np.array([float(d[f]) if d.get(f) not in (None, "", "None") else np.nan for f in frames])
        ax.plot(range(50), series(stereo), color=BLUE, lw=2, label="Stereo disparity")
        ax.plot(range(50), series(size), color=ORANGE, lw=2, label="Known pad size (5 m)")
        ax.set_title(f"Flight {fl}", color="#191919", fontsize=12)
        ax.set_xlabel("Frame")
        ax.grid(axis="y", color="#eeeeee")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Camera-to-pad distance (m)")
    axes[0].legend(frameon=False, labelcolor="#191919")
    fig.suptitle("Distance to the pad from two independent methods", x=0.06, ha="left",
                 fontsize=14, color="#191919")
    fig.tight_layout()
    fig.savefig(MEDIA / "distance_estimates.png", dpi=150, bbox_inches="tight", facecolor="white")


def trajectories():
    m1 = read("my_trajectory_method1.csv")
    m2 = read("my_trajectory_method2.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, fl in zip(axes, FLIGHTS):
        for rows, col, lab in ((m1, BLUE, "Stereo PnP"), (m2, ORANGE, "Monocular essential matrix")):
            pts = np.array([[float(r["x"]), float(r["z"])] for r in rows if r["frame"].startswith(fl) and r["x"] not in ("", "None")])
            ax.plot(pts[:, 0], pts[:, 1], color=col, lw=2, label=lab)
            ax.plot(*pts[0], "o", color=col, ms=6)
        ax.set_title(f"Flight {fl}", color="#191919", fontsize=12)
        ax.set_xlabel("x (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(color="#eeeeee")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("z, forward (m)")
    axes[0].legend(frameon=False, labelcolor="#191919", loc="upper left", fontsize=9)
    fig.suptitle("Camera trajectory from visual odometry (top view, start = dot)", x=0.06,
                 ha="left", fontsize=14, color="#191919")
    fig.tight_layout()
    fig.savefig(MEDIA / "trajectories.png", dpi=150, bbox_inches="tight", facecolor="white")


def detection_grid():
    """2 x 2 grid of detector outputs, including a frame where the pad is not visible."""
    names = [("detection_A030.jpg", "Flight A, frame 30"), ("detection_B030.jpg", "Flight B, frame 30"),
             ("detection_C015.jpg", "Flight C, frame 15"), ("detection_C049_no_pad.jpg", "Flight C, frame 49: no pad")]
    tiles = []
    for fn, label in names:
        im = cv2.resize(cv2.imread(str(MEDIA / fn)), (640, 360), interpolation=cv2.INTER_AREA)
        bar = np.full((34, 640, 3), 255, np.uint8)
        cv2.putText(bar, label, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (25, 25, 25), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, im]))
    v = np.full((tiles[0].shape[0], 8, 3), 255, np.uint8)
    top, bottom = np.hstack([tiles[0], v, tiles[1]]), np.hstack([tiles[2], v, tiles[3]])
    grid = np.vstack([top, np.full((8, top.shape[1], 3), 255, np.uint8), bottom])
    cv2.imwrite(str(MEDIA / "detection_examples.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 86])


if __name__ == "__main__":
    method_comparison()
    distances()
    trajectories()
    detection_grid()
    print("Figures saved to media/")
