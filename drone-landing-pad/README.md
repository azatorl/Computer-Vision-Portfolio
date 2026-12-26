# Drone Landing-Pad Vision

Classical computer vision on simulated drone flights: find the landing pad, measure the distance to it, and recover the camera trajectory. No trained models are used.

**MEE404 Computer Vision · İzmir Kâtip Çelebi University · 2026**

![Detection examples](media/detection_examples.jpg)

*The detector finds the İKÇÜ pad and ignores the yellow sign next to it. When the pad leaves the view (bottom right) it reports no pad instead of a false detection.*

## Dataset

Three simulated flights (A, B, C), 50 stereo frames each, 1280 × 720. The cameras share the same intrinsics (f = 640 px) with a 0.40 m baseline, and the image pairs are already rectified ([`calib.json`](distance_trajectory/calib.json)).

![Dataset overview](media/dataset_overview.jpg)

## 1. Landing-pad detection

![Method comparison](media/method_comparison.png)

I improved the detector in four steps and scored each one on all 150 frames with the course checker:

| Version | Idea | Correct |
| --- | --- | --- |
| Baseline | Canny edges + Hough circles | 67 / 150 (44.7 %) |
| HSV mask | Red colour segmentation | 87 / 150 (58.0 %) |
| v2 | Multiscale Hough + ellipse and ring verification | 114 / 150 (76.0 %) |
| **v3** | **v2 + colour purity check + temporal consistency between frames** | **148 / 150 (98.7 %)** |

The final version ([`detection/method1_v3.py`](detection/method1_v3.py)) scores 100 % on flights A and B and 96 % on flight C, with one wrong detection and one false alarm, at about 100 ms per frame in Python. A SIFT + RANSAC homography matcher ([`method3_sift.py`](detection/method3_sift.py)) was tried as an alternative.

## 2. Distance to the pad

Two independent estimates for every frame ([`distance_estimation.py`](distance_trajectory/distance_estimation.py)):

- **Stereo:** SGBM disparity at the pad centre, Z = f · B / d
- **Known size:** the pad is 5 m across, Z = f · D / d<sub>pixels</sub>

![Distance estimates](media/distance_estimates.png)

The two methods agree closely on flights A and C. On flight B the size-based estimate is much larger in the first half, which points to an underestimated pad diameter in those frames; the stereo estimate stays smooth throughout.

<p align="center">
  <img src="media/distance_A020.jpg" width="640" alt="Detected pad with both distance estimates">
</p>

## 3. Camera trajectory (visual odometry)

[`trajectory.py`](distance_trajectory/trajectory.py) matches SIFT features (ratio test) between consecutive frames and chains the relative poses in two ways:

- **Stereo PnP:** 3D points from the disparity of left–right matches (Z = f · B / d), then solvePnPRansac against the next frame (metric scale)
- **Monocular:** essential matrix and pose recovery from the left camera only

![Trajectories](media/trajectories.png)

Flights A and B follow straight paths and flight C a curved one. Both methods recover the same shape; on the curve of flight C they drift apart by a few metres.

![Stereo feature matches](media/stereo_matches_A020.jpg)

## Folder contents

```
drone-landing-pad/
├── detection/
│   ├── method1_v3.py        Final detector (needs method1_v2.py)
│   ├── method1_v2.py        Multiscale Hough + ellipse verification
│   ├── method3_sift.py      SIFT + homography alternative
│   ├── compare_methods.py   Runs the course checker on every method
│   ├── dataset_overview.py  Builds the dataset overview image
│   └── check_data.py        Dataset sanity check
├── distance_trajectory/
│   ├── stereo_depth.py         Disparity and depth maps
│   ├── distance_estimation.py  Stereo vs. known-size distance
│   ├── trajectory.py           Stereo PnP and monocular visual odometry
│   └── calib.json              Camera calibration
├── results/                 Detections, timings, distances and trajectories (CSV)
├── media/                   Figures
└── make_figures.py          Rebuilds the figures from results/
```

## Running

The scripts expect the course images in `images/left` and `images/right` next to them (not included). The course checker (`tools/check_detections.py`) is also not included.

```bash
cd detection && python method1_v3.py            # writes results/method1_v3.csv
cd ../distance_trajectory && python distance_estimation.py && python trajectory.py
python ../make_figures.py
```
