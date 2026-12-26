import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
import csv
import os
import re
import sys
import subprocess

with open("calib.json") as file:
    calib = json.load(file)

K = np.array(calib["K"])
f = K[0, 0]
cx, cy = K[0, 2], K[1, 2]
B = calib["baseline_m"]
PAD_DIAMETER = 5.0

os.makedirs("results/detections", exist_ok=True)

stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=128,
    blockSize=5,
    P1=8 * 5**2,
    P2=32 * 5**2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=2,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)


# LANDING PAD DETECTION
def detect_pad(image):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    red1 = cv2.inRange(hsv, (0, 90, 35), (12, 255, 255))
    red2 = cv2.inRange(hsv, (165, 90, 35), (179, 255, 255))

    mask = cv2.bitwise_or(red1, red2)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE,
        np.ones((3, 3), np.uint8)
    )

    white = cv2.inRange(
        hsv, (0, 0, 145), (179, 80, 255)
    )

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    best = None
    best_score = -1

    for c in contours:

        area = cv2.contourArea(c)

        if area < 25 or len(c) < 5:
            continue

        ellipse = cv2.fitEllipse(c)

        (u, v), (a, b), angle = ellipse

        major = max(a, b)
        minor = min(a, b)

        if minor < 5 or major / minor > 8:
            continue

        if major > 1000:
            continue

        if (u-major/2 < 0 or v-major/2 < 0 or
            u+major/2 >= image.shape[1] or
            v+major/2 >= image.shape[0]):
            continue

        ellipse_area = np.pi * a * b / 4

        if not 0.70 < area / ellipse_area < 1.20:
            continue

        region = np.zeros(mask.shape, dtype=np.uint8)
        cv2.ellipse(region, ellipse, 255, -1)

        inside = region > 0

        red_ratio = np.mean(mask[inside] > 0)
        white_ratio = np.mean(white[inside] > 0)

        if red_ratio < 0.35:
            continue

        if not 0.02 < white_ratio < 0.55:
            continue

        score = red_ratio + white_ratio

        if score > best_score:
            best_score = score
            best = ellipse

    return best


# CAMERA-TO-PAD DISTANCE
def camera_distance(u, v, Z):

    X = (u - cx) * Z / f
    Y = (v - cy) * Z / f

    return np.sqrt(X**2 + Y**2 + Z**2)


stereo_results = []
size_results = []

for flight in "ABC":

    for i in range(50):

        frame = f"{flight}_{i:03d}"

        left = cv2.imread(f"images/left/{frame}.jpg")
        right = cv2.imread(f"images/right/{frame}.jpg")

        dist_stereo = None
        dist_size = None

        if left is None or right is None:
            stereo_results.append([frame, None])
            size_results.append([frame, None])
            continue

        detection = detect_pad(left)

        output = left.copy()

        if detection is not None:

            (u, v), (a, b), angle = detection

            # MONOCULAR DISTANCE
            diameter_px = max(a, b)

            Z_size = f * PAD_DIAMETER / diameter_px

            dist_size = camera_distance(u, v, Z_size)

            # STEREO DISTANCE
            grayL = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            grayR = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

            disparity = stereo.compute(
                grayL, grayR
            ).astype(np.float32) / 16.0

            pad_mask = np.zeros(grayL.shape, np.uint8)

            inner = ((u, v), (a * 0.6, b * 0.6), angle)

            cv2.ellipse(pad_mask, inner, 255, -1)

            values = disparity[
                (pad_mask > 0) & (disparity > 0)
            ]

            if len(values) >= 10:

                d = np.median(values)

                Z_stereo = f * B / d

                dist_stereo = camera_distance(u, v, Z_stereo)

            # Visualize detection
            cv2.ellipse(output, detection, (0, 255, 0), 3)

            cv2.circle(
                output, (int(u), int(v)),
                4, (0, 255, 255), -1
            )

            text = f"Size: {dist_size:.2f} m"

            if dist_stereo is not None:
                text += f" | Stereo: {dist_stereo:.2f} m"

            cv2.putText(
                output, text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

        else:

            cv2.putText(
                output, "Pad not detected", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 0, 255), 2
            )

        cv2.imwrite(
            f"results/detections/{frame}.jpg",
            output
        )

        stereo_results.append([frame, dist_stereo])
        size_results.append([frame, dist_size])

        print(
            f"{frame} | Stereo: {dist_stereo} "
            f"| Size: {dist_size}"
        )


# SAVE CSV FILES
for filename, data in [
    ("my_distances_stereo.csv", stereo_results),
    ("my_distances_size.csv", size_results)
]:

    with open(filename, "w", newline="") as file:

        writer = csv.writer(file)
        writer.writerow(["frame", "distance_m"])
        writer.writerows(data)


# RUN OFFICIAL CHECKER
checker = "check_hw5.py"

if not os.path.exists(checker):
    checker = "tools/check_hw5.py"

fig, axes = plt.subplots(3, 2, figsize=(13, 14))

for method in ["stereo", "size"]:

    result = subprocess.check_output([
        sys.executable, checker,
        "distance",
        f"my_distances_{method}.csv",
        "--details"
    ], text=True)

    print(result)

    with open(f"results/check_{method}.txt", "w") as file:
        file.write(result)

    pattern = (
        r"([ABC]_\d+)\s+yours\s+"
        r"([\d.]+)\s+m\s+error\s+([+-]?[\d.]+)\s+m"
    )

    matches = re.findall(pattern, result)

    for index, flight in enumerate("ABC"):

        rows = [
            (float(pred), float(err))
            for frame, pred, err in matches
            if frame.startswith(flight)
        ]

        if not rows:
            continue

        estimated = np.array([r[0] for r in rows])
        error = np.array([r[1] for r in rows])

        reference = estimated - error

        axes[index, 0].scatter(
            reference, estimated,
            s=18, label=method
        )

        axes[index, 1].scatter(
            reference, error,
            s=18, label=method
        )

for index, flight in enumerate("ABC"):

    ax = axes[index, 0]
    low, high = ax.get_xlim()
    ax.plot([low, high], [low, high], "k--")
    ax.set_title(f"Flight {flight} - Distance Comparison")
    ax.set_xlabel("Reference distance (m)")
    ax.set_ylabel("Estimated distance (m)")
    ax.grid(True)
    ax.legend()

    ax = axes[index, 1]
    ax.axhline(0, color="black", linestyle="--")
    ax.set_title(f"Flight {flight} - Distance Error")
    ax.set_xlabel("Reference distance (m)")
    ax.set_ylabel("Signed error (m)")
    ax.grid(True)
    ax.legend()

plt.tight_layout()

plt.savefig(
    "results/distance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nPART 1.3 COMPLETED")

