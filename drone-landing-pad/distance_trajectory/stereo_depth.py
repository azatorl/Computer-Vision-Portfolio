import cv2

import numpy as np
import matplotlib.pyplot as plt
import json
import os

# Camera calibration
with open("calib.json", "r") as file:
    calib = json.load(file)

K = np.array(calib["K"])
f = K[0, 0]
B = calib["baseline_m"]

os.makedirs("results", exist_ok=True)

# Stereo matching parameters
block_size = 5

stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=128,
    blockSize=block_size,
    P1=8 * block_size**2,
    P2=32 * block_size**2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=2,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

frames = ["A_000", "B_000", "C_000"]

for frame in frames:

    left = cv2.imread(f"images/left/{frame}.jpg")
    right = cv2.imread(f"images/right/{frame}.jpg")

    if left is None or right is None:
        print(f"Image not found: {frame}")
        continue

    gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    # Disparity calculation
    disparity = stereo.compute(
        gray_left, gray_right
    ).astype(np.float32) / 16.0

    valid = disparity > 0

    # Depth calculation
    depth = np.full(disparity.shape, np.nan)
    depth[valid] = f * B / disparity[valid]

    disparity[~valid] = np.nan

    # Visualization
    fig, ax = plt.subplots(2, 2, figsize=(14, 8))

    ax[0, 0].imshow(cv2.cvtColor(left, cv2.COLOR_BGR2RGB))
    ax[0, 0].set_title("Left Camera")

    ax[0, 1].imshow(cv2.cvtColor(right, cv2.COLOR_BGR2RGB))
    ax[0, 1].set_title("Right Camera")

    im1 = ax[1, 0].imshow(disparity, cmap="turbo")
    ax[1, 0].set_title("Disparity Map")
    fig.colorbar(im1, ax=ax[1, 0], label="Disparity (px)")

    im2 = ax[1, 1].imshow(
        depth, cmap="turbo", vmin=0, vmax=60
    )

    ax[1, 1].set_title("Depth Map")
    fig.colorbar(im2, ax=ax[1, 1], label="Depth (m)")

    for a in ax.ravel():
        a.axis("off")

    fig.suptitle(f"Stereo Depth Analysis - {frame}")
    plt.tight_layout()

    plt.savefig(
        f"results/{frame}_stereo_depth.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nFrame: {frame}")
    print(f"Valid pixels: {100 * np.mean(valid):.2f}%")

    if np.any(valid):
        print(f"Median depth: {np.nanmedian(depth):.2f} m")

print("\nPart 1.1 completed.")
