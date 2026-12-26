
import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
import csv
import os
import sys
import subprocess

# ==================================================
# 1. CAMERA CALIBRATION
# ==================================================

with open("calib.json") as file:
    calib = json.load(file)

K = np.array(calib["K"], dtype=np.float64)

fx = K[0, 0]
fy = K[1, 1]
cx = K[0, 2]
cy = K[1, 2]

B = calib["baseline_m"]

os.makedirs("results/matches", exist_ok=True)

sift = cv2.SIFT_create(nfeatures=5000)
bf = cv2.BFMatcher(cv2.NORM_L2)

cv2.setRNGSeed(42)


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def load_image(frame, camera):

    path = f"images/{camera}/{frame}.jpg"

    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(path)

    return image


def extract_features(image):

    return sift.detectAndCompute(image, None)


def match_features(des1, des2, ratio=0.75):

    if des1 is None or des2 is None:
        return []

    if len(des2) < 2:
        return []

    raw = bf.knnMatch(des1, des2, k=2)

    good = []

    for pair in raw:

        if len(pair) != 2:
            continue

        m, n = pair

        if m.distance < ratio * n.distance:
            good.append(m)

    unique = []
    used = set()

    for m in sorted(good, key=lambda x: x.distance):

        if m.trainIdx not in used:

            unique.append(m)
            used.add(m.trainIdx)

    return unique


def make_transform(R, t):

    T = np.eye(4)

    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)

    return T


def rotation_angle(R):

    value = (np.trace(R) - 1) / 2

    return np.degrees(
        np.arccos(np.clip(value, -1, 1))
    )


def save_csv(filename, header, rows):

    with open(filename, "w", newline="") as file:

        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


# ==================================================
# 3. MONOCULAR POSE ESTIMATION
# ==================================================

def estimate_monocular(p1, p2):

    if len(p1) < 8:
        return None

    E, mask = cv2.findEssentialMat(
        p1, p2, K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0
    )

    if E is None or mask is None:
        return None

    best = None

    for candidate in E.reshape(-1, 3, 3):

        try:

            count, R, t, pose_mask, _ = cv2.recoverPose(
                candidate,
                p1,
                p2,
                K,
                distanceThresh=10000.0,
                mask=mask.copy()
            )

        except (cv2.error, TypeError):

            count, R, t, pose_mask = cv2.recoverPose(
                candidate,
                p1,
                p2,
                K,
                mask=mask.copy()
            )

        if best is None or count > best[0]:

            best = (count, R, t, pose_mask)

    if best is None or best[0] < 8:
        return None

    return best


# ==================================================
# 4. VISUAL ODOMETRY
# ==================================================

rows1 = []
rows2 = []
logs = []
paths = {}
rotation_results = []

for flight in "ABC":

    print(f"\nPROCESSING FLIGHT {flight}")

    pose1 = np.eye(4)
    pose2 = np.eye(4)

    valid1 = True
    valid2 = True

    path1 = [np.zeros(3)]
    path2 = [np.zeros(3)]

    cumulative_rotation = 0.0

    rows1.append([f"{flight}_000", 0, 0, 0])
    rows2.append([f"{flight}_000", 0, 0, 0])

    left = load_image(f"{flight}_000", "left")

    kpL, desL = extract_features(left)

    for i in range(49):

        frame1 = f"{flight}_{i:03d}"
        frame2 = f"{flight}_{i+1:03d}"

        right = load_image(frame1, "right")
        next_left = load_image(frame2, "left")

        kpR, desR = extract_features(right)
        kpN, desN = extract_features(next_left)

        # ==========================================
        # STEREO FEATURE MATCHING
        # ==========================================

        stereo_matches = match_features(
            desL, desR, ratio=0.85
        )

        points3D = {}
        good_stereo = []

        for m in stereo_matches:

            uL, vL = kpL[m.queryIdx].pt
            uR, vR = kpR[m.trainIdx].pt

            disparity = uL - uR

            if abs(vL - vR) > 1.5:
                continue

            if not 1.0 < disparity < 128:
                continue

            Z = fx * B / disparity

            X = (uL - cx) * Z / fx
            Y = (vL - cy) * Z / fy

            points3D[m.queryIdx] = [X, Y, Z]

            good_stereo.append(m)

        # ==========================================
        # TEMPORAL FEATURE MATCHING
        # ==========================================

        temporal = match_features(
            desL, desN, ratio=0.75
        )

        p1 = np.array([
            kpL[m.queryIdx].pt for m in temporal
        ], dtype=np.float64).reshape(-1, 2)

        p2 = np.array([
            kpN[m.trainIdx].pt for m in temporal
        ], dtype=np.float64).reshape(-1, 2)

        obj = []
        img = []
        pnp_matches = []

        for m in temporal:

            if m.queryIdx in points3D:

                obj.append(points3D[m.queryIdx])
                img.append(kpN[m.trainIdx].pt)

                pnp_matches.append(m)

        obj = np.array(
            obj, dtype=np.float64
        ).reshape(-1, 3)

        img = np.array(
            img, dtype=np.float64
        ).reshape(-1, 2)

        # ==========================================
        # METHOD 1: STEREO PNP
        # ==========================================

        step_length = None
        step_angle = None

        n_pnp = 0
        n_mono = 0

        inlier_matches = []
        mono_matches = []

        if valid1 and len(obj) >= 12:

            success, rvec, tvec, inliers = (
                cv2.solvePnPRansac(
                    obj,
                    img,
                    K,
                    None,
                    iterationsCount=500,
                    reprojectionError=2.0,
                    confidence=0.999,
                    flags=cv2.SOLVEPNP_EPNP
                )
            )

            if success and inliers is not None:

                ids = inliers.ravel()

                n_pnp = len(ids)

                if n_pnp >= 12:

                    rvec, tvec = cv2.solvePnPRefineLM(
                        obj[ids],
                        img[ids],
                        K,
                        None,
                        rvec,
                        tvec
                    )

                    R, _ = cv2.Rodrigues(rvec)

                    T = make_transform(R, tvec)

                    pose1 = pose1 @ np.linalg.inv(T)

                    step_length = np.linalg.norm(tvec)

                    step_angle = rotation_angle(R)

                    cumulative_rotation += step_angle

                    inlier_matches = [
                        pnp_matches[j] for j in ids
                    ]

        if step_length is None:
            valid1 = False

        # ==========================================
        # METHOD 2: MONOCULAR ESSENTIAL MATRIX
        # ==========================================

        if valid1 and valid2:

            mono = estimate_monocular(p1, p2)

            if mono is not None:

                n_mono, R2, t2, mono_mask = mono

                # Stereo-based metric scale
                t2 = t2 * step_length

                T2 = make_transform(R2, t2)

                pose2 = pose2 @ np.linalg.inv(T2)

                mono_matches = [
                    temporal[j]
                    for j in np.flatnonzero(
                        mono_mask.ravel()
                    )
                ]

            else:
                valid2 = False

        else:
            valid2 = False

        # ==========================================
        # STORE CAMERA POSITIONS
        # ==========================================

        if valid1:
            pos1 = pose1[:3, 3].copy()
        else:
            pos1 = np.full(3, np.nan)

        if valid2:
            pos2 = pose2[:3, 3].copy()
        else:
            pos2 = np.full(3, np.nan)

        path1.append(pos1)
        path2.append(pos2)

        rows1.append(
            [frame2, *pos1]
            if valid1 else [frame2, "", "", ""]
        )

        rows2.append(
            [frame2, *pos2]
            if valid2 else [frame2, "", "", ""]
        )

        logs.append([
            frame1,
            frame2,
            len(good_stereo),
            len(temporal),
            len(obj),
            n_pnp,
            n_mono,
            step_length,
            step_angle
        ])

        # ==========================================
        # SAVE INTERMEDIATE MATCHING RESULTS
        # ==========================================

        if i in [0, 20, 43, 44, 48]:

            examples = [
                (
                    "stereo",
                    right,
                    kpR,
                    good_stereo
                ),
                (
                    "pnp",
                    next_left,
                    kpN,
                    inlier_matches
                ),
                (
                    "mono",
                    next_left,
                    kpN,
                    mono_matches
                )
            ]

            for name, image2, kp2, matches in examples:

                visual = cv2.drawMatches(
                    left,
                    kpL,
                    image2,
                    kp2,
                    matches[:100],
                    None,
                    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
                )

                cv2.imwrite(
                    f"results/matches/{frame1}_{name}.jpg",
                    visual
                )

        step_text = (
            f"{step_length:.4f} m"
            if step_length is not None
            else "FAILED"
        )

        print(
            f"{frame1} -> {frame2} | "
            f"Stereo: {len(good_stereo)} | "
            f"PnP: {n_pnp} | "
            f"Mono: {n_mono} | "
            f"Step: {step_text}"
        )

        # Reuse features in the next iteration
        left = next_left
        kpL, desL = kpN, desN

    paths[flight] = (
        np.array(path1),
        np.array(path2)
    )

    net_angle = (
        rotation_angle(pose1[:3, :3])
        if valid1 else None
    )

    rotation_results.append([
        flight,
        net_angle,
        cumulative_rotation,
        valid1
    ])


# ==================================================
# 5. SAVE CSV RESULTS
# ==================================================

save_csv(
    "my_trajectory_method1.csv",
    ["frame", "x", "y", "z"],
    rows1
)

save_csv(
    "my_trajectory_method2.csv",
    ["frame", "x", "y", "z"],
    rows2
)

save_csv(
    "results/motion_log.csv",
    [
        "frame1",
        "frame2",
        "stereo_matches",
        "temporal_matches",
        "pnp_points",
        "pnp_inliers",
        "mono_inliers",
        "step_length_m",
        "rotation_deg"
    ],
    logs
)

with open("results/rotation.txt", "w") as file:

    for flight, net, cumulative, complete in rotation_results:

        net_text = (
            f"{net:.2f}" if net is not None
            else "Unavailable"
        )

        text = (
            f"Flight {flight}: "
            f"Net rotation = {net_text} deg | "
            f"Cumulative rotation = {cumulative:.2f} deg | "
            f"Complete = {complete}"
        )

        print(text)

        file.write(text + "\n")


# ==================================================
# 6. 2D TRAJECTORY COMPARISON
# ==================================================

fig, axes = plt.subplots(
    3, 2, figsize=(13, 14)
)

for i, flight in enumerate("ABC"):

    for path, label in zip(
        paths[flight],
        ["Stereo PnP", "Monocular"]
    ):

        axes[i, 0].plot(
            path[:, 0],
            path[:, 2],
            "-o",
            markersize=2,
            label=label
        )

        axes[i, 1].plot(
            path[:, 2],
            path[:, 1],
            "-o",
            markersize=2,
            label=label
        )

    axes[i, 0].set_title(
        f"Flight {flight} - XZ Plane"
    )

    axes[i, 0].set_xlabel("X (m)")
    axes[i, 0].set_ylabel("Z (m)")

    axes[i, 1].set_title(
        f"Flight {flight} - ZY Plane"
    )

    axes[i, 1].set_xlabel("Z (m)")
    axes[i, 1].set_ylabel("Y (m)")
    axes[i, 1].invert_yaxis()

    for ax in axes[i]:

        ax.grid(True)
        ax.legend()
        ax.set_aspect("equal", adjustable="datalim")

plt.tight_layout()

plt.savefig(
    "results/trajectory_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==================================================
# 7. 3D TRAJECTORIES
# ==================================================

fig = plt.figure(figsize=(16, 5))

for i, flight in enumerate("ABC"):

    ax = fig.add_subplot(
        1, 3, i+1, projection="3d"
    )

    for path, label in zip(
        paths[flight],
        ["Stereo", "Monocular"]
    ):

        ax.plot(
            path[:, 0],
            path[:, 1],
            path[:, 2],
            label=label
        )

    ax.set_title(f"Flight {flight}")

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    ax.legend()

plt.tight_layout()

plt.savefig(
    "results/trajectory_3d.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==================================================
# 8. OFFICIAL CHECKER
# ==================================================

checker = "check_hw5.py"

if not os.path.exists(checker):
    checker = "tools/check_hw5.py"

for method in ["method1", "method2"]:

    result = subprocess.check_output([
        sys.executable,
        checker,
        "trajectory",
        f"my_trajectory_{method}.csv",
        "--details"
    ], text=True)

    print(result)

    with open(
        f"results/check_{method}.txt", "w"
    ) as file:

        file.write(result)

print("\nPART 2 COMPLETED SUCCESSFULLY")
