#!/usr/bin/env python3
"""MEE404 HW3 - optional third method: SIFT + ratio test + RANSAC homography.
No trained models. Use from HW3_LandingPad root:
    python3 method3_sift.py --preview
    python3 method3_sift.py
This is an exploratory baseline, not guaranteed to outperform other methods.
"""
from pathlib import Path
import argparse
import csv
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
IMAGES = ROOT / 'images' / 'left'
REFERENCE = ROOT / 'images' / 'pad_reference.png'
RESULTS = ROOT / 'results'
DEBUG = RESULTS / 'method3_sift_debug'
PREVIEW = ['A_000', 'A_015', 'A_030', 'A_049', 'B_000', 'B_015', 'B_030', 'B_049', 'C_030', 'C_049']


def find_frame(stem):
    for ext in ('.jpg', '.jpeg', '.png', '.JPG', '.PNG'):
        p = IMAGES / (stem + ext)
        if p.is_file():
            return p
    raise FileNotFoundError(f'Frame missing: {stem}')


def valid_quad(quad, w, h):
    q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    if not np.isfinite(q).all():
        return False
    area = abs(cv2.contourArea(q))
    if area < 80 or area > 0.70 * w * h:
        return False
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    side_lengths = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
    if side_lengths.min() < 7 or side_lengths.max() > 8 * side_lengths.min():
        return False
    center = q.mean(axis=0)
    if not (0 <= center[0] < w and 0 <= center[1] < h):
        return False
    # Do not accept an almost entirely off-screen projected polygon.
    intersection = cv2.intersectConvexConvex(
        q.reshape(-1, 1, 2),
        np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32).reshape(-1, 1, 2)
    )[0]
    return intersection / area >= .40


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', action='store_true', help='Run only selected test frames')
    args = parser.parse_args()

    if not hasattr(cv2, 'SIFT_create'):
        raise RuntimeError('Your OpenCV build lacks SIFT. Check python3 -c "import cv2; print(cv2.__version__)"')
    reference = cv2.imread(str(REFERENCE))
    if reference is None:
        raise FileNotFoundError(f'Cannot read: {REFERENCE}')

    sift = cv2.SIFT_create(nfeatures=2800, contrastThreshold=0.015)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    ref_banks = []
    for size in (256, 512, 1024):
        resized = cv2.resize(reference, (size, size), interpolation=cv2.INTER_AREA)
        kpts, desc = sift.detectAndCompute(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY), None)
        if desc is not None:
            ref_banks.append((size, kpts, desc))

    RESULTS.mkdir(parents=True, exist_ok=True)
    DEBUG.mkdir(parents=True, exist_ok=True)
    frames = PREVIEW if args.preview else [f'{flight}_{i:03d}' for flight in 'ABC' for i in range(50)]
    out_csv = RESULTS / ('method3_sift_preview.csv' if args.preview else 'method3_sift.csv')
    durations = []

    with out_csv.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['frame', 'x_min', 'y_min', 'x_max', 'y_max'])
        for frame in frames:
            img = cv2.imread(str(find_frame(frame)))
            if img is None:
                raise RuntimeError(f'Unreadable frame: {frame}')
            H_img, W_img = img.shape[:2]
            tic = time.perf_counter()
            img_kp, img_desc = sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
            best_box, best_quad, best_score = None, None, -1
            best_info = None

            if img_desc is not None:
                for size, ref_kp, ref_desc in ref_banks:
                    nearest = matcher.knnMatch(ref_desc, img_desc, k=2)
                    good = [m for m, n in nearest if m.distance < 0.75 * n.distance]
                    if len(good) < 8:
                        continue
                    p_ref = np.float32([ref_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                    p_img = np.float32([img_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                    homography, inliers = cv2.findHomography(p_ref, p_img, cv2.RANSAC, 4.0)
                    if homography is None or inliers is None:
                        continue
                    n_inliers = int(inliers.sum())
                    if n_inliers < 9 or n_inliers / len(good) < 0.45:
                        continue
                    corners = np.float32([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]]).reshape(-1, 1, 2)
                    quad = cv2.perspectiveTransform(corners, homography)
                    if not valid_quad(quad, W_img, H_img):
                        continue
                    xx = quad[:, 0, 0]
                    yy = quad[:, 0, 1]
                    x1 = max(0, int(np.floor(xx.min())))
                    y1 = max(0, int(np.floor(yy.min())))
                    x2 = min(W_img - 1, int(np.ceil(xx.max())))
                    y2 = min(H_img - 1, int(np.ceil(yy.max())))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    score = n_inliers + 0.10 * (n_inliers / len(good))
                    if score > best_score:
                        best_score, best_box, best_quad = score, (x1, y1, x2, y2), quad
                        best_info = f'{n_inliers} inliers / {len(good)} matches, ref={size}'

            durations.append((time.perf_counter() - tic) * 1000)
            writer.writerow([frame, *best_box] if best_box else [frame, '', '', '', ''])
            print(f'{frame}: {best_box if best_box else "NO PAD"} | {best_info or "insufficient reliable matches"}', flush=True)
            if args.preview or frame in PREVIEW:
                vis = img.copy()
                if best_box:
                    cv2.polylines(vis, [np.int32(best_quad)], True, (0, 255, 0), 2)
                    cv2.rectangle(vis, best_box[:2], best_box[2:], (255, 0, 0), 2)
                else:
                    cv2.putText(vis, 'NO PAD', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imwrite(str(DEBUG / (frame + '_final.jpg')), vis)

    print(f'CSV: {out_csv}')
    print(f'Mean runtime: {np.mean(durations):.1f} ms/frame')
    if not args.preview:
        print('Check: python3 tools/check_detections.py results/method3_sift.csv')


if __name__ == '__main__':
    main()
