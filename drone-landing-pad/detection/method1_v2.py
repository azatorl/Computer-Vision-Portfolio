"""MEE404 HW3 - Method 1 v2: edge + multiscale Hough + ellipse/ring verification.
No trained models. Does not overwrite previous results. Full dataset -> results/method1_v2.csv.
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "images" / "left"
RESULTS = ROOT / "results"
PREVIEW = ["A_015", "A_030", "A_049", "B_030", "C_030", "C_049"]


def ellipse_arc_coverage(mask, center, axes, angle_deg, radii):
    """Fraction of angles where an ellipse-shaped ring hits a true pixel."""
    H, W = mask.shape
    t = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    a = np.deg2rad(angle_deg)
    ca, sa = np.cos(a), np.sin(a)
    cx, cy = center
    rx, ry = axes
    matched = np.zeros(t.size, dtype=bool)
    valid_any = np.zeros(t.size, dtype=bool)
    for scale in radii:
        u = scale * rx * np.cos(t)
        v = scale * ry * np.sin(t)
        xs = np.rint(cx + u * ca - v * sa).astype(int)
        ys = np.rint(cy + u * sa + v * ca).astype(int)
        good = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        valid_any |= good
        matched[good] |= mask[ys[good], xs[good]]
    if valid_any.mean() < 0.60:
        return 0.0
    return float(matched[valid_any].mean())


def hough_circles_multiscale(blur):
    """Find circular edge structures at small/medium/large scales."""
    proposals = []
    for scale, rmin, rmax, votes in (
        (1.0, 8, 85, 25),
        (0.5, 18, 150, 28),
        (0.5, 115, 165, 38),
    ):
        resized = blur if scale == 1.0 else cv2.resize(
            blur, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
        circles = cv2.HoughCircles(
            resized, cv2.HOUGH_GRADIENT, dp=1.2,
            minDist=max(12, round(70 * scale)), param1=150,
            param2=votes, minRadius=rmin, maxRadius=rmax,
        )
        if circles is not None:
            for cx, cy, r in circles[0][:120]:
                proposals.append((cx / scale, cy / scale, r / scale))
    return proposals


def evaluate(image):
    H, W = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.5)
    edges = cv2.Canny(blur, 75, 150)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    red = np.uint8((((h <= 12) | (h >= 170)) & (s >= 65) & (v >= 30))) * 255
    white = (s <= 85) & (v >= 160)
    edge_near = cv2.dilate(edges, np.ones((3, 3), np.uint8)) > 0
    hough = hough_circles_multiscale(blur)

    # Detect the COMPLETE red component, never base the final box on a small
    # Hough circle sitting inside the letters or inside the red disk.
    best, best_score = None, -1
    tested = []
    for kernel_size in (3, 7):
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        mask = cv2.morphologyEx(red, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 130 or len(contour) < 5:
                continue
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / max(perimeter**2, 1)
            if circularity < 0.32:
                continue
            (cx, cy), (diam1, diam2), angle = cv2.fitEllipse(contour)
            rx, ry = diam1 / 2, diam2 / 2
            if min(rx, ry) < 7 or min(rx, ry) / max(rx, ry) < 0.37:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            if bw < 14 or bh < 14:
                continue
            # A red candidate needs a Hough circle of COMPARABLE scale near it.
            # Tiny circles inside a large pad cannot define its bounding box.
            hough_match = any(
                np.hypot(hx - cx, hy - cy) <= 0.9 * max(rx, ry)
                and (0.42 * min(rx, ry) <= hr <= 1.8 * max(rx, ry))
                for hx, hy, hr in hough
            )
            if not hough_match:
                continue
            white_arc = ellipse_arc_coverage(
                white, (cx, cy), (rx, ry), angle,
                (0.82, 0.88, 0.94, 1.00, 1.06),
            )
            if white_arc < 0.58:
                continue
            edge_arc = ellipse_arc_coverage(
                edge_near, (cx, cy), (rx, ry), angle,
                np.linspace(0.76, 1.12, 21),
            )
            if edge_arc < 0.34:
                continue
            # Confirm that the candidate's interior is a red region.
            local_mask = np.zeros((bh, bw), dtype=np.uint8)
            local_contour = contour - np.array([[[x, y]]])
            cv2.drawContours(local_mask, [local_contour], -1, 255, -1)
            inside = local_mask > 0
            red_fraction = float((red[y:y+bh, x:x+bw][inside] > 0).mean())
            if red_fraction < 0.48:
                continue
            # Select the entire red component, NOT the Hough circle.
            # Expand slightly to include the white outer ring.
            pad = max(3, int(round(0.055 * max(bw, bh))))
            box = (
                max(0, x - pad), max(0, y - pad),
                min(W - 1, x + bw - 1 + pad),
                min(H - 1, y + bh - 1 + pad),
            )
            score = (
                0.38 * white_arc + 0.28 * edge_arc +
                0.20 * red_fraction + 0.14 * min(1, circularity) +
                0.025 * np.log1p(area)
            )
            info = {
                "box": box, "ellipse": ((cx, cy), (diam1, diam2), angle),
                "red": red_fraction, "white": white_arc, "edge": edge_arc,
                "score": score,
            }
            tested.append(info)
            if score > best_score:
                best, best_score = info, score

    return best, edges, red, tested


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', action='store_true', help='Process 6 example images')
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    debug = RESULTS / 'method1_v2_debug'
    debug.mkdir(exist_ok=True)

    frames = PREVIEW if args.preview else [
        f'{flight}_{i:03d}' for flight in 'ABC' for i in range(50)
    ]
    csv_path = RESULTS / ('method1_v2_preview.csv' if args.preview else 'method1_v2.csv')
    times_path = RESULTS / ('method1_v2_preview_times.csv' if args.preview else 'method1_v2_times.csv')
    runtimes = []
    with csv_path.open('w', newline='') as fout, times_path.open('w', newline='') as tfile:
        writer = csv.writer(fout)
        twriter = csv.writer(tfile)
        writer.writerow(['frame', 'x_min', 'y_min', 'x_max', 'y_max'])
        twriter.writerow(['frame', 'milliseconds'])
        for frame in frames:
            paths = [SOURCE / (frame + e) for e in ('.jpg', '.jpeg', '.png', '.JPG', '.PNG')]
            path = next((p for p in paths if p.is_file()), None)
            if path is None:
                raise FileNotFoundError(f'Image missing: {frame}')
            image = cv2.imread(str(path))
            if image is None:
                raise RuntimeError(f'Image unreadable: {path}')
            started = time.perf_counter()
            best, canny, red, _ = evaluate(image)
            ms = (time.perf_counter() - started) * 1000
            runtimes.append(ms)
            twriter.writerow([frame, f'{ms:.2f}'])
            box = best['box'] if best else None
            writer.writerow([frame, *box] if box else [frame, '', '', '', ''])
            print(f'{frame}: {box if box else "NO PAD"} | {ms:.0f} ms', flush=True)
            if args.preview or frame in PREVIEW:
                out = image.copy()
                if best:
                    cv2.ellipse(out, best['ellipse'], (0, 255, 0), 2)
                    cv2.rectangle(out, box[:2], box[2:], (255, 0, 0), 2)
                else:
                    cv2.putText(out, 'NO PAD', (25, 45),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imwrite(str(debug / f'{frame}_final.jpg'), out)
                cv2.imwrite(str(debug / f'{frame}_canny.jpg'), canny)
                cv2.imwrite(str(debug / f'{frame}_red_mask.jpg'), red)
    print(f'CSV: {csv_path.resolve()}')
    print(f'Average: {np.mean(runtimes):.1f} ms/image')
    print('Evaluation: python3 tools/check_detections.py results/method1_v2.csv --details')


if __name__ == '__main__':
    main()
