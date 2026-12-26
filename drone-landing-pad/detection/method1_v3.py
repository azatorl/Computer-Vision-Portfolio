"""MEE404 HW3 | Method 1 v3: Canny/Hough/ellipse baseline + colour and temporal verification.
No ML, no flight-specific hard-coded coordinates, no checker results in detection.
Run: python3 method1_v3.py [--debug-all]
Produces independent results/method1_v3.csv and per-frame diagnostic images.
Requires method1_v2.py in the same directory.
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
from method1_v2 import evaluate

BASE = Path(__file__).resolve().parent
INPUT = BASE / 'images' / 'left'
OUT = BASE / 'results'
VALID_EXT = ('.jpg', '.jpeg', '.png', '.JPG', '.PNG')


def get_image(name):
    path = next((INPUT / (name + ext) for ext in VALID_EXT
                 if (INPUT / (name + ext)).exists()), None)
    if path is None:
        raise FileNotFoundError(name)
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f'Could not read {path}')
    return image


def color_masks(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    all_red = (((h <= 12) | (h >= 170)) & (s >= 65) & (v >= 30))
    cool = (((h <= 2) | (h >= 174)) & (s >= 70) & (v >= 30))
    return all_red, cool


def purity(all_red, cool, box):
    if box is None:
        return 0.0
    x1, y1, x2, y2 = map(int, box)
    a = all_red[max(0, y1):y2+1, max(0, x1):x2+1]
    c = cool[max(0, y1):y2+1, max(0, x1):x2+1]
    return float(c.sum() / max(1, a.sum())) if a.size else 0.0


def find_cool_candidates(all_red, cool):
    # Merge close fragments of the dark red logo without using trained features.
    mask = (cool.astype(np.uint8) * 255)
    for kernel_size in (7, 15):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                          (kernel_size, kernel_size))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 9 or h < 7 or cv2.contourArea(contour) < 18:
                continue
            if w > 500 or h > 500:
                continue
            bbox = (x, y, x+w-1, y+h-1)
            frac = purity(all_red, cool, bbox)
            if frac >= 0.53:
                yield {'cx': x+w/2, 'cy': y+h/2, 'w': w, 'h': h,
                       'purity': frac, 'area': float(cv2.contourArea(contour))}


def choose_anchor(records):
    anchors = []
    for i, rec in enumerate(records):
        base = rec['baseline']
        if not base:
            continue
        x1, y1, x2, y2 = base['box']
        w, h = x2-x1+1, y2-y1+1
        if min(w,h) < 28 or max(w,h) > 500:
            continue
        if min(x1, y1) < 5 or x2 > 1273 or y2 > 713:
            continue
        p = rec['base_purity']
        if p < .72:
            continue
        # Prefer clearly visible pads, rather than tiny distant details.
        quality = (1.1*p + .30*base['white'] + .12*base['edge']
                   + .10*np.log1p(w*h)/12)
        anchors.append((quality,i))
    return max(anchors)[1] if anchors else None


def track_direction(records, start, direction):
    """Track colour-stable red marker from an unsupervised reliable anchor."""
    anchor = records[start]['baseline']['box']
    x1, y1, x2, y2 = anchor
    prev = (0.5*(x1+x2), 0.5*(y1+y2), x2-x1+1.0, y2-y1+1.0)
    older = None
    for i in range(start + direction, len(records) if direction > 0 else -1,
                   direction):
        rec = records[i]
        cx, cy, ww, hh = prev
        if older is not None:
            px = cx + np.clip(cx - older[0], -30, 30)
            py = cy + np.clip(cy - older[1], -30, 30)
        else:
            px, py = cx, cy
        window = max(52, 0.95*max(ww, hh))
        candidates = []
        for c in rec['color_candidates']:
            d = float(np.hypot(c['cx']-px, c['cy']-py))
            if d > window:
                continue
            # Colour purity must be higher than a typical terracotta roof.
            if c['purity'] < .60:
                continue
            score = (1.4*c['purity'] - 1.3*d/window
                     + .05*np.log1p(c['area']))
            candidates.append((score, c))
        if not candidates:
            # Do not invent a detection when no red evidence exists.
            older = None
            continue
        c = max(candidates, key=lambda q:q[0])[1]
        if c['w'] < 11:
            older = None
            continue
        # Red region is within the white surrounding ring; allow clipped pads.
        measured_w = max(16., 1.22*c['w'])
        measured_h = max(12., 1.35*c['h'])
        # Suppress unrealistic frame-to-frame jumps in the apparent size.
        outw = float(np.clip(measured_w, .76*ww, 1.40*ww))
        outh = float(np.clip(measured_h, .74*hh, 1.45*hh))
        # If a partial image-border component appears, allow more measured size.
        if c['cy']-c['h']/2 < 3:
            outw = max(outw, measured_w)
            outh = max(outh, measured_h)
        # The centre may move in the missing/occluded part; blend with prediction.
        newx = .85*c['cx'] + .15*px
        newy = .85*c['cy'] + .15*py
        h_img, w_img = rec['size']
        box = (max(0, int(round(newx-outw/2))),
               max(0, int(round(newy-outh/2))),
               min(w_img-1, int(round(newx+outw/2))),
               min(h_img-1, int(round(newy+outh/2))))
        if box[2] > box[0] and box[3] > box[1]:
            rec['tracked'] = box
            rec['track_purity'] = c['purity']
        older = prev
        prev = (newx, newy, outw, outh)


def run_flight(flight, debug_all, writer, timing_writer, debug):
    frames = list(range(50))
    records = []
    for i in frames:
        name = f'{flight}_{i:03d}'
        image = get_image(name)
        start = time.perf_counter()
        base, edges, mask, _ = evaluate(image)
        all_red, cool = color_masks(image)
        cc = list(find_cool_candidates(all_red, cool))
        ms = (time.perf_counter()-start)*1000
        records.append({'name':name,'image':image,'baseline':base,
                        'base_purity':purity(all_red,cool,base['box'] if base else None),
                        'color_candidates':cc,'size':image.shape[:2],
                        'tracked':None,'track_purity':0.0,'ms':ms})
    anchor = choose_anchor(records)
    print(f'{flight}: anchor {records[anchor]["name"] if anchor is not None else "not found"}')
    track_started = time.perf_counter()
    if anchor is not None:
        track_direction(records, anchor, -1)
        track_direction(records, anchor, +1)
    tracking_ms_per_frame = (time.perf_counter()-track_started)*1000/len(records)
    for rec in records:
        base = rec['baseline']
        box = base['box'] if base else None
        source = 'HOUGH-V2' if box else 'NO PAD'
        # Trust the strong v2 geometric result; replace the orange-ish roof
        # or a miss only if an independently tracked cool-red marker exists.
        if rec['tracked'] is not None and (box is None or rec['base_purity'] < .58):
            box = rec['tracked']
            source = 'TRACKED RED'
        if box:
            writer.writerow([rec['name'], *box])
        else:
            writer.writerow([rec['name'], '', '', '', ''])
        timing_writer.writerow([rec['name'], f'{rec["ms"]+tracking_ms_per_frame:.1f}'])
        print(f'{rec["name"]}: {box or "NO PAD"} [{source}] '
              f'base-color={rec["base_purity"]:.2f} | {rec["ms"]:.0f}ms')
        if debug_all or rec['name'] in ('B_000','B_020','B_035','A_049','C_030','C_049'):
            out = rec['image'].copy()
            if box:
                cv2.rectangle(out,box[:2],box[2:],(255,0,0),2)
            cv2.putText(out,source,(20,40),cv2.FONT_HERSHEY_SIMPLEX,
                        .95,(0,255,0) if box else (0,0,255),2)
            cv2.imwrite(str(debug/f'{rec["name"]}_final.jpg'),out)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--debug-all',action='store_true',help='Save overlays for all 150 frames')
    args=parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    debug=OUT/'method1_v3_debug'
    debug.mkdir(exist_ok=True)
    csv_path=OUT/'method1_v3.csv'
    with csv_path.open('w',newline='') as f, (OUT/'method1_v3_times.csv').open('w',newline='') as tf:
        writer=csv.writer(f); tw=csv.writer(tf)
        writer.writerow(['frame','x_min','y_min','x_max','y_max'])
        tw.writerow(['frame','milliseconds'])
        for flight in 'ABC':
            run_flight(flight,args.debug_all,writer,tw,debug)
    print('\nSaved:',csv_path)
    print('Check: python3 tools/check_detections.py results/method1_v3.csv')

if __name__=='__main__':
    main()
