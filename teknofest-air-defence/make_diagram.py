"""
Draws media/system_pipeline.png (and .svg) for the README.

Usage:
    pip install cairosvg
    python make_diagram.py
"""

import math
from pathlib import Path

import cairosvg

ROOT = Path(__file__).resolve().parent
MEDIA = ROOT / "media"
INK, INK2 = "#191919", "#666666"
C = {"b": "#257de0", "g": "#00b894", "o": "#f47230", "r": "#ec4647", "k": "#999999"}
FILL = {"b": "#eaf2fc", "g": "#eaf8f4", "o": "#fef1ea", "r": "#fdecec", "k": "#f4f4f4"}
FONT = 'font-family="DejaVu Sans, Arial, sans-serif"'


def markers():
    return "".join(
        f'<marker id="m{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" '
        f'markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
        for k, c in C.items())


def t(x, y, s, size=12, anchor="start", fill=INK, bold=False, italic=False):
    w = ' font-weight="bold"' if bold else ""
    it = ' font-style="italic"' if italic else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{w}{it}>{s}</text>'


def box(x, y, w, h, c, title, lines=(), sub=None, plain=()):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{FILL[c]}" stroke="{C[c]}" stroke-width="1.5"/>'
    s += t(x + 16, y + 28, title, 15, bold=True)
    yy = y + 48
    if sub:
        s += t(x + 16, yy, sub, 11, fill=INK2)
        yy += 22
    for i, line in enumerate(lines):
        s += f'<circle cx="{x + 24}" cy="{yy - 4}" r="9" fill="{C[c]}"/>'
        s += t(x + 24, yy, str(i + 1), 11, "middle", "#ffffff", True)
        s += t(x + 40, yy, line, 12)
        yy += 24
    for line in plain:
        s += t(x + 16, yy, line, 12)
        yy += 20
    return s


def arrow(x1, y1, x2, y2, c, label=None, lx=None, ly=None, dash=False, both=False):
    d = ' stroke-dasharray="6 4"' if dash else ""
    ms = f' marker-start="url(#m{c})"' if both else ""
    s = (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{C[c]}" stroke-width="2.2"{d}'
         f'{ms} marker-end="url(#m{c})"/>')
    if label:
        s += t(lx if lx is not None else (x1 + x2) / 2, ly if ly is not None else (y1 + y2) / 2 - 8,
               label, 11, "middle", INK2)
    return s


def save(name, w, h, body):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" {FONT}>'
           f'<defs>{markers()}</defs><rect width="{w}" height="{h}" fill="#ffffff"/>{body}</svg>')
    (MEDIA / f"{name}.svg").write_text(svg)
    cairosvg.svg2png(bytestring=svg.encode(), write_to=str(MEDIA / f"{name}.png"), output_width=w * 2)



def pipeline():
    b = t(30, 38, "From camera to operator screen", 20, bold=True)
    b += t(30, 60, "Video, detection and control path of the air-defence operator station", 12, fill=INK2)
    b += box(30, 90, 230, 150, "k", "Raspberry Pi camera",
             plain=["rpicam-vid, 1280 × 720", "H.264 stream over TCP", "to the laptop"])
    b += box(320, 90, 300, 190, "b", "Detection thread (laptop)",
             ["FFmpeg decodes the stream", "Resize to 640 × 360", "YOLO + ByteTrack (FP16, CUDA)", "Pick the most confident target", "HSV check: red foe / blue friend"],
             sub="yolo_detector.py")
    b += box(680, 90, 290, 190, "g", "Operator station (PyQt5)",
             ["Video with boxes and lock", "Target, confidence, FPS", "Event log", "Range 5 / 10 / 15 m", "Manual / autonomous mode"],
             sub="main.py · arayuz.ui")
    b += arrow(260, 165, 320, 165, "k", "TCP", ly=155)
    b += arrow(620, 185, 680, 185, "b", "Qt signal", ly=175)
    b += box(680, 330, 140, 100, "o", "Joystick", plain=["Yaw / pitch", "aiming"])
    b += box(830, 330, 140, 100, "r", "Arduino", plain=["External", "emergency stop"])
    b += arrow(750, 330, 750, 280, "o", "pygame", lx=785, ly=310)
    b += arrow(900, 330, 900, 280, "r", "serial", lx=930, ly=310)
    b += box(30, 300, 590, 130, "k", "Dataset and training (offline)",
             plain=["Frames recorded from the Pi stream (record_dataset.py) and extracted from videos",
                    "Annotated in CVAT, merged from several sources and split into train / val",
                    "5 classes: rocket, balloon, F-16, drone, helicopter · trained with Ultralytics YOLO"])
    save("system_pipeline", 1000, 460, b)


if __name__ == "__main__":
    pipeline()
    print("Diagram saved to media/")
