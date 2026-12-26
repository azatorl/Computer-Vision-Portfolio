# TEKNOFEST 2026 Air Defence System: Vision and Operator Station

Real-time target detection, tracking and friend/foe classification for the **TEKNOFEST 2026 Air Defence Systems** student competition, with a PyQt5 operator station.

**Team Satürn · Computer vision · 2025–2026**

![Operator station](media/operator_station.png)

*The operator station, rendered from the real `main.py` and `arayuz.ui` with a synthetic test frame (no camera or trained model attached). The locked target is drawn in green.*

## The task

In the competition the system has to find targets at 5, 10 and 15 m and hit balloons, while telling apart red (foe) and blue (friend) targets. This folder holds the vision side: the dataset pipeline, the YOLO detection and tracking thread, and the operator interface.

## My work

- Collected and prepared about 12,000 images, and annotated them in CVAT
- Wrote the dataset tools: recording from the Pi stream, frame extraction, merging sources, train/val split
- Trained and tested Ultralytics YOLO models (2-class, then 5-class)
- Built the detection thread and the PyQt5 operator station, and streamed the Raspberry Pi camera to the laptop

## How it works

![System pipeline](media/system_pipeline.png)

1. **Camera stream:** the Raspberry Pi camera sends 1280 × 720 H.264 video over TCP (`rpicam-vid --listen`).
2. **Decoding:** FFmpeg decodes the stream on the laptop into raw BGR frames.
3. **Detection and tracking:** each frame is resized to 640 × 360 and passed to YOLO with ByteTrack (`imgsz=320`, FP16 on CUDA) so targets keep their IDs between frames.
4. **Main target:** the most confident detection becomes the main target; it is "locked" when its centre is within 60 px of the image centre.
5. **Friend or foe:** an HSV check inside the box counts red (hue 0–10, 170–179) and blue (hue 90–135) pixels; the larger share above 15 % decides foe or friend.
6. **Operator station:** the GUI draws every box, the lock state, confidence, YOLO FPS and inference time, and keeps a time-stamped event log. A joystick aims the system (yaw/pitch) and an Arduino provides an external emergency stop over serial.

## Dataset

| Version | Classes | Notes |
| --- | --- | --- |
| [`config/data_2class.yaml`](config/data_2class.yaml) | rocket, balloon | First model |
| [`config/data_5class.yaml`](config/data_5class.yaml) | rocket, balloon, F-16, drone, helicopter | Merged dataset, about 10,900 label files |

The images and trained weights are not included in the repository.

## Folder contents

```
teknofest-air-defence/
├── gui/
│   ├── main.py              Operator station window (PyQt5)
│   ├── arayuz.ui            Qt Designer layout
│   ├── yolo_detector.py     Stream decoding, YOLO + ByteTrack, friend/foe check
│   ├── namlu_gostergesi.py  Radar-style direction indicator
│   └── joystick_thread.py   Joystick reader (pygame)
├── inference/               Stand-alone live detection scripts
├── dataset_tools/           Recording, frame extraction, merging and splitting
├── config/                  Dataset YAML files
├── make_diagram.py          Draws the pipeline diagram
└── start_gui.sh             Starts the operator station
```

## Running

```bash
pip install -r ../requirements.txt
# On the Raspberry Pi
rpicam-vid -t 0 --width 1280 --height 720 --framerate 60 --inline --nopreview --listen -o tcp://0.0.0.0:8888
# On the laptop
export AIRDEF_MODEL=path/to/best.pt          # trained weights
export AIRDEF_STREAM=tcp://<pi-address>:8888
./start_gui.sh
```

Keys `1`, `2`, `3` (or the mouse wheel) set the range to 5, 10 or 15 m. Set the Arduino port in `main.py` (`COM3` by default).

## Notes

- Interface text and code comments are in Turkish.
- The fire result shown in the event log is simulated in software; the GUI does not control any hardware other than reading the joystick and the emergency-stop signal.
- Fixed in this version: `joystick_thread.py` had `run()` outside the class, so the joystick was never read. It is now a method of the thread and polls at about 50 Hz.
