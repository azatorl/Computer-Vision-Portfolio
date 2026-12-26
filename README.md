# Computer Vision Portfolio

Computer-vision projects by **Azat Oral**, Mechatronics Engineering, İzmir Kâtip Çelebi University: deep-learning detection running live on a robot system, and classical vision measured against ground truth.

## Projects

### [TEKNOFEST 2026 Air Defence: Vision and Operator Station](teknofest-air-defence/)

<a href="teknofest-air-defence/"><img src="teknofest-air-defence/media/operator_station.png" width="100%" alt="Operator station"></a>

Real-time detection, tracking and friend/foe classification for a student competition team, streamed from a Raspberry Pi camera to a PyQt5 operator station.

- 5-class YOLO detector with ByteTrack tracking (FP16, CUDA)
- HSV-based friend/foe check (red foe, blue friend)
- About 12,000 images prepared and annotated in CVAT; tools for recording, merging and splitting datasets
- Operator station with target lock, live statistics, event log, joystick aiming and emergency stop

`Python` · `Ultralytics YOLO` · `ByteTrack` · `OpenCV` · `PyQt5` · `FFmpeg` · `Raspberry Pi` · `CVAT`

### [Drone Landing-Pad Vision](drone-landing-pad/)

<a href="drone-landing-pad/"><img src="drone-landing-pad/media/detection_examples.jpg" width="100%" alt="Landing-pad detection examples"></a>

Classical pipeline on simulated stereo drone flights, without trained models.

- Landing-pad detection improved from 44.7 % to **98.7 %** (148 / 150 frames) over four versions
- Distance to the pad from stereo disparity and from the known pad size
- Camera trajectory from stereo PnP and monocular visual odometry

`Python` · `OpenCV` · `Hough transform` · `SGBM stereo` · `SIFT` · `PnP / essential matrix`

## Setup

```bash
pip install -r requirements.txt
```

Each project folder has its own README with details, results and run instructions.
