# Computer Vision Portfolio

Computer-vision work by **Azat Oral**, Mechatronics Engineering, İzmir Kâtip Çelebi University: deep-learning detection running live on a robot system.

## Project

### [TEKNOFEST 2026 Air Defence: Vision and Operator Station](teknofest-air-defence/)

<a href="teknofest-air-defence/"><img src="teknofest-air-defence/media/operator_station.png" width="100%" alt="Operator station"></a>

Real-time detection, tracking and friend/foe classification for a student competition team, streamed from a Raspberry Pi camera to a PyQt5 operator station.

- 5-class YOLO detector with ByteTrack tracking (FP16, CUDA)
- HSV-based friend/foe check (red foe, blue friend)
- About 12,000 images prepared and annotated in CVAT; tools for recording, merging and splitting datasets
- Operator station with target lock, live statistics, event log, joystick aiming and emergency stop

`Python` · `Ultralytics YOLO` · `ByteTrack` · `OpenCV` · `PyQt5` · `FFmpeg` · `Raspberry Pi` · `CVAT`

## Setup

```bash
pip install -r requirements.txt
```

The project folder has its own README with details, results and run instructions.
