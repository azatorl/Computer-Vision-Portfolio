import cv2
from pathlib import Path
import numpy as np

# Dataset directory
image_dir = Path("images/left")

# Find all images
extensions = {".png", ".jpg", ".jpeg"}

image_files = sorted(
    f for f in image_dir.iterdir()
    if f.suffix.lower() in extensions
)

print("Total images:", len(image_files))

# Select example frames from each flight
selected_frames = []

for flight in ["A", "B", "C"]:

    for number in [0, 15, 30, 49]:

        frame_name = f"{flight}_{number:03d}"

        matches = [
            f for f in image_files
            if f.stem == frame_name
        ]

        if matches:
            selected_frames.append(matches[0])

# Load and resize images
images = []

for path in selected_frames:

    img = cv2.imread(str(path))

    if img is None:
        continue

    img = cv2.resize(img, (320, 180))

    cv2.putText(
        img,
        path.stem,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    images.append(img)

# Create image grid
if len(images) == 12:

    rows = []

    for i in range(0, 12, 4):
        row = np.hstack(images[i:i+4])
        rows.append(row)

    grid = np.vstack(rows)

    cv2.imwrite("results/dataset_overview.jpg", grid)

    print("Dataset overview saved!")

else:
    print("Some images could not be found.")
