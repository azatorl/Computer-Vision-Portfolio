import cv2
from pathlib import Path

# =====================================
# MEE404 HW3 - DATASET CHECK
# =====================================

project_dir = Path.home() / "MEE404" / "HW3_LandingPad"

left_dir = project_dir / "images" / "left"
right_dir = project_dir / "images" / "right"

extensions = {".jpg", ".jpeg", ".png"}

# Find images
left_images = sorted(
    f for f in left_dir.iterdir()
    if f.suffix.lower() in extensions
)

right_images = sorted(
    f for f in right_dir.iterdir()
    if f.suffix.lower() in extensions
)

print("\n========== DATASET CHECK ==========")

print("Left Camera Images:", len(left_images))
print("Right Camera Images:", len(right_images))

# Check flights
for flight in ["A", "B", "C"]:

    flight_images = [
        f for f in left_images
        if f.stem.startswith(flight + "_")
    ]

    print(f"Flight {flight}: {len(flight_images)} images")

# Check sample image
sample_path = left_dir / "A_030.jpg"

if sample_path.exists():

    image = cv2.imread(str(sample_path))

    if image is not None:

        height, width = image.shape[:2]

        print("\nSample Image: A_030")
        print("Width:", width)
        print("Height:", height)

    else:
        print("ERROR: Image could not be loaded!")

else:
    print("\nA_030.jpg not found!")

# Check reference image
reference = project_dir / "images" / "pad_reference.png"

print("\nReference Image:", reference.exists())

# Check evaluation tool
checker = project_dir / "tools" / "check_detections.py"

print("Detection Checker:", checker.exists())

print("\n========== CHECK COMPLETE ==========")
