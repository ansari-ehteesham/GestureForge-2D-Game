import json
from pathlib import Path
from collections import Counter
import cv2
import hashlib
from itertools import combinations
import shutil


# Dataset configuration
RAW_DIR = Path("datasets/raw")

DATASETS = ["college", "vgu"]

SPLITS = ["train", "valid", "test"]

CLASSES = {
    "dragon": 0,
    "snake": 1,
    "tiger": 2,
}


# Step 1: Extract and standardize annotations
records = []

for dataset in DATASETS:
    for split in SPLITS:

        folder = RAW_DIR / dataset / split
        annotation_file = folder / "_annotations.coco.json"

        data = json.loads(annotation_file.read_bytes())

        # Map original category IDs to class names
        categories = {
            category["id"]: category["name"].lower()
            for category in data["categories"]
        }

        # Map image IDs to image information
        images = {
            image["id"]: image
            for image in data["images"]
        }

        # Extract relevant annotations
        for annotation in data["annotations"]:

            name = categories[annotation["category_id"]]

            if name not in CLASSES:
                continue

            image = images[annotation["image_id"]]

            records.append({
                "dataset": dataset,
                "image_path": folder / image["file_name"],
                "class_id": CLASSES[name],
                "class_name": name,
                "bbox": annotation["bbox"],
                "width": image["width"],
                "height": image["height"],
            })


# Step 2: Display dataset statistics
print("Total annotations:", len(records))

print(
    "Class distribution:",
    Counter(r["class_name"] for r in records)
)

print(
    "Dataset distribution:",
    Counter(r["dataset"] for r in records)
)


# Step 3: Inspect filenames for data leakage prevention
for dataset in DATASETS:

    print(f"\nDataset: {dataset}")
    print("-" * 50)

    filenames = [
        r["image_path"].name
        for r in records
        if r["dataset"] == dataset
    ]

    for filename in filenames[:10]:
        print(filename)
        
# Step 4: Analyze recorded video frames
video_records = [
    r for r in records
    if r["dataset"] == "college"
    and r["image_path"].name.startswith("frame_")
]

print("\nVideo Dataset Analysis")

print("Total images:", len(video_records))

print(
    "Class distribution:",
    Counter(r["class_name"] for r in video_records)
)

# Step 5: Detect duplicates across dataset groups

def get_group(record):
    if record["dataset"] == "vgu":
        return "train"

    if record["image_path"].name.startswith("frame_"):
        return "test"

    return "validation"


def calculate_dhash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    resized = cv2.resize(
        gray, (9, 8), interpolation=cv2.INTER_AREA
    )

    differences = resized[:, 1:] > resized[:, :-1]

    return int("".join(
        "1" if bit else "0"
        for bit in differences.flatten()
    ), 2)


print("\nChecking duplicate images...")

image_hashes = []

for record in records:
    path = record["image_path"]
    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    image_hashes.append({
        "path": path,
        "group": get_group(record),
        "sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        "dhash": calculate_dhash(image),
    })


exact_duplicates = []
near_duplicates = []

for first, second in combinations(image_hashes, 2):

    if first["group"] == second["group"]:
        continue

    if first["sha256"] == second["sha256"]:
        exact_duplicates.append((first, second))
        continue

    distance = (first["dhash"] ^ second["dhash"]).bit_count()

    if distance <= 5:
        near_duplicates.append((first, second, distance))


print("\nDuplicate Analysis")

print("Exact duplicate pairs:", len(exact_duplicates))
print("Potential near-duplicate pairs:", len(near_duplicates))

print("\nNear-duplicate samples:")

for first, second, distance in near_duplicates[:5]:
    print(f"\n{first['group']}: {first['path'].name}")
    print(f"{second['group']}: {second['path'].name}")
    print(f"Difference: {distance}")
    
    
# Step 6: Generate YOLO dataset

OUTPUT_DIR = Path("datasets/processed/gesture_yolo")


# Convert COCO bounding box to YOLO format
def convert_to_yolo(bbox, image_width, image_height):

    x, y, width, height = bbox

    x_center = (x + width / 2) / image_width
    y_center = (y + height / 2) / image_height

    normalized_width = width / image_width
    normalized_height = height / image_height

    return (
        x_center,
        y_center,
        normalized_width,
        normalized_height,
    )


# Create output directories
for split in ["train", "val", "test"]:

    (OUTPUT_DIR / "images" / split).mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT_DIR / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )


# Generate images and labels
split_counts = Counter()

for record in records:

    split = get_group(record)

    if split == "validation":
        split = "val"

    source_image = record["image_path"]

    # Add dataset prefix to prevent filename conflicts
    filename = f"{record['dataset']}_{source_image.stem}"

    destination_image = (
        OUTPUT_DIR / "images" / split
        / f"{filename}{source_image.suffix}"
    )

    destination_label = (
        OUTPUT_DIR / "labels" / split
        / f"{filename}.txt"
    )

    # Convert bounding box
    x_center, y_center, width, height = convert_to_yolo(
        record["bbox"],
        record["width"],
        record["height"],
    )

    # Validate normalized coordinates
    if not (
        0 <= x_center <= 1
        and 0 <= y_center <= 1
        and 0 < width <= 1
        and 0 < height <= 1
    ):
        raise ValueError(f"Invalid bounding box: {source_image}")

    # Copy image
    shutil.copy2(source_image, destination_image)

    # Write YOLO annotation
    annotation = (
        f"{record['class_id']} "
        f"{x_center:.6f} "
        f"{y_center:.6f} "
        f"{width:.6f} "
        f"{height:.6f}\n"
    )

    destination_label.write_text(
        annotation, encoding="utf-8"
    )

    split_counts[split] += 1


# Generate data.yaml
yaml_content = f"""path: {OUTPUT_DIR.resolve().as_posix()}

train: images/train
val: images/val
test: images/test

names:
  0: dragon
  1: snake
  2: tiger
"""

(OUTPUT_DIR / "data.yaml").write_text(
    yaml_content, encoding="utf-8"
)


print("\nYOLO Dataset Generated Successfully")

print("Training images:", split_counts["train"])
print("Validation images:", split_counts["val"])
print("Testing images:", split_counts["test"])
print("Total images:", sum(split_counts.values()))