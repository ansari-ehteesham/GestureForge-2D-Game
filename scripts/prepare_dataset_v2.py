import hashlib
import json

from collections import Counter
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np


# ============================================================
# 1. DATASET CONFIGURATION
# ============================================================

base = Path("datasets/processed/gesture_yolo")

raw = Path("datasets/raw/yylunxie")

output = base.parent / "gesture_yolo_v2.zip"

ids = {
    "dragon": 0,
    "serpent": 1,
    "tiger": 2
}

rows = []


# ============================================================
# 2. REUSE EXPERIMENT 1 DATASET
# ============================================================

for split, expected in {
    "train": 1996,
    "val": 459,
    "test": 119
}.items():

    files = sorted(
        (base / "images" / split).glob("*.jpg")
    )

    if len(files) != expected:
        raise ValueError(
            f"Unexpected {split} count: {len(files)}"
        )

    for p in files:

        label = (
            base / "labels" / split / (p.stem + ".txt")
        )

        rows.append((
            split,
            p,
            label.read_bytes(),
            p.name,
            False
        ))


# ============================================================
# 3. PROCESS NEW COCO DATASET
# ============================================================

counts = Counter()

for folder in ("train", "test"):

    src = raw / folder

    data = json.loads(
        (src / "_annotations.coco.json").read_bytes()
    )

    # Map category IDs to gesture names
    names = {
        c["id"]: c["name"].lower()
        for c in data["categories"]
    }

    # Map image IDs to image information
    images = {
        im["id"]: im
        for im in data["images"]
    }

    for ann in data["annotations"]:

        name = names[ann["category_id"]]

        # Ignore unwanted gestures
        if name not in ids:
            continue

        im = images[ann["image_id"]]

        p = src / im["file_name"]

        W = im["width"]
        H = im["height"]

        x, y, w, h = ann["bbox"]

        # Validate original bounding box
        if not (
            0 <= x < x + w <= W
            and 0 <= y < y + h <= H
        ):
            raise ValueError(f"Invalid box: {p}")

        # Convert COCO format to YOLO format
        label = (
            f"{ids[name]} "
            f"{(x + w / 2) / W:.6f} "
            f"{(y + h / 2) / H:.6f} "
            f"{w / W:.6f} "
            f"{h / H:.6f}\n"
        )

        # Add new images to training only
        rows.append((
            "train",
            p,
            label.encode(),
            "yylunxie_" + p.name,
            True
        ))

        counts[name] += 1


# Verify new dataset distribution
if counts != Counter({name: 100 for name in ids}):

    raise ValueError(
        f"Unexpected new labels: {counts}"
    )


# Prevent filename collisions and unexpected
# multiple annotations for the same image
if len({r[3].lower() for r in rows}) != len(rows):

    raise ValueError(
        "Repeated filename or multiple annotations per image"
    )


# ============================================================
# 4. IMAGE VALIDATION AND HASH GENERATION
# ============================================================

fingerprints = []

for split, p, label, filename, new in rows:

    image = cv2.imread(str(p))

    # Validate image and dimensions
    if image is None or image.shape[:2] != (640, 640):

        raise ValueError(f"Check image: {p}")

    # Convert to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Resize for perceptual hashing
    small = cv2.resize(
        gray,
        (9, 8),
        interpolation=cv2.INTER_AREA
    )

    # Calculate difference hash
    dh = int.from_bytes(
        np.packbits(
            small[:, 1:] > small[:, :-1]
        ),
        "big"
    )

    # Calculate exact pixel hash
    sha = hashlib.sha256(
        image.tobytes()
    ).digest()

    fingerprints.append((
        split,
        filename,
        new,
        sha,
        dh
    ))


# ============================================================
# 5. DUPLICATE AND DATA LEAKAGE ANALYSIS
# ============================================================

near = Counter()

for a, b in combinations(fingerprints, 2):

    sa, fa, na, ha, da = a
    sb, fb, nb, hb, db = b

    # Skip existing same-split pairs already
    # belonging to Experiment 1
    if sa == sb and not (na or nb):
        continue

    # Check exact duplicates
    if ha == hb:

        raise ValueError(
            f"Exact duplicate: {fa} / {fb}"
        )

    # Check visually similar images
    if (da ^ db).bit_count() <= 5:

        # Potential leakage across splits
        if sa != sb:

            print(
                "Review across splits:",
                fa,
                fb
            )

            near["cross_split"] += 1

        # Similar images inside new dataset
        elif na and nb:

            near["within_new"] += 1

        # Similar images between new dataset and VGU
        else:

            near["new_vs_vgu"] += 1


print("Similarity flags:", dict(near))


# Stop export if potential leakage is detected
if near["cross_split"]:

    raise ValueError(
        "Review possible leakage before exporting"
    )


# ============================================================
# 6. CREATE YOLO CONFIGURATION AND ZIP FILE
# ============================================================

yaml_text = """path: /content/gesture_yolo_v2

train: images/train
val: images/val
test: images/test

names:
  0: dragon
  1: snake
  2: tiger
"""

root = "gesture_yolo_v2"

with ZipFile(
    output,
    "x",
    compression=ZIP_DEFLATED
) as z:

    # Write data.yaml
    z.writestr(
        f"{root}/data.yaml",
        yaml_text
    )

    # Write images and annotations
    for split, p, label, filename, new in rows:

        z.write(
            p,
            f"{root}/images/{split}/{filename}"
        )

        z.writestr(
            f"{root}/labels/{split}/{Path(filename).stem}.txt",
            label
        )


# ============================================================
# 7. VERIFY GENERATED ZIP FILE
# ============================================================

with ZipFile(output) as z:

    if (
        len(z.namelist()) != 2 * len(rows) + 1
        or z.testzip() is not None
    ):

        raise ValueError(
            "Archive verification failed"
        )


# ============================================================
# 8. FINAL DATASET STATISTICS
# ============================================================

print("\nExperiment 2 dataset generated successfully!")

print("New dataset distribution:", counts)

print(
    "Images:",
    Counter(r[0] for r in rows)
)

print("Total:", len(rows))

print("Saved:", output)