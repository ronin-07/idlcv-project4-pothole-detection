"""Index Pascal VOC-style data and create reproducible image-level splits."""

import json
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image
import warnings
import math

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def index_by_stem(paths):
    index = {}
    for path in sorted(paths):
        if path.stem in index:
            raise ValueError(f"Ambiguous filename stem: {path} and {index[path.stem]}")
        index[path.stem] = path
    return index


def parse_annotation(path, width, height, coordinate_mode="xyxy", *, xml_root=None):
    """Return canonical zero-based, half-open xyxy boxes."""

    root = ET.parse(path).getroot() if xml_root is None else xml_root

    boxes = []

    for obj in root.findall("object"):
        # 1. Validate object class
        name = (obj.findtext("name") or "").strip().lower()

        if name != "pothole":
            raise ValueError(f"Unexpected class {name!r} in {path}")

        # 2. Read bounding box
        bbox = obj.find("bndbox")

        if bbox is None:
            raise ValueError(f"Missing bndbox in {path}")

        x1, y1, x2, y2 = [
            float(bbox.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")
        ]

        # 3. Handle coordinate convention
        if coordinate_mode == "voc1":
            x1 -= 1
            y1 -= 1

        elif coordinate_mode != "xyxy":
            raise ValueError(coordinate_mode)

        # 4. Store original coordinates
        original_box = (x1, y1, x2, y2)

        # Reject non-finite coordinates
        if not all(math.isfinite(v) for v in original_box):
            warnings.warn(f"Skipping non-finite box {original_box} in {path}")
            continue

        # 5. Clip coordinates to image boundaries
        x1 = max(0, min(x1, width))
        y1 = max(0, min(y1, height))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))

        clipped_box = (x1, y1, x2, y2)

        # Log any clipping
        if original_box != clipped_box:
            warnings.warn(f"Clipping box {original_box} to {clipped_box} in {path}")

        # 6. Skip degenerate bounding boxes
        if x2 <= x1 or y2 <= y1:
            warnings.warn(f"Skipping degenerate box {clipped_box} in {path}")
            continue

        # 7. Store valid bounding box
        boxes.append([x1, y1, x2, y2])

    return boxes


def natural_key(path):
    """Natural numeric filename order (e.g. pothole2 before pothole10)."""
    return tuple(
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", path.name.lower())
    ), path.name


def make_manifest(root, seed=42, val_fraction=0.2, coordinate_mode="xyxy"):
    root = Path(root).resolve()
    if seed != 42:
        raise ValueError("The course requires random_state=42")
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    annotation_dir = root / "annotations"
    # One row per XML/image, sorted numerically BEFORE train_test_split.
    annotations = sorted(annotation_dir.glob("*.xml"), key=natural_key)
    if not annotations:
        raise FileNotFoundError(f"No XML annotations in {annotation_dir}")
    images = index_by_stem(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    records = []
    seen_images = set()
    for xml_path in annotations:
        xml_root = ET.parse(xml_path).getroot()
        filename = (xml_root.findtext("filename") or "").strip()
        image_id = Path(filename.replace("\\", "/")).stem if filename else xml_path.stem
        if image_id not in images:
            raise FileNotFoundError(
                f"Missing image for {xml_path}: {filename or image_id}"
            )
        image_path = images[image_id]
        if filename and image_path.name != Path(filename.replace("\\", "/")).name:
            raise ValueError(
                f"XML filename mismatch: {xml_path}: {filename} vs {image_path.name}"
            )
        if image_id in seen_images:
            raise ValueError(f"Duplicate annotation for image {image_id}")
        seen_images.add(image_id)
        with Image.open(image_path) as image:
            width, height = image.size
        boxes = parse_annotation(
            xml_path, width, height, coordinate_mode, xml_root=xml_root
        )
        records.append(
            dict(
                id=image_id,
                image=str(image_path.relative_to(root)),
                annotation=str(xml_path.relative_to(root)),
                width=width,
                height=height,
                boxes=boxes,
            )
        )
    dataframe = pd.DataFrame(records)
    # Required shared test split: do NOT shuffle, sort, filter or stratify beforehand
    # except for the required natural sorting of the annotations above.
    train_pool, test = train_test_split(dataframe, test_size=0.1, random_state=42)
    # Internal validation split; test membership remains unchanged.
    train, val = train_test_split(train_pool, test_size=val_fraction, random_state=42)
    records = []
    for split, frame in [("train", train), ("val", val), ("test", test)]:
        records.extend(
            dict(row, split=split) for row in frame.to_dict(orient="records")
        )
    return dict(
        root=str(root),
        seed=42,
        test_fraction=0.1,
        val_fraction=val_fraction,
        split_method="natural_xml_order_sklearn_train_test_split",
        xml_coordinate_mode=coordinate_mode,
        box_format="xyxy_zero_based_half_open",
        records=records,
    )
