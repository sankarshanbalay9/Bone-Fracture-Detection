from pathlib import Path
from collections import defaultdict
import hashlib
import random
import shutil
import json

import pandas as pd
from PIL import Image


# =========================================================
# CONFIGURATION
# =========================================================

SOURCE = Path(
    r"C:\Users\sanka\Downloads\FracAtlas_Full\FracAtlas"
)

PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / "data" / "processed" / "FracAtlas_Clean"

SEED = 42

SPLITS = {
    "train": 0.80,
    "valid": 0.10,
    "test": 0.10
}


# =========================================================
# UTILITIES
# =========================================================

def calculate_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def create_split_counts(total):
    train = round(total * 0.80)
    valid = round(total * 0.10)
    test = total - train - valid

    return {
        "train": train,
        "valid": valid,
        "test": test
    }


def create_directories():

    for split in SPLITS:

        for category in ["Fractured", "Non_fractured"]:

            (
                OUTPUT / "classification" / split / category
            ).mkdir(parents=True, exist_ok=True)

        (
            OUTPUT / "yolo" / "images" / split
        ).mkdir(parents=True, exist_ok=True)

        (
            OUTPUT / "yolo" / "labels" / split
        ).mkdir(parents=True, exist_ok=True)

    (OUTPUT / "splits").mkdir(parents=True, exist_ok=True)


# =========================================================
# LOAD DATASET
# =========================================================

def load_dataset():

    csv_path = SOURCE / "dataset.csv"

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path)

    if df["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs found in CSV.")

    if not set(df["fractured"].unique()).issubset({0, 1}):
        raise ValueError("Invalid classification labels.")

    return df


# =========================================================
# COLLECT IMAGES
# =========================================================

def collect_images(df):

    image_map = defaultdict(list)

    for folder_name in ["Fractured", "Non_fractured"]:

        folder = SOURCE / "images" / folder_name

        if not folder.exists():
            raise FileNotFoundError(folder)

        for image in folder.iterdir():

            if image.is_file():
                image_map[image.name].append(image)

    csv_names = set(df["image_id"].astype(str))
    image_names = set(image_map.keys())

    if csv_names != image_names:

        raise ValueError(
            f"CSV/image mismatch. "
            f"Missing: {csv_names - image_names}, "
            f"Extra: {image_names - csv_names}"
        )

    records = []

    for _, row in df.iterrows():

        name = str(row["image_id"])
        label = int(row["fractured"])

        expected_folder = (
            "Fractured" if label == 1
            else "Non_fractured"
        )

        candidates = [
            p for p in image_map[name]
            if p.parent.name == expected_folder
        ]

        if not candidates:

            raise ValueError(
                f"Correctly labelled source image missing: {name}"
            )

        source_image = candidates[0]

        with Image.open(source_image) as img:
            img.verify()

        annotation = (
            SOURCE / "Annotations" / "YOLO" /
            f"{Path(name).stem}.txt"
        )

        if not annotation.exists():
            raise FileNotFoundError(annotation)

        records.append({

            "image_id": name,
            "label": label,
            "source": source_image,
            "annotation": annotation,
            "hash": calculate_hash(source_image),
            "fracture_count": int(row["fracture_count"]),
            "hardware": int(row["hardware"])

        })

    return records


# =========================================================
# VALIDATE YOLO ANNOTATIONS
# =========================================================

def validate_annotations(records):

    for record in records:

        lines = [
            line.strip()
            for line in record["annotation"].read_text().splitlines()
            if line.strip()
        ]

        if record["label"] == 1 and not lines:

            raise ValueError(
                f"Empty annotation for fractured image: "
                f"{record['image_id']}"
            )

        if record["label"] == 0 and lines:

            raise ValueError(
                f"Unexpected annotation for normal image: "
                f"{record['image_id']}"
            )

        for line in lines:

            values = [float(x) for x in line.split()]

            if len(values) != 5:
                raise ValueError(
                    f"Invalid YOLO format: {record['image_id']}"
                )

            cls, x, y, w, h = values

            if cls != 0:
                raise ValueError("Unexpected YOLO class.")

            if not all(0 <= v <= 1 for v in (x, y, w, h)):
                raise ValueError("Invalid YOLO coordinates.")

            if w <= 0 or h <= 0:
                raise ValueError("Invalid YOLO box dimensions.")


# =========================================================
# GROUP IDENTICAL IMAGES
# =========================================================

def group_duplicates(records):

    groups = defaultdict(list)

    for record in records:
        groups[record["hash"]].append(record)

    unique_records = []
    conflicting_groups = []
    duplicate_groups = []

    for digest, group in groups.items():

        group = sorted(
            group,
            key=lambda r: r["image_id"]
        )

        labels = {r["label"] for r in group}

        if len(labels) != 1:
            raise ValueError(
                "Identical images have conflicting classification labels."
            )

        annotations = {
            r["annotation"].read_text().strip()
            for r in group
        }

        unique_records.append(group[0])

        if len(group) > 1:

            duplicate_groups.append([
                r["image_id"] for r in group
            ])

        if len(annotations) > 1:

            conflicting_groups.append({
                "hash": digest,
                "images": [
                    r["image_id"] for r in group
                ],
                "annotations": {
                    r["image_id"]: r["annotation"].read_text()
                    for r in group
                }
            })

    return (
        unique_records,
        duplicate_groups,
        conflicting_groups
    )


# =========================================================
# STRATIFIED SPLITTING
# =========================================================

def create_splits(records):

    rng = random.Random(SEED)

    result = {
        "train": [],
        "valid": [],
        "test": []
    }

    for label in [0, 1]:

        class_records = [
            r for r in records
            if r["label"] == label
        ]

        rng.shuffle(class_records)

        counts = create_split_counts(len(class_records))

        train_end = counts["train"]
        valid_end = train_end + counts["valid"]

        result["train"].extend(
            class_records[:train_end]
        )

        result["valid"].extend(
            class_records[train_end:valid_end]
        )

        result["test"].extend(
            class_records[valid_end:]
        )

    for split in result:
        rng.shuffle(result[split])

    return result


# =========================================================
# COPY CNN DATASET
# =========================================================

def copy_classification_dataset(split_records):

    manifest = []

    for split, records in split_records.items():

        for record in records:

            category = (
                "Fractured" if record["label"] == 1
                else "Non_fractured"
            )

            destination = (
                OUTPUT / "classification" /
                split / category / record["image_id"]
            )

            shutil.copy2(record["source"], destination)

            manifest.append({

                "image_id": record["image_id"],
                "split": split,
                "fractured": record["label"],
                "fracture_count": record["fracture_count"],
                "hardware": record["hardware"],
                "sha256": record["hash"]

            })

    return manifest


# =========================================================
# COPY YOLO DATASET
# =========================================================

def copy_yolo_dataset(records, conflicting_groups):

    excluded_hashes = {
        group["hash"]
        for group in conflicting_groups
    }

    yolo_records = [
        r for r in records
        if r["hash"] not in excluded_hashes
    ]

    split_records = create_splits(yolo_records)

    for split, group in split_records.items():

        for record in group:

            name = record["image_id"]

            image_destination = (
                OUTPUT / "yolo" / "images" /
                split / name
            )

            label_destination = (
                OUTPUT / "yolo" / "labels" /
                split / f"{Path(name).stem}.txt"
            )

            shutil.copy2(
                record["source"],
                image_destination
            )

            shutil.copy2(
                record["annotation"],
                label_destination
            )

    yaml_content = f"""path: {OUTPUT / 'yolo'}
train: images/train
val: images/valid
test: images/test

names:
  0: fracture
"""

    (OUTPUT / "yolo" / "data.yaml").write_text(
        yaml_content,
        encoding="utf-8"
    )

    return split_records, excluded_hashes


# =========================================================
# REPORTS
# =========================================================

def save_reports(
    cnn_manifest,
    duplicate_groups,
    conflicting_groups,
    yolo_splits
):

    pd.DataFrame(cnn_manifest).to_csv(
        OUTPUT / "splits" / "cnn_manifest.csv",
        index=False
    )

    with open(
        OUTPUT / "splits" / "duplicate_groups.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(duplicate_groups, file, indent=4)

    conflict_report = []

    for group in conflicting_groups:

        conflict_report.append({

            "images": group["images"],
            "annotations": group["annotations"]

        })

    with open(
        OUTPUT / "splits" / "conflicting_yolo_annotations.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(conflict_report, file, indent=4)

    summary = []

    for split in SPLITS:

        rows = [
            r for r in cnn_manifest
            if r["split"] == split
        ]

        summary.append({

            "split": split,
            "total": len(rows),
            "fractured": sum(
                r["fractured"] == 1 for r in rows
            ),
            "non_fractured": sum(
                r["fractured"] == 0 for r in rows
            )

        })

    pd.DataFrame(summary).to_csv(
        OUTPUT / "splits" / "cnn_split_summary.csv",
        index=False
    )

    yolo_summary = []

    for split, rows in yolo_splits.items():

        yolo_summary.append({

            "split": split,
            "total": len(rows),
            "fractured": sum(
                r["label"] == 1 for r in rows
            ),
            "non_fractured": sum(
                r["label"] == 0 for r in rows
            )

        })

    pd.DataFrame(yolo_summary).to_csv(
        OUTPUT / "splits" / "yolo_split_summary.csv",
        index=False
    )

    # Verify duplicate leakage.
    hash_splits = defaultdict(set)

    for row in cnn_manifest:
        hash_splits[row["sha256"]].add(row["split"])

    leakage = [
        digest
        for digest, splits in hash_splits.items()
        if len(splits) > 1
    ]

    if leakage:
        raise RuntimeError("CNN duplicate leakage detected!")

    print("\nCNN SPLIT SUMMARY")
    print(pd.DataFrame(summary).to_string(index=False))

    print("\nYOLO SPLIT SUMMARY")
    print(pd.DataFrame(yolo_summary).to_string(index=False))

    print("\nDuplicate groups:", len(duplicate_groups))
    print("Conflicting YOLO groups:", len(conflicting_groups))

    print("\nCNN duplicate leakage: PASSED")


# =========================================================
# MAIN
# =========================================================

def main():

    print("\nSTARTING FRACATLAS PREPARATION")

    if OUTPUT.exists() and any(OUTPUT.iterdir()):

        raise RuntimeError(
            f"Output already exists: {OUTPUT}\n"
            "Rename or remove the previous output folder before rerunning."
        )

    df = load_dataset()

    print("CSV records:", len(df))

    records = collect_images(df)

    print("Validated images:", len(records))

    validate_annotations(records)

    print("YOLO annotation validation: PASSED")

    (
        unique_records,
        duplicate_groups,
        conflicting_groups
    ) = group_duplicates(records)

    print("\nUnique CNN images:", len(unique_records))

    print("Exact duplicate groups:", len(duplicate_groups))

    print(
        "Conflicting YOLO groups:",
        len(conflicting_groups)
    )

    create_directories()

    cnn_splits = create_splits(unique_records)

    print("\nCreating CNN dataset...")

    cnn_manifest = copy_classification_dataset(cnn_splits)

    print("Creating YOLO dataset...")

    yolo_splits, excluded_hashes = copy_yolo_dataset(
        unique_records,
        conflicting_groups
    )

    save_reports(
        cnn_manifest,
        duplicate_groups,
        conflicting_groups,
        yolo_splits
    )

    print("\n===================================")
    print("FRACATLAS PREPARATION COMPLETED")
    print("===================================")

    print("Output:", OUTPUT)

    print("CNN images:", len(cnn_manifest))

    print(
        "YOLO images:",
        sum(len(v) for v in yolo_splits.values())
    )

    print(
        "YOLO excluded conflicting images:",
        len(excluded_hashes)
    )


if __name__ == "__main__":
    main()