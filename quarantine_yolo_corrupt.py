from pathlib import Path
from PIL import Image
import shutil

BASE_DIR = Path(__file__).resolve().parent

YOLO_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "FracAtlas_Clean"
    / "yolo"
)

QUARANTINE_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "FracAtlas_Clean"
    / "quarantine_yolo_corrupt"
)


def is_valid_image(path):

    try:
        with Image.open(path) as img:
            img.verify()

        with Image.open(path) as img:
            img.load()

        return True

    except Exception:
        return False


def main():

    total_checked = 0
    total_moved = 0

    print("=" * 60)
    print("YOLO CORRUPTED IMAGE QUARANTINE")
    print("=" * 60)

    for split in ["train", "valid", "test"]:

        image_dir = YOLO_DIR / "images" / split
        label_dir = YOLO_DIR / "labels" / split

        destination_images = (
            QUARANTINE_DIR / "images" / split
        )

        destination_labels = (
            QUARANTINE_DIR / "labels" / split
        )

        checked = 0
        moved = 0

        print(f"\nProcessing {split.upper()}...")

        for image_path in image_dir.iterdir():

            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in [
                ".jpg", ".jpeg", ".png", ".bmp"
            ]:
                continue

            checked += 1
            total_checked += 1

            if not is_valid_image(image_path):
                
                destination_images.mkdir(
                    parents=True,
                    exist_ok=True
                )

                shutil.move(
                    str(image_path),
                    str(destination_images / image_path.name)
                )

                # Preserve its matching YOLO annotation.
                label_path = label_dir / (
                    image_path.stem + ".txt"
                )

                if label_path.exists():

                    destination_labels.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    shutil.move(
                        str(label_path),
                        str(destination_labels / label_path.name)
                    )

                moved += 1
                total_moved += 1

                print(f"QUARANTINED: {image_path.name}")

        print(f"Images checked: {checked}")
        print(f"Corrupted images moved: {moved}")

    print("\n" + "=" * 60)
    print("QUARANTINE SUMMARY")
    print("=" * 60)

    print(f"Total checked: {total_checked}")
    print(f"Total quarantined: {total_moved}")
    print(f"Remaining: {total_checked - total_moved}")

    print(f"\nQuarantine location: {QUARANTINE_DIR}")

    print("\nOriginal annotations are preserved.")
    print("YOLO model weights have not been changed.")


if __name__ == "__main__":
    main()