from pathlib import Path
import shutil
from PIL import Image, ImageFile

# Do not silently accept incomplete images.
ImageFile.LOAD_TRUNCATED_IMAGES = False

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "FracAtlas_Clean"
    / "classification"
)

QUARANTINE_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "FracAtlas_Clean"
    / "quarantine_corrupt"
)

VALID_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif"
}


def check_image(image_path):
    """Verify and fully decode an image."""

    try:
        with Image.open(image_path) as img:
            img.verify()

        # Reopen because verify() invalidates the image object.
        with Image.open(image_path) as img:
            img.load()
            img.convert("RGB")

        return True

    except Exception:
        return False


def main():

    print("=" * 60)
    print("FRACATLAS CORRUPTED IMAGE CHECK")
    print("=" * 60)

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Classification dataset not found: {DATASET_DIR}"
        )

    total_checked = 0
    total_corrupt = 0

    for split in ["train", "valid", "test"]:

        split_dir = DATASET_DIR / split

        if not split_dir.exists():
            print(f"\nMissing split: {split}")
            continue

        print(f"\nChecking {split.upper()} dataset...")

        checked = 0
        corrupt = 0

        for image_path in list(split_dir.rglob("*")):

            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            checked += 1
            total_checked += 1

            if not check_image(image_path):

                relative_path = image_path.relative_to(DATASET_DIR)

                destination = QUARANTINE_DIR / relative_path

                destination.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                # Move only the corrupted file.
                shutil.move(
                    str(image_path),
                    str(destination)
                )

                corrupt += 1
                total_corrupt += 1

                print(f"  CORRUPT: {relative_path}")

        print(f"Checked: {checked}")
        print(f"Corrupted and quarantined: {corrupt}")

    print("\n" + "=" * 60)
    print("CLEANUP SUMMARY")
    print("=" * 60)

    print(f"Total images checked: {total_checked}")
    print(f"Corrupted images moved: {total_corrupt}")
    print(f"Remaining images: {total_checked - total_corrupt}")

    print(f"\nQuarantine folder: {QUARANTINE_DIR}")

    print("\nOriginal dataset remains unchanged.")
    print("Only corrupted files were moved out of classification splits.")


if __name__ == "__main__":
    main()