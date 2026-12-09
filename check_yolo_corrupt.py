from pathlib import Path
from PIL import Image

BASE = Path("data/processed/FracAtlas_Clean/yolo/images")

for split in ["train", "valid", "test"]:

    folder = BASE / split

    print(f"\nChecking YOLO {split.upper()}")

    corrupt = []

    for path in folder.iterdir():

        if not path.is_file():
            continue

        try:
            with Image.open(path) as img:
                img.verify()

            with Image.open(path) as img:
                img.load()

        except Exception:
            corrupt.append(path)

    print("Images checked:", len(list(folder.glob("*"))))
    print("Corrupted images:", len(corrupt))

    for path in corrupt:
        print("CORRUPT:", path.name)