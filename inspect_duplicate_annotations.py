from pathlib import Path
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

ROOT = Path(r"C:\Users\sanka\Downloads\FracAtlas_Full\FracAtlas")

GROUPS = [
    ["IMG0000261", "IMG0002299", "IMG0002300"],
    ["IMG0001763", "IMG0002615"],
    ["IMG0002298", "IMG0002379"]
]

def draw_boxes(image, label_path):
    draw = ImageDraw.Draw(image)
    width, height = image.size

    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue

        cls, x, y, w, h = map(float, line.split())

        x1 = (x - w / 2) * width
        y1 = (y - h / 2) * height
        x2 = (x + w / 2) * width
        y2 = (y + h / 2) * height

        draw.rectangle((x1, y1, x2, y2), outline="red", width=3)

    return image

output = ROOT.parent / "duplicate_annotation_comparison"
output.mkdir(exist_ok=True)

for group_number, group in enumerate(GROUPS, 1):
    fig, axes = plt.subplots(1, len(group), figsize=(7 * len(group), 7))

    if len(group) == 1:
        axes = [axes]

    for ax, image_id in zip(axes, group):
        image_path = None

        for folder in ["Fractured", "Non_fractured"]:
            candidate = ROOT / "images" / folder / f"{image_id}.jpg"
            if candidate.exists():
                image_path = candidate
                break

        label_path = (
            ROOT / "Annotations" / "YOLO" / f"{image_id}.txt"
        )

        image = Image.open(image_path).convert("RGB")
        image = draw_boxes(image, label_path)

        ax.imshow(image)
        ax.set_title(image_id)
        ax.axis("off")

    fig.suptitle(
        f"Duplicate Annotation Group {group_number}",
        fontsize=16
    )
    fig.tight_layout()

    save_path = output / f"group_{group_number}.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", save_path)

print("\nCOMPARISON IMAGES GENERATED.")
