"""
Full pipeline:
EfficientNetB0 classifier + YOLO fracture localisation + Grad-CAM.

Uses:
    models/bone_fracture_clean.keras
    models/yolo_fracture_best.pt
    models/decision_threshold.json

Usage from project root:

    python -m src.predict_full path/to/xray.jpg

    python -m src.predict_full img1.jpg img2.jpg --threshold 0.4

    python -m src.predict_full image.jpg --no-yolo
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

CLASSIFIER_PATH = BASE_DIR / "models" / "bone_fracture_clean.keras"
YOLO_PATH = BASE_DIR / "models" / "yolo_fracture_best.pt"
THRESHOLD_PATH = BASE_DIR / "models" / "decision_threshold.json"

DISPLAY_WIDTH = 600


# --------------------------------------------------
# THRESHOLD
# --------------------------------------------------

def load_decision_threshold(path=THRESHOLD_PATH):

    path = Path(path)

    if not path.exists():
        print("Decision threshold file not found. Using 0.50.")
        return 0.50

    try:
        with open(path, "r") as file:
            data = json.load(file)

        threshold = float(data["threshold"])

        if not 0.0 < threshold < 1.0:
            raise ValueError("Threshold must be between 0 and 1.")

        print(f"Loaded classification threshold: {threshold:.2f}")

        return threshold

    except Exception as error:
        print(f"Could not load threshold: {error}")
        print("Using default threshold 0.50.")
        return 0.50


# --------------------------------------------------
# LOAD CLASSIFIER
# --------------------------------------------------

def load_classifier(path=CLASSIFIER_PATH):

    import tensorflow as tf
    from src.gradcam import get_last_conv_layer

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Clean CNN model not found: {path}\n"
            "Train the model using train_cnn.py first."
        )

    print("\nLoading clean CNN classifier...")

    model = tf.keras.models.load_model(path)

    last_conv = get_last_conv_layer(model)

    print("Clean CNN classifier loaded successfully.")
    print(f"Grad-CAM backbone: {last_conv}")

    return model, last_conv


# --------------------------------------------------
# LOAD YOLO
# --------------------------------------------------

def load_yolo(path=YOLO_PATH):

    path = Path(path)

    if not path.exists():
        print(f"YOLO weights not found: {path}")
        print("Continuing without YOLO localisation.")
        return None

    try:
        from ultralytics import YOLO

    except ImportError:
        print(
            "Ultralytics is not installed. "
            "Install using: pip install ultralytics"
        )
        print("Continuing without YOLO localisation.")
        return None

    print("\nLoading YOLO fracture detector...")

    yolo = YOLO(str(path))

    print("YOLO loaded successfully.")

    return yolo


# --------------------------------------------------
# CNN CLASSIFICATION + GRAD-CAM
# --------------------------------------------------

def classify(img_bgr, model, last_conv, threshold=0.50):

    """
    Classifies an X-ray using the clean CNN.

    Input:
        img_bgr: OpenCV BGR image
        model: trained CNN
        last_conv: Grad-CAM backbone/layer reference
        threshold: fracture classification threshold

    Returns:
        label, confidence, raw probability, Grad-CAM heatmap
    """

    from src.gradcam import make_gradcam_heatmap

    # Convert BGR to RGB.
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Resize to CNN input dimensions.
    resized = cv2.resize(
        img_rgb,
        (224, 224),
        interpolation=cv2.INTER_AREA
    )

    # The clean training pipeline uses RGB images with pixel values 0-255.
    arr = resized.astype(np.float32)

    # Add batch dimension.
    arr = np.expand_dims(arr, axis=0)

    # Predict fracture probability.
    score = float(model.predict(arr, verbose=0).reshape(-1)[0])

    label = "Fractured" if score >= threshold else "Non-fractured"

    confidence = score if label == "Fractured" else 1.0 - score

    # Generate Grad-CAM heatmap.
    heatmap = make_gradcam_heatmap(
        arr,
        model,
        last_conv
    )

    return label, confidence, score, heatmap


# --------------------------------------------------
# YOLO FRACTURE LOCALISATION
# --------------------------------------------------

def detect(img_bgr, yolo, conf=0.25):

    """
    Runs YOLO on the complete X-ray.

    Returns:
        List of bounding boxes:
        (x1, y1, x2, y2, confidence)
    """

    if yolo is None:
        return []

    result = yolo.predict(
        img_bgr,
        imgsz=600,
        conf=conf,
        verbose=False
    )[0]

    boxes = []

    if result.boxes is not None:

        for box in result.boxes:

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            confidence = float(box.conf[0])

            boxes.append(
                (x1, y1, x2, y2, confidence)
            )

    return boxes


# --------------------------------------------------
# MODEL AGREEMENT
# --------------------------------------------------

def agreement_message(label, boxes, yolo_used):

    if not yolo_used:
        return "YOLO not used"

    fractured = label == "Fractured"

    if fractured and boxes:
        return "Both models indicate a possible fracture"

    if fractured and not boxes:
        return "CNN indicates fracture, but YOLO found no location"

    if not fractured and boxes:
        return "YOLO detected a possible region - manual review recommended"

    return "Neither model detected a fracture"


# --------------------------------------------------
# IMAGE RESIZING
# --------------------------------------------------

def _resize_to_width(img, width):

    scale = width / img.shape[1]

    resized = cv2.resize(
        img,
        (width, int(round(img.shape[0] * scale)))
    )

    return resized, scale


# --------------------------------------------------
# COMBINE CNN + YOLO + GRAD-CAM
# --------------------------------------------------

def compose(
    img_bgr,
    label,
    confidence,
    heatmap,
    boxes,
    yolo_used
):

    """
    Creates two panels:

        Left  : Original X-ray with YOLO bounding boxes
        Right : Grad-CAM heatmap
    """

    from src.gradcam import overlay_heatmap

    display, scale = _resize_to_width(
        img_bgr,
        DISPLAY_WIDTH
    )

    boxed = display.copy()

    # Draw YOLO bounding boxes.
    for x1, y1, x2, y2, score in boxes:

        p1 = (
            int(x1 * scale),
            int(y1 * scale)
        )

        p2 = (
            int(x2 * scale),
            int(y2 * scale)
        )

        cv2.rectangle(
            boxed,
            p1,
            p2,
            (0, 0, 255),
            2
        )

        cv2.putText(
            boxed,
            f"{score:.2f}",
            (p1[0], max(p1[1] - 6, 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2
        )

    # Generate Grad-CAM overlay.
    cam, _ = overlay_heatmap(
        heatmap,
        display
    )

    # Panel headings.
    panels = [
        (boxed, "YOLO localisation" if yolo_used else "X-ray"),
        (cam, "Grad-CAM")
    ]

    for panel, title in panels:

        cv2.putText(
            panel,
            title,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    body = np.hstack([boxed, cam])

    # Result header.
    header = np.zeros(
        (75, body.shape[1], 3),
        dtype=np.uint8
    )

    line1 = (
        f"CNN: {label} ({confidence:.1%})"
        f" | YOLO boxes: {len(boxes) if yolo_used else 'n/a'}"
    )

    line2 = agreement_message(
        label,
        boxes,
        yolo_used
    )

    cv2.putText(
        header,
        line1,
        (10, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        header,
        line2,
        (10, 57),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 220, 255),
        2
    )

    return np.vstack([header, body])


# --------------------------------------------------
# ANALYSE SINGLE IMAGE
# --------------------------------------------------

def analyse(
    image_path,
    model,
    last_conv,
    yolo,
    threshold,
    yolo_conf,
    output_dir="results/predictions"
):

    image_path = Path(image_path)

    img = cv2.imread(str(image_path))

    if img is None:

        print(f"Could not load image: {image_path}")

        return None

    # CNN classification and Grad-CAM.
    label, confidence, score, heatmap = classify(
        img,
        model,
        last_conv,
        threshold
    )

    # YOLO localisation.
    boxes = detect(
        img,
        yolo,
        yolo_conf
    ) if yolo is not None else []

    # Combine visual outputs.
    output = compose(
        img,
        label,
        confidence,
        heatmap,
        boxes,
        yolo is not None
    )

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / f"{image_path.stem}_full.jpg"

    cv2.imwrite(
        str(output_path),
        output
    )

    return {
        "image": image_path.name,
        "label": label,
        "confidence": confidence,
        "raw_score": score,
        "boxes": boxes,
        "message": agreement_message(
            label,
            boxes,
            yolo is not None
        ),
        "output_path": output_path
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Clean CNN + YOLO + Grad-CAM X-ray pipeline"
    )

    parser.add_argument(
        "images",
        nargs="+",
        help="Path(s) to X-ray images"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override the saved CNN decision threshold"
    )

    parser.add_argument(
        "--yolo-conf",
        type=float,
        default=0.25,
        help="YOLO minimum confidence threshold"
    )

    parser.add_argument(
        "--no-yolo",
        action="store_true",
        help="Skip YOLO detection"
    )

    args = parser.parse_args()

    # Load classifier.
    model, last_conv = load_classifier()

    # Load threshold.
    threshold = (
        args.threshold
        if args.threshold is not None
        else load_decision_threshold()
    )

    # Validate threshold.
    if not 0.0 < threshold < 1.0:
        parser.error("Threshold must be between 0 and 1.")

    # Load YOLO.
    yolo = None if args.no_yolo else load_yolo()

    print("\n" + "=" * 60)
    print("RUNNING CLEAN CNN + YOLO + GRAD-CAM PIPELINE")
    print("=" * 60)

    print(f"CNN threshold : {threshold:.2f}")
    print(f"YOLO enabled  : {yolo is not None}")

    done = 0

    for image_path in args.images:

        result = analyse(
            image_path,
            model,
            last_conv,
            yolo,
            threshold,
            args.yolo_conf
        )

        if result is None:
            continue

        done += 1

        print(f"\nImage      : {result['image']}")

        print(
            f"Classifier : {result['label']} "
            f"({result['confidence']:.1%} confidence)"
        )

        if yolo is not None:

            print(
                f"YOLO       : {len(result['boxes'])} box(es)"
            )

            for index, (x1, y1, x2, y2, score) in enumerate(
                result["boxes"],
                1
            ):

                print(
                    f"             Box {index}: "
                    f"score {score:.2f} "
                    f"at ({x1:.0f},{y1:.0f})-"
                    f"({x2:.0f},{y2:.0f})"
                )

        print(f"Summary    : {result['message']}")
        print(f"Saved      : {result['output_path']}")

    print("\n" + "=" * 60)
    print(f"Completed: {done}/{len(args.images)} images")
    print("=" * 60)


if __name__ == "__main__":
    main()