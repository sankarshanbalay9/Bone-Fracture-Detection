"""
Full pipeline: EfficientNetB0 classifier + YOLO fracture localisation + Grad-CAM.

Usage (from the project root, with the venv active):
    python -m src.predict_full path/to/xray.jpg
    python -m src.predict_full img1.jpg img2.jpg --threshold 0.4

Needs:
    models/bone_fracture_model.keras   (classifier, from training.ipynb)
    models/yolo_fracture_best.pt       (YOLO weights, from yolo_training.ipynb)
If the YOLO file or the ultralytics package is missing, it still runs
the classifier + Grad-CAM and prints a note.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

CLASSIFIER_PATH = "models/bone_fracture_model.keras"
YOLO_PATH = "models/yolo_fracture_best.pt"
DISPLAY_WIDTH = 600  # every panel is drawn at this width


def load_classifier(path=CLASSIFIER_PATH):
    import tensorflow as tf
    from src.gradcam import get_last_conv_layer

    print("Loading classifier...")
    model = tf.keras.models.load_model(path)
    last_conv = get_last_conv_layer(model)
    print(f"Classifier loaded | Last conv layer: {last_conv}")
    return model, last_conv


def load_yolo(path=YOLO_PATH):
    if not Path(path).exists():
        print(f"YOLO weights not found at {path} -> running without boxes")
        return None
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics is not installed (pip install ultralytics) -> running without boxes")
        return None
    print("Loading YOLO...")
    return YOLO(path)


def classify(img_bgr, model, last_conv, threshold=0.5):
    """Same preprocessing as src/predict.py. Returns label, confidence, raw score, Grad-CAM heatmap."""
    import tensorflow as tf
    from src.gradcam import make_gradcam_heatmap

    small = cv2.resize(img_bgr, (224, 224))
    arr = tf.keras.applications.efficientnet.preprocess_input(small.astype(np.float32))
    arr = np.expand_dims(arr, axis=0)

    score = float(model.predict(arr, verbose=0)[0][0])
    label = "Fractured" if score > threshold else "Non-fractured"
    confidence = score if score > threshold else 1 - score
    heatmap = make_gradcam_heatmap(arr, model, last_conv)
    return label, confidence, score, heatmap


def detect(img_bgr, yolo, conf=0.25):
    """Run YOLO on the full image. Returns a list of (x1, y1, x2, y2, score) in original pixels."""
    result = yolo.predict(img_bgr, imgsz=600, conf=conf, verbose=False)[0]
    boxes = []
    for b in result.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        boxes.append((x1, y1, x2, y2, float(b.conf[0])))
    return boxes


def agreement_message(label, boxes, yolo_used):
    if not yolo_used:
        return "YOLO not used"
    fractured = label == "Fractured"
    if fractured and boxes:
        return "Both models agree: fracture likely"
    if fractured and not boxes:
        return "Classifier flags a fracture, YOLO found no location"
    if not fractured and boxes:
        return "YOLO found a possible fracture, classifier says none - review manually"
    return "Both models agree: no fracture found"


def _resize_to_width(img, width):
    scale = width / img.shape[1]
    return cv2.resize(img, (width, int(round(img.shape[0] * scale)))), scale


def compose(img_bgr, label, confidence, heatmap, boxes, yolo_used):
    """Two panels side by side: [X-ray + YOLO boxes] [Grad-CAM], with a text header."""
    from src.gradcam import overlay_heatmap

    display, scale = _resize_to_width(img_bgr, DISPLAY_WIDTH)

    boxed = display.copy()
    for (x1, y1, x2, y2, s) in boxes:
        p1 = (int(x1 * scale), int(y1 * scale))
        p2 = (int(x2 * scale), int(y2 * scale))
        cv2.rectangle(boxed, p1, p2, (0, 0, 255), 2)
        cv2.putText(boxed, f"{s:.2f}", (p1[0], max(p1[1] - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    cam, _ = overlay_heatmap(heatmap, display)

    for panel, title in ((boxed, "YOLO location" if yolo_used else "X-ray"),
                         (cam, "Grad-CAM")):
        cv2.putText(panel, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    body = np.hstack([boxed, cam])
    header = np.zeros((70, body.shape[1], 3), dtype=np.uint8)
    line1 = f"Classifier: {label} ({confidence:.1%})   |   YOLO boxes: {len(boxes) if yolo_used else 'n/a'}"
    line2 = agreement_message(label, boxes, yolo_used)
    cv2.putText(header, line1, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(header, line2, (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
    return np.vstack([header, body])


def analyse(image_path, model, last_conv, yolo, threshold, yolo_conf, output_dir="results/predictions"):
    image_path = Path(image_path)
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Could not load image: {image_path}")
        return None

    label, confidence, score, heatmap = classify(img, model, last_conv, threshold)
    boxes = detect(img, yolo, yolo_conf) if yolo is not None else []

    out = compose(img, label, confidence, heatmap, boxes, yolo is not None)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{image_path.stem}_full.jpg"
    cv2.imwrite(str(out_path), out)

    return {
        "image": image_path.name,
        "label": label,
        "confidence": confidence,
        "raw_score": score,
        "boxes": boxes,
        "message": agreement_message(label, boxes, yolo is not None),
        "output_path": out_path,
    }


def main():
    parser = argparse.ArgumentParser(description="Classifier + YOLO + Grad-CAM for X-ray images")
    parser.add_argument("images", nargs="+", help="Path(s) to X-ray image(s)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Classifier threshold for 'Fractured' (lower = higher recall). Default 0.5")
    parser.add_argument("--yolo-conf", type=float, default=0.25,
                        help="Minimum YOLO box confidence. Default 0.25")
    parser.add_argument("--no-yolo", action="store_true", help="Skip YOLO (classifier + Grad-CAM only)")
    args = parser.parse_args()

    model, last_conv = load_classifier()
    yolo = None if args.no_yolo else load_yolo()

    print("\n" + "=" * 60)
    print("RUNNING FULL PIPELINE")
    print("=" * 60)

    done = 0
    for path in args.images:
        r = analyse(path, model, last_conv, yolo, args.threshold, args.yolo_conf)
        if r is None:
            continue
        done += 1
        print(f"\n {r['image']}")
        print(f" Classifier : {r['label']} ({r['confidence']:.1%} confidence)")
        if yolo is not None:
            print(f" YOLO       : {len(r['boxes'])} box(es)")
            for i, (x1, y1, x2, y2, s) in enumerate(r["boxes"], 1):
                print(f"              box {i}: score {s:.2f}  at ({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})")
        print(f" Summary    : {r['message']}")
        print(f" Saved      : {r['output_path']}")

    print("\n" + "=" * 60)
    print(f" Done! Processed {done}/{len(args.images)} images")
    print("=" * 60)


if __name__ == "__main__":
    main()
