import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from src.gradcam import (
    get_last_conv_layer,
    make_gradcam_heatmap,
    overlay_heatmap
)

DEFAULT_MODEL = "models/bone_fracture_clean.keras"


def load_model_and_setup(model_path=DEFAULT_MODEL):

    print(f"Loading model: {model_path}")

    model = tf.keras.models.load_model(model_path)

    last_conv_layer = get_last_conv_layer(model)

    print(f"Model loaded successfully.")
    print(f"Grad-CAM layer: {last_conv_layer}")

    return model, last_conv_layer


def preprocess_image(image_bgr):
    """
    Convert OpenCV BGR image into RGB model input.

    Output:
        (1, 224, 224, 3)
        float32
        Pixel range [0,255]
    """

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    image_rgb = cv2.resize(
        image_rgb,
        (224, 224),
        interpolation=cv2.INTER_AREA
    )

    image_rgb = image_rgb.astype(np.float32)

    return np.expand_dims(image_rgb, axis=0)


def predict_and_visualize(
    image_path,
    model,
    last_conv_layer,
    threshold=0.5,
    output_dir="results/predictions"
):

    image_path = Path(image_path)

    original_img = cv2.imread(str(image_path))

    if original_img is None:
        print(f"Could not load image: {image_path}")
        return None

    # Preprocessing
    img_array = preprocess_image(original_img)

    # Prediction
    prediction = float(
        model.predict(img_array, verbose=0)[0][0]
    )

    label = (
        "Fractured"
        if prediction >= threshold
        else "Non-fractured"
    )

    confidence = (
        prediction
        if prediction >= threshold
        else 1.0 - prediction
    )

    # Grad-CAM
    heatmap = make_gradcam_heatmap(
        img_array,
        model,
        last_conv_layer
    )

    display_img = cv2.resize(
        original_img,
        (224, 224)
    )

    overlayed, _ = overlay_heatmap(
        heatmap,
        display_img
    )

    # Save output
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / (
        f"{image_path.stem}_clean_gradcam.jpg"
    )

    cv2.imwrite(
        str(output_path),
        overlayed
    )

    return {
        "image": image_path.name,
        "label": label,
        "confidence": confidence,
        "raw_score": prediction,
        "output_path": output_path
    }


def get_threshold():

    threshold_file = Path(
        "models/decision_threshold.json"
    )

    if threshold_file.exists():

        try:
            data = json.loads(
                threshold_file.read_text()
            )

            return float(data["threshold"])

        except Exception:
            pass

    return 0.5


def main():

    parser = argparse.ArgumentParser(
        description="Clean CNN bone fracture prediction with Grad-CAM"
    )

    parser.add_argument(
        "images",
        nargs="+",
        help="Path(s) to X-ray images"
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=None
    )

    args = parser.parse_args()

    threshold = (
        args.threshold
        if args.threshold is not None
        else get_threshold()
    )

    model, last_conv_layer = load_model_and_setup(
        args.model
    )

    print("\n" + "=" * 60)
    print("CLEAN CNN PREDICTIONS")
    print("=" * 60)

    results = []

    for image_path in args.images:

        result = predict_and_visualize(
            image_path,
            model,
            last_conv_layer,
            threshold
        )

        if result is None:
            continue

        results.append(result)

        print(f"\nImage: {result['image']}")
        print(f"Prediction: {result['label']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Fracture score: {result['raw_score']:.4f}")
        print(f"Grad-CAM: {result['output_path']}")

    print("\n" + "=" * 60)
    print(
        f"Completed: {len(results)}/{len(args.images)} images"
    )
    print("=" * 60)


if __name__ == "__main__":
    main()