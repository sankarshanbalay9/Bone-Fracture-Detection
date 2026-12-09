"""
Bone Fracture Detection Web Application.

Run from the project root:

    python app.py

Open:
    http://127.0.0.1:7860

Uses:
    models/bone_fracture_clean.keras
    models/yolo_fracture_best.pt
    models/decision_threshold.json

YOLO is optional.
"""

from pathlib import Path

import cv2
import gradio as gr

from src import predict_full as pf


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DEMO_DIR = BASE_DIR / "demo_images"

_cache = {}


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

def get_models():
    """Load models once and reuse them for subsequent predictions."""

    if "classifier" not in _cache:

        print("\nInitialising prediction pipeline...")

        (
            _cache["classifier"],
            _cache["last_conv"]
        ) = pf.load_classifier()

        _cache["yolo"] = pf.load_yolo()

        _cache["threshold"] = pf.load_decision_threshold()

        print("Prediction pipeline initialised successfully.")

    return (
        _cache["classifier"],
        _cache["last_conv"],
        _cache["yolo"],
        _cache["threshold"]
    )


# --------------------------------------------------
# IMAGE ANALYSIS
# --------------------------------------------------

def analyse(image, threshold, yolo_conf, use_yolo):

    if image is None:
        return None, "Please upload an X-ray image first."

    try:

        model, last_conv, yolo, saved_threshold = get_models()

        # Convert Gradio RGB image to OpenCV BGR.
        img_bgr = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR
        )

        # CNN classification and Grad-CAM.
        label, confidence, score, heatmap = pf.classify(
            img_bgr,
            model,
            last_conv,
            threshold
        )

        # YOLO localisation.
        yolo_used = bool(use_yolo) and yolo is not None

        boxes = (
            pf.detect(img_bgr, yolo, yolo_conf)
            if yolo_used
            else []
        )

        # Combine visual results.
        result = pf.compose(
            img_bgr,
            label,
            confidence,
            heatmap,
            boxes,
            yolo_used
        )

        # Convert result to RGB for Gradio.
        result = cv2.cvtColor(
            result,
            cv2.COLOR_BGR2RGB
        )

        # Build prediction summary.
        lines = [
            f"### Prediction: {label}",
            "",
            f"- **Classifier confidence:** {confidence:.1%}",
            f"- **Fracture probability:** {score:.4f}",
            f"- **Applied threshold:** {threshold:.2f}",
        ]

        if yolo_used:

            lines.append(
                f"- **YOLO bounding boxes:** {len(boxes)}"
            )

            for index, (_, _, _, _, box_score) in enumerate(
                boxes,
                1
            ):

                lines.append(
                    f"  - Box {index}: confidence {box_score:.2f}"
                )

        elif use_yolo and yolo is None:

            lines.append(
                "- **YOLO:** Weights unavailable. "
                "Showing CNN and Grad-CAM only."
            )

        else:

            lines.append(
                "- **YOLO:** Disabled for this prediction."
            )

        lines.extend([
            "",
            f"**Summary:** {pf.agreement_message(label, boxes, yolo_used)}",
            "",
            "*Educational prediction only. "
            "This result is not a medical diagnosis.*"
        ])

        return result, "\n".join(lines)

    except Exception as error:

        print(f"Prediction error: {error}")

        return None, (
            "### Prediction failed\n"
            f"Please check the terminal for details.\n\n"
            f"`{error}`"
        )


# --------------------------------------------------
# BUILD GRADIO INTERFACE
# --------------------------------------------------

def build_app():

    example_files = []

    if DEMO_DIR.exists():

        example_files = sorted(
            list(DEMO_DIR.glob("*.jpg"))
            + list(DEMO_DIR.glob("*.jpeg"))
            + list(DEMO_DIR.glob("*.png"))
        )

    # Read saved threshold if available.
    try:
        initial_threshold = pf.load_decision_threshold()
    except Exception:
        initial_threshold = 0.50

    with gr.Blocks(
        title="Bone Fracture Detection",
        theme=gr.themes.Soft()
    ) as demo:

        gr.Markdown(
            """
            # Bone Fracture Detection

            EfficientNetB0 CNN classification + YOLO fracture
            localisation + Grad-CAM visual explanation.

            **For educational and demonstration purposes only.**
            This system is not a medical device and does not provide
            a clinical diagnosis.
            """
        )

        with gr.Row():

            # --------------------------------------
            # INPUT PANEL
            # --------------------------------------

            with gr.Column():

                image = gr.Image(
                    label="Upload an X-ray",
                    type="numpy",
                    image_mode="RGB"
                )

                threshold = gr.Slider(
                    minimum=0.05,
                    maximum=0.95,
                    value=initial_threshold,
                    step=0.01,
                    label="CNN classification threshold",
                    info=(
                        "Loaded from the validation-selected threshold. "
                        "Lower values generally increase fracture sensitivity "
                        "but may increase false positives."
                    )
                )

                yolo_conf = gr.Slider(
                    minimum=0.05,
                    maximum=0.90,
                    value=0.25,
                    step=0.05,
                    label="YOLO minimum box confidence"
                )

                use_yolo = gr.Checkbox(
                    value=True,
                    label="Enable YOLO fracture localisation"
                )

                run = gr.Button(
                    "Analyse X-ray",
                    variant="primary"
                )

            # --------------------------------------
            # OUTPUT PANEL
            # --------------------------------------

            with gr.Column():

                output = gr.Image(
                    label="Analysis: YOLO localisation and Grad-CAM"
                )

                summary = gr.Markdown()

        # --------------------------------------
        # EXAMPLE IMAGES
        # --------------------------------------

        if example_files:

            gr.Examples(
                examples=[
                    [str(path)]
                    for path in example_files
                ],
                inputs=[image],
                label="Demo X-ray images"
            )

        # --------------------------------------
        # BUTTON ACTION
        # --------------------------------------

        run.click(
            fn=analyse,
            inputs=[
                image,
                threshold,
                yolo_conf,
                use_yolo
            ],
            outputs=[
                output,
                summary
            ]
        )

        # --------------------------------------
        # FOOTER
        # --------------------------------------

        gr.Markdown(
            """
            ---

            ### About this system

            - **CNN:** Predicts whether an X-ray is fractured or non-fractured.
            - **YOLO:** Identifies possible fracture locations using bounding boxes.
            - **Grad-CAM:** Highlights image regions that influenced the CNN prediction.

            The models may produce incorrect predictions or miss fractures.
            Always rely on qualified medical professionals for diagnosis.
            """
        )

    return demo


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    demo = build_app()

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True
    )