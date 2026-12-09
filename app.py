"""
Web app for the bone fracture project.

Run from the project root (with the venv active):
    pip install gradio
    python app.py
Then open http://127.0.0.1:7860 in your browser.

Needs src/predict_full.py plus:
    models/bone_fracture_model.keras
    models/yolo_fracture_best.pt   (optional; without it the app shows classifier + Grad-CAM only)
"""
from pathlib import Path

import cv2
import gradio as gr

from src import predict_full as pf

_cache = {}


def get_models():
    """Load the models once, on the first request."""
    if "classifier" not in _cache:
        _cache["classifier"], _cache["last_conv"] = pf.load_classifier()
        _cache["yolo"] = pf.load_yolo()
    return _cache["classifier"], _cache["last_conv"], _cache["yolo"]


def analyse(image, threshold, yolo_conf, use_yolo):
    if image is None:
        return None, "Please upload an X-ray image first."

    try:
        model, last_conv, yolo = get_models()
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        label, confidence, score, heatmap = pf.classify(img_bgr, model, last_conv, threshold)

        yolo_used = bool(use_yolo) and yolo is not None
        boxes = pf.detect(img_bgr, yolo, yolo_conf) if yolo_used else []

        result = pf.compose(img_bgr, label, confidence, heatmap, boxes, yolo_used)
        result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

        lines = [
            f"### {label}",
            f"- **Classifier confidence:** {confidence:.1%} (fracture score {score:.2f}, threshold {threshold:.2f})",
        ]
        if yolo_used:
            lines.append(f"- **YOLO boxes found:** {len(boxes)}")
            for i, (_, _, _, _, s) in enumerate(boxes, 1):
                lines.append(f"  - Box {i}: score {s:.2f}")
        elif use_yolo and yolo is None:
            lines.append("- YOLO weights not found, showing the classifier and Grad-CAM only.")
        lines.append(f"- **Summary:** {pf.agreement_message(label, boxes, yolo_used)}")
        return result, "\n".join(lines)

    except Exception as e:  # show the problem in the page instead of crashing
        return None, f"Something went wrong: `{e}`"


def build_app():
    example_files = sorted(Path("demo_images").glob("*.jpg"))

    with gr.Blocks(title="Bone Fracture Detection") as demo:
        gr.Markdown(
            "# Bone Fracture Detection\n"
            "EfficientNetB0 classifier + YOLO11s fracture localisation + Grad-CAM explanation.\n\n"
            "**For education and demonstration only. Not a medical device and not a diagnosis.**"
        )

        with gr.Row():
            with gr.Column():
                image = gr.Image(label="Upload an X-ray", type="numpy", image_mode="RGB")
                threshold = gr.Slider(
                    0.05, 0.95, value=0.5, step=0.05,
                    label="Classifier threshold",
                    info="Lower finds more fractures but gives more false alarms. 0.2 = the high-recall setting from our tests.",
                )
                yolo_conf = gr.Slider(
                    0.05, 0.9, value=0.25, step=0.05,
                    label="YOLO minimum box confidence",
                )
                use_yolo = gr.Checkbox(value=True, label="Show YOLO fracture boxes")
                run = gr.Button("Analyse", variant="primary")
            with gr.Column():
                output = gr.Image(label="Result: YOLO location (left) and Grad-CAM (right)")
                summary = gr.Markdown()

        if example_files:
            gr.Examples(
                examples=[[str(p)] for p in example_files],
                inputs=[image],
                label="Demo images",
            )

        run.click(analyse, inputs=[image, threshold, yolo_conf, use_yolo], outputs=[output, summary])

        gr.Markdown(
            "Results on the FracAtlas test set: classifier accuracy 86.6% and fracture recall 63.9% at threshold 0.5 "
            "(78.7% recall at 0.2, with more false alarms); YOLO mAP50 0.454. "
            "Models can miss fractures and can mark healthy images, so always rely on a clinician."
        )
    return demo


if __name__ == "__main__":
    build_app().launch(inbrowser=True)
