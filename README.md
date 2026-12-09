# 🦴 AI-Based Bone Fracture Detection

An AI-powered bone fracture detection system using Deep Learning, Computer Vision and Explainable AI.

## Overview

This project analyzes X-ray images to identify potential bone fractures using:

- **CNN / EfficientNetB0:** Binary fracture classification.
- **Grad-CAM:** Visual explanation of image regions influencing the classification.
- **YOLO:** Fracture localization through object detection.
- **Gradio:** Interactive application interface.

## Technology Stack

- Python
- TensorFlow / Keras
- OpenCV
- EfficientNetB0
- YOLO (Ultralytics)
- Grad-CAM
- Gradio

## Project Structure

```text
Bone-Fracture-Detection/
│
├── app.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── model.py
│   ├── preprocess.py
│   ├── gradcam.py
│   ├── predict.py
│   └── predict_full.py
│
├── models/
│   ├── bone_fracture_model.keras
│   ├── bone_fracture_model2.keras
│   └── yolo_fracture_best.pt
│
├── demo_images/
├── notebook/
│   └── training.ipynb
│
└── tests/
```

*Note: Model weights and datasets are maintained separately and are not included in this GitHub repository.*

## Run Locally

Clone the repository:

```bash
git clone https://github.com/sankarshanbalay9/Bone-Fracture-Detection.git
cd Bone-Fracture-Detection
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Ensure the required trained model weights are placed inside the `models/` directory.

Launch the application:

```bash
python app.py
```

## Project Objectives

1. Detect potential fractures in bone X-ray images.
2. Provide visual explanations using Grad-CAM.
3. Localize suspected fracture regions using YOLO.
4. Provide an interactive interface for image analysis.

## Disclaimer

This project is developed for academic and research purposes. It is not a substitute for professional medical evaluation or diagnosis.
