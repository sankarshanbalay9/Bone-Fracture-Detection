from pathlib import Path
import json

from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "yolo_fracture_best.pt"

DATA_YAML = (
    BASE_DIR
    / "data"
    / "processed"
    / "FracAtlas_Clean"
    / "yolo"
    / "data.yaml"
)

OUTPUT_DIR = BASE_DIR / "results" / "yolo_evaluation"


def main():

    print("=" * 60)
    print("YOLO FRACTURE DETECTION - TEST EVALUATION")
    print("=" * 60)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not DATA_YAML.exists():
        raise FileNotFoundError(DATA_YAML)

    print("\nLoading YOLO model...")

    model = YOLO(str(MODEL_PATH))

    print("YOLO model loaded.")

    print("\nEvaluating on independent TEST split...")

    results = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=600,
        conf=0.25,
        plots=True,
        project=str(OUTPUT_DIR),
        name="yolo_test",
        exist_ok=True
    )

    metrics = {
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
        "mAP50": float(results.box.map50),
        "mAP50_95": float(results.box.map)
    }

    print("\n" + "=" * 60)
    print("FINAL YOLO TEST RESULTS")
    print("=" * 60)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    output_file = OUTPUT_DIR / "yolo_test_metrics.json"

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_file, "w") as file:
        json.dump(metrics, file, indent=4)

    print(f"\nMetrics saved: {output_file}")

    print("\nYOLO evaluation completed.")


if __name__ == "__main__":
    main()