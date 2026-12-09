import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from src.preprocess import create_directory_dataset


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed" / "FracAtlas_Clean" / "classification"
MODEL_PATH = BASE_DIR / "models" / "bone_fracture_clean.keras"

THRESHOLD_PATH = BASE_DIR / "models" / "decision_threshold.json"
METRICS_PATH = BASE_DIR / "models" / "clean_test_metrics.json"

BATCH_SIZE = 16

CLASS_NAMES = ["Non_fractured", "Fractured"]


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}\n"
            "Run train_cnn.py first."
        )

    print("\nLoading trained CNN model...")

    model = tf.keras.models.load_model(MODEL_PATH)

    print("Model loaded successfully.")

    return model


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

def load_dataset(split):

    split_path = DATA_DIR / split

    if not split_path.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {split_path}"
        )

    dataset = create_directory_dataset(
        split_path,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return dataset


# --------------------------------------------------
# GET PREDICTIONS
# --------------------------------------------------

def get_predictions(model, dataset):

    actual_labels = []
    probabilities = []

    print("\nGenerating predictions...")

    for images, labels in dataset:

        predictions = model.predict(images, verbose=0)

        actual_labels.extend(
            labels.numpy().reshape(-1).astype(int)
        )

        probabilities.extend(
            predictions.reshape(-1)
        )

    return (
        np.asarray(actual_labels, dtype=int),
        np.asarray(probabilities, dtype=float)
    )


# --------------------------------------------------
# FIND BEST VALIDATION THRESHOLD
# --------------------------------------------------

def find_best_threshold(y_true, probabilities):

    thresholds = np.arange(0.05, 0.96, 0.01)

    best_threshold = 0.50
    best_f1 = -1
    best_recall = -1

    print("\nFinding the best threshold using validation data...")

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        if (
            f1 > best_f1
            or (np.isclose(f1, best_f1) and recall > best_recall)
        ):
            best_f1 = f1
            best_recall = recall
            best_threshold = float(threshold)

    print(f"\nBest validation threshold: {best_threshold:.2f}")
    print(f"Validation F1-score: {best_f1:.4f}")
    print(f"Validation recall: {best_recall:.4f}")

    return best_threshold


# --------------------------------------------------
# EVALUATE TEST DATA
# --------------------------------------------------

def evaluate_test_set(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_true, predictions)

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(y_true, probabilities)

    pr_auc = average_precision_score(y_true, probabilities)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    report = classification_report(
        y_true,
        predictions,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True
    )

    metrics = {
        "threshold": float(threshold),
        "test_samples": int(len(y_true)),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "fracture_recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report
    }

    print("\n" + "=" * 55)
    print("FINAL TEST RESULTS")
    print("=" * 55)

    print(f"Threshold       : {threshold:.2f}")
    print(f"Test samples    : {len(y_true)}")
    print(f"Accuracy        : {accuracy:.4f}")
    print(f"Precision       : {precision:.4f}")
    print(f"Fracture Recall : {recall:.4f}")
    print(f"F1-score        : {f1:.4f}")
    print(f"ROC-AUC         : {roc_auc:.4f}")
    print(f"PR-AUC          : {pr_auc:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    return metrics


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("FRACATLAS CNN EVALUATION")
    print("=" * 55)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    model = load_model()

    # Tune threshold using validation data only.
    validation_dataset = load_dataset("valid")

    y_valid, valid_probabilities = get_predictions(
        model,
        validation_dataset
    )

    best_threshold = find_best_threshold(
        y_valid,
        valid_probabilities
    )

    # Save the selected threshold for prediction and app use.
    threshold_data = {
        "threshold": best_threshold,
        "selected_using": "validation",
        "selection_metric": "F1-score"
    }

    with open(THRESHOLD_PATH, "w") as file:
        json.dump(threshold_data, file, indent=4)

    print(f"\nThreshold saved: {THRESHOLD_PATH}")

    # Evaluate the test set only after threshold selection.
    test_dataset = load_dataset("test")

    y_test, test_probabilities = get_predictions(
        model,
        test_dataset
    )

    metrics = evaluate_test_set(
        y_test,
        test_probabilities,
        best_threshold
    )

    with open(METRICS_PATH, "w") as file:
        json.dump(metrics, file, indent=4)

    print(f"\nTest metrics saved: {METRICS_PATH}")

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()