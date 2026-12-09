import json
from pathlib import Path

import tensorflow as tf

from src.model import (
    build_model,
    compile_model,
    get_class_weights,
    unfreeze_top_layers
)

from src.preprocess import (
    create_directory_dataset,
    list_split_labels
)


# ==============================
# CONFIGURATION
# ==============================

DATA_ROOT = Path(
    "data/processed/FracAtlas_Clean/classification"
)

MODEL_DIR = Path("models")

BATCH_SIZE = 16
EPOCHS_STAGE1 = 15
EPOCHS_STAGE2 = 20

SEED = 42


# ==============================
# VALIDATION
# ==============================

def evaluate_validation(model, dataset):

    results = model.evaluate(
        dataset,
        verbose=0,
        return_dict=True
    )

    return results


# ==============================
# MAIN TRAINING
# ==============================

def main():

    tf.keras.utils.set_random_seed(SEED)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_dir = DATA_ROOT / "train"
    valid_dir = DATA_ROOT / "valid"

    if not train_dir.exists():
        raise FileNotFoundError(
            f"Training dataset missing: {train_dir}"
        )

    if not valid_dir.exists():
        raise FileNotFoundError(
            f"Validation dataset missing: {valid_dir}"
        )

    print("\n" + "=" * 65)
    print("FRACATLAS - EFFICIENTNETB0 TRAINING")
    print("=" * 65)

    # ==============================
    # LOAD DATASETS
    # ==============================

    print("\nLoading training dataset...")

    train_ds = create_directory_dataset(
        train_dir,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED
    )

    print("\nLoading validation dataset...")

    valid_ds = create_directory_dataset(
        valid_dir,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # ==============================
    # CLASS WEIGHTS
    # ==============================

    train_labels = list_split_labels(train_dir)

    class_weights = get_class_weights(
        train_labels
    )

    print("\nClass distribution:")

    print(
        f"Non-fractured: {train_labels.count(0)}"
    )

    print(
        f"Fractured: {train_labels.count(1)}"
    )

    print("\nClass weights:")
    print(class_weights)

    # ==============================
    # BUILD MODEL
    # ==============================

    print("\nBuilding EfficientNetB0...")

    model, base_model = build_model()

    model.summary()

    # ==============================
    # STAGE 1
    # TRAIN CLASSIFICATION HEAD
    # ==============================

    print("\n" + "=" * 65)
    print("STAGE 1: TRAINING CLASSIFICATION HEAD")
    print("=" * 65)

    compile_model(
        model,
        learning_rate=1e-3
    )

    stage1_path = (
        MODEL_DIR / "bone_fracture_clean_stage1.keras"
    )

    callbacks_stage1 = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=stage1_path,
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            patience=5,
            mode="max",
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        )
    ]

    history1 = model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=EPOCHS_STAGE1,
        class_weight=class_weights,
        callbacks=callbacks_stage1,
        verbose=1
    )

    model.save(stage1_path)

    print("\nStage 1 completed.")

    # ==============================
    # STAGE 2
    # FINE-TUNING
    # ==============================

    print("\n" + "=" * 65)
    print("STAGE 2: FINE-TUNING EFFICIENTNETB0")
    print("=" * 65)

    base_model = model.get_layer(
        "efficientnetb0"
    )

    unfreeze_top_layers(
        base_model,
        trainable_layers=30
    )

    compile_model(
        model,
        learning_rate=1e-5
    )

    stage2_path = (
        MODEL_DIR / "bone_fracture_clean_stage2.keras"
    )

    callbacks_stage2 = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=stage2_path,
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            patience=6,
            mode="max",
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]

    history2 = model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=EPOCHS_STAGE2,
        class_weight=class_weights,
        callbacks=callbacks_stage2,
        verbose=1
    )

    model.save(stage2_path)

    print("\nStage 2 completed.")

    # ==============================
    # COMPARE BOTH STAGES
    # ==============================

    print("\nComparing validation performance...")

    model1 = tf.keras.models.load_model(
        stage1_path
    )

    model2 = tf.keras.models.load_model(
        stage2_path
    )

    metrics1 = evaluate_validation(
        model1,
        valid_ds
    )

    metrics2 = evaluate_validation(
        model2,
        valid_ds
    )

    print("\nStage 1 validation metrics:")
    print(metrics1)

    print("\nStage 2 validation metrics:")
    print(metrics2)

    if metrics2["auc"] >= metrics1["auc"]:

        best_model = model2
        selected_stage = "stage2"
        best_metrics = metrics2

    else:

        best_model = model1
        selected_stage = "stage1"
        best_metrics = metrics1

    # ==============================
    # SAVE FINAL MODEL
    # ==============================

    final_path = (
        MODEL_DIR / "bone_fracture_clean.keras"
    )

    best_model.save(final_path)

    summary = {

        "selected_stage": selected_stage,

        "stage1_validation": metrics1,

        "stage2_validation": metrics2,

        "selected_validation_auc": float(
            best_metrics["auc"]
        ),

        "class_mapping": {
            "Non_fractured": 0,
            "Fractured": 1
        }
    }

    summary_path = (
        MODEL_DIR / "clean_training_summary.json"
    )

    summary_path.write_text(
        json.dumps(summary, indent=4)
    )

    # ==============================
    # COMPLETION
    # ==============================

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"\nSelected model: {selected_stage}")

    print(
        f"Validation AUC: {best_metrics['auc']:.4f}"
    )

    print(f"\nFinal model: {final_path}")

    print(f"Training summary: {summary_path}")

    print("\nExisting CNN and YOLO weights remain untouched.")


if __name__ == "__main__":
    main()