import tensorflow as tf
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dropout,
    Dense,
    RandomFlip,
    RandomRotation,
    RandomZoom
)


def build_model(input_shape=(224, 224, 3)):

    inputs = Input(shape=input_shape, name="xray_input")

    # Data augmentation (active only during training)
    x = RandomFlip("horizontal")(inputs)
    x = RandomRotation(0.03)(x)
    x = RandomZoom(0.08)(x)

    # Pretrained EfficientNetB0
    base_model = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
        name="efficientnetb0"
    )

    # Stage 1: freeze backbone
    base_model.trainable = False

    x = base_model(x, training=False)

    # Classification head
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.30)(x)

    x = Dense(128, activation="relu")(x)
    x = Dropout(0.25)(x)

    outputs = Dense(
        1,
        activation="sigmoid",
        name="fracture_probability"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="fracatlas_efficientnetb0"
    )

    return model, base_model


def get_class_weights(labels):

    labels = np.asarray(labels).astype(int)

    classes = np.unique(labels)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels
    )

    return {
        int(c): float(w)
        for c, w in zip(classes, weights)
    }


def compile_model(model, learning_rate=1e-3):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.AUC(
                curve="PR",
                name="pr_auc"
            )
        ]
    )

    return model


def unfreeze_top_layers(base_model, trainable_layers=30):

    base_model.trainable = True

    cutoff = max(
        0,
        len(base_model.layers) - trainable_layers
    )

    # Freeze lower layers
    for layer in base_model.layers[:cutoff]:
        layer.trainable = False

    # Always freeze BatchNormalization
    for layer in base_model.layers:

        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization
        ):
            layer.trainable = False

    return base_model