import cv2
import numpy as np
import tensorflow as tf


def get_last_conv_layer(model):
    """
    Find the last convolutional layer inside the EfficientNetB0 backbone.
    Returns its layer name.
    """

    backbone = model.get_layer("efficientnetb0")

    for layer in reversed(backbone.layers):

        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name

    raise ValueError(
        "No Conv2D layer found inside EfficientNetB0."
    )


def make_gradcam_heatmap(
    img_array,
    model,
    last_conv_layer_name,
    pred_index=None
):
    """
    Generate Grad-CAM heatmap for the EfficientNetB0 classifier.

    This implementation explicitly connects:
        Input
          -> Augmentation
          -> EfficientNetB0
          -> Last convolutional layer
          -> Classification head

    This avoids the disconnected nested-model output error.
    """

    backbone = model.get_layer("efficientnetb0")

    target_layer = backbone.get_layer(
        last_conv_layer_name
    )

    # Model that extracts the target convolutional
    # activations and EfficientNet backbone output.
    feature_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[
            target_layer.output,
            backbone.output
        ]
    )

    # Locate the backbone in the complete model.
    backbone_index = model.layers.index(backbone)

    # Run all layers before EfficientNetB0.
    x = tf.convert_to_tensor(
        img_array,
        dtype=tf.float32
    )

    for layer in model.layers[1:backbone_index]:

        x = layer(
            x,
            training=False
        )

    with tf.GradientTape() as tape:

        # Extract convolutional activations and backbone features.
        conv_outputs, backbone_outputs = feature_model(
            x,
            training=False
        )

        tape.watch(conv_outputs)

        # Pass backbone features through the original
        # classification head.
        predictions = backbone_outputs

        for layer in model.layers[backbone_index + 1:]:

            predictions = layer(
                predictions,
                training=False
            )

        if pred_index is None:
            class_score = predictions[:, 0]
        else:
            class_score = predictions[:, pred_index]

    # Calculate gradients of the prediction with respect
    # to the convolutional feature maps.
    grads = tape.gradient(
        class_score,
        conv_outputs
    )

    if grads is None:
        raise RuntimeError(
            "Grad-CAM gradients are None. "
            "Unable to connect convolutional features "
            "to the classifier output."
        )

    # Global average pooling of gradients.
    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    # Remove batch dimension.
    conv_outputs = conv_outputs[0]

    # Weighted combination of feature maps.
    heatmap = tf.reduce_sum(
        conv_outputs * pooled_grads,
        axis=-1
    )

    # ReLU: retain positive contributions.
    heatmap = tf.maximum(
        heatmap,
        0
    )

    # Normalize.
    max_value = tf.reduce_max(heatmap)

    heatmap = tf.where(
        max_value > 0,
        heatmap / (max_value + tf.keras.backend.epsilon()),
        tf.zeros_like(heatmap)
    )

    return heatmap.numpy()


def overlay_heatmap(
    heatmap,
    img,
    alpha=0.4
):
    """
    Overlay Grad-CAM heatmap on an original BGR image.

    Returns:
        overlay: Combined image
        heatmap_color: Colored heatmap
    """

    heatmap = np.asarray(
        heatmap,
        dtype=np.float32
    )

    heatmap = cv2.resize(
        heatmap,
        (img.shape[1], img.shape[0])
    )

    heatmap = np.uint8(
        255 * np.clip(heatmap, 0, 1)
    )

    heatmap_color = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        img,
        1 - alpha,
        heatmap_color,
        alpha,
        0
    )

    return overlay, heatmap_color