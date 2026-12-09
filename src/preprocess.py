import tensorflow as tf
from pathlib import Path

IMAGE_SIZE = (224, 224)

# Fixed label mapping
CLASS_NAMES = [
    "Non_fractured",
    "Fractured"
]


def create_directory_dataset(
    directory,
    batch_size=16,
    shuffle=False,
    seed=42
):
    """
    Loads the clean classification dataset.

    Expected structure:
        train/
            Fractured/
            Non_fractured/
        valid/
            Fractured/
            Non_fractured/
        test/
            Fractured/
            Non_fractured/
    """

    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {directory}"
        )

    dataset = tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        color_mode="rgb",
        batch_size=batch_size,
        image_size=IMAGE_SIZE,
        shuffle=shuffle,
        seed=seed
    )

    def preprocess(image, label):

        image = tf.cast(image, tf.float32)
        label = tf.cast(label, tf.float32)

        return image, label

    dataset = dataset.map(
        preprocess,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


def list_split_labels(directory):
    """
    Returns labels for class-weight calculation.
    0 = Non_fractured
    1 = Fractured
    """

    directory = Path(directory)

    labels = []

    for class_name, label in [
        ("Non_fractured", 0),
        ("Fractured", 1)
    ]:

        folder = directory / class_name

        if not folder.exists():
            raise FileNotFoundError(
                f"Missing class folder: {folder}"
            )

        count = sum(
            1 for file in folder.iterdir()
            if file.is_file()
        )

        labels.extend([label] * count)

    return labels


def preprocess_image(image_path):
    """
    Loads one image for prediction.
    Returns shape: (1, 224, 224, 3)
    """

    image = tf.keras.utils.load_img(
        image_path,
        color_mode="rgb",
        target_size=IMAGE_SIZE
    )

    image = tf.keras.utils.img_to_array(
        image
    ).astype("float32")

    return tf.expand_dims(image, axis=0)