"""EfficientNetB0 classifier with the augmentation layers built into the model."""


def build_augmentation():
    """Random augmentations applied to training batches only (Keras disables them at inference)."""
    from tensorflow.keras import Sequential, layers

    return Sequential(
        [
            layers.RandomRotation(factor=0.15),
            layers.RandomTranslation(height_factor=0.1, width_factor=0.1),
            layers.RandomFlip(),
            layers.GaussianNoise(stddev=0.09),
            layers.RandomContrast(factor=0.1),
        ],
        name="img_augmentation",
    )


def build_model(image_size=224, num_classes=2, dropout=0.4, learning_rate=1e-3, weights="imagenet"):
    """Build and compile the classifier.

    The network takes images with values in 0-255 (EfficientNet rescales internally) and
    returns one softmax probability per class. All layers are trainable, as in the original
    notebook.
    """
    import tensorflow as tf
    from tensorflow.keras import layers

    inputs = layers.Input(shape=(image_size, image_size, 3))
    augmented = build_augmentation()(inputs)
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False, weights=weights, input_tensor=augmented
    )

    x = layers.GlobalAveragePooling2D(name="avg_pool")(backbone.output)
    x = layers.BatchNormalization(name="head_batch_norm")(x)
    x = layers.Dropout(dropout, name="top_dropout")(x)
    # Softmax matches SparseCategoricalCrossentropy, which expects probabilities that sum to 1.
    outputs = layers.Dense(num_classes, activation="softmax", name="pred")(x)

    model = tf.keras.Model(inputs, outputs, name="EfficientNet")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model
