"""Lab 8: CNN image classification."""
from pathlib import Path
import argparse
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Conv2D, BatchNormalization, MaxPooling2D, Flatten, Dense, Dropout,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator, DirectoryIterator

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = (180, 180)
CLASS_NAMES = ["Cat", "Dog"]
SEED = 42


class IntervalLogger(tf.keras.callbacks.Callback):
    """Print progress at approximately ten evenly spaced epoch intervals."""

    def __init__(self, verbose: int = 1):
        super().__init__()
        self.default_verbose = verbose
        self.epoch_interval = 1

    def on_train_begin(self, logs=None):
        self.epoch_interval = max(1, int(self.params.get("epochs", 10)) // 10)

    def on_epoch_end(self, epoch, logs=None):
        total = self.params.get("epochs", epoch + 1)
        if self.default_verbose and (
            epoch == 0 or (epoch + 1) % self.epoch_interval == 0 or epoch + 1 == total
        ):
            metrics = " - ".join(f"{key}: {float(value):.4f}"
                                 for key, value in (logs or {}).items())
            print(f"Epoch {epoch + 1}/{total} - {metrics}")


def train_dataset(batch_size: int = 64) -> Tuple[DirectoryIterator, DirectoryIterator, DirectoryIterator]:
    """Load augmented training data, clean validation data and held-out test data."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    dir_train = ROOT / "PetImages" / "train"
    dir_test = ROOT / "PetImages" / "val"
    for directory in (dir_train, dir_test):
        for class_name in CLASS_NAMES:
            if not (directory / class_name).is_dir():
                raise FileNotFoundError("Dataset missing. Run python download_dataset.py first.")

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        zoom_range=0.3,
        rotation_range=50,
        width_shift_range=0.1,
        height_shift_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        validation_split=0.1,
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.1)
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)
    common = dict(target_size=IMAGE_SIZE, batch_size=batch_size,
                  class_mode="categorical", classes=CLASS_NAMES, seed=SEED)
    train = train_datagen.flow_from_directory(
        str(dir_train), subset="training", shuffle=True, **common)
    val = val_datagen.flow_from_directory(
        str(dir_train), subset="validation", shuffle=False, **common)
    test = test_datagen.flow_from_directory(str(dir_test), shuffle=False, **common)
    if any(generator.samples == 0 for generator in (train, val, test)):
        raise ValueError("Training, validation and test sets must all contain images.")
    return train, val, test


def CNN() -> Sequential:
    """Construct the exact CNN architecture specified in the laboratory."""
    model = Sequential(name="pet_image_cnn")
    model.add(Input(shape=(180, 180, 3)))
    for filters in (128, 256, 512):
        model.add(Conv2D(filters, (3, 3), strides=(2, 2),
                         padding="same", activation="relu"))
        model.add(BatchNormalization())
        model.add(MaxPooling2D(pool_size=(3, 3), strides=(2, 2)))
    model.add(Flatten())
    model.add(Dense(1024, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(2, activation="softmax"))
    return model


def train(batch_size: int = 32, epochs: int = 10) -> Tuple[Sequential, DirectoryIterator]:
    """Compile, train and evaluate the CNN; return model and test generator."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    tf.keras.utils.set_random_seed(SEED)
    train_data, val_data, test_data = train_dataset(batch_size)
    model = CNN()
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    history = model.fit(
        train_data, validation_data=val_data, epochs=epochs,
        callbacks=[IntervalLogger()], verbose=0,
    )
    test_data.reset()
    test_loss, test_acc = model.evaluate(test_data, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    test_data.reset()
    plot_history(history)
    model.save(ROOT / "pets_model.keras")
    return model, test_data


def plot_history(history):
    """Save training and validation learning curves."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ("loss", "accuracy")):
        values = history.history[key]
        epochs = range(1, len(values) + 1)
        ax.plot(epochs, values, marker="o", label="Training")
        ax.plot(epochs, history.history["val_" + key], marker="o", label="Validation")
        ax.set(xlabel="Epoch", ylabel=key.title(), title=key.title())
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(ROOT / "training_history.png", dpi=150)
    return fig


def visualize_augmented_images(train_data: DirectoryIterator) -> None:
    """Show up to sixteen augmented images from the training set."""
    images, labels = train_data[0]
    names = {v: k for k, v in train_data.class_indices.items()}
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < min(len(images), 16):
            ax.imshow(images[i])
            ax.set_title(names[int(np.argmax(labels[i]))])
    fig.tight_layout()
    fig.savefig(ROOT / "augmented_images.png", dpi=150)


def visualize_predictions(model: Sequential, test_data: DirectoryIterator) -> None:
    """Show actual and predicted labels for a held-out image batch."""
    images, labels = test_data[0]
    images, labels = images[:16], labels[:16]
    predictions = model.predict(images, verbose=0)
    names = {v: k for k, v in test_data.class_indices.items()}
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < len(images):
            predicted = int(np.argmax(predictions[i]))
            actual = int(np.argmax(labels[i]))
            ax.imshow(images[i])
            ax.set_title(f"Pred: {names[predicted]}\nTrue: {names[actual]}")
    fig.tight_layout()
    fig.savefig(ROOT / "predictions.png", dpi=150)
    plt.show()


def main(batch_size: int = 32, epochs: int = 10, show: bool = True):
    if not show:
        plt.switch_backend("Agg")
    tf.keras.utils.set_random_seed(SEED)
    train_data, _, _ = train_dataset(batch_size)
    visualize_augmented_images(train_data)
    model, test_data = train(batch_size=batch_size, epochs=epochs)
    visualize_predictions(model, test_data)
    plt.close("all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    main(args.batch_size, args.epochs, not args.no_show)
