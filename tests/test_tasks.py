"""Architecture and training-contract tests without downloading the real dataset."""
import numpy as np
import pytest
import tensorflow as tf

import tasks


def test_cnn_architecture():
    model = tasks.CNN()
    assert model.input_shape == (None, 180, 180, 3)
    assert model.output_shape == (None, 2)
    layers = model.layers
    assert len(layers) == 13
    for index, filters in enumerate((128, 256, 512)):
        conv, norm, pool = layers[index * 3:index * 3 + 3]
        assert isinstance(conv, tf.keras.layers.Conv2D)
        assert conv.filters == filters
        assert conv.kernel_size == (3, 3)
        assert conv.strides == (2, 2)
        assert conv.padding == "same"
        assert conv.activation.__name__ == "relu"
        assert isinstance(norm, tf.keras.layers.BatchNormalization)
        assert isinstance(pool, tf.keras.layers.MaxPooling2D)
        assert pool.pool_size == (3, 3)
        assert pool.strides == (2, 2)
        assert pool.padding == "valid"
    assert isinstance(layers[9], tf.keras.layers.Flatten)
    assert isinstance(layers[10], tf.keras.layers.Dense)
    assert layers[10].units == 1024
    assert layers[10].activation.__name__ == "relu"
    assert isinstance(layers[11], tf.keras.layers.Dropout)
    assert layers[11].rate == pytest.approx(0.3)
    assert layers[12].units == 2
    assert layers[12].activation.__name__ == "softmax"


def test_cnn_forward_pass():
    model = tasks.CNN()
    output = model(np.zeros((1, 180, 180, 3), dtype=np.float32), training=False).numpy()
    assert output.shape == (1, 2)
    assert np.isfinite(output).all()
    np.testing.assert_allclose(output.sum(axis=1), 1.0, atol=1e-6)


def test_train_contract(monkeypatch, tmp_path):
    from unittest.mock import Mock
    from types import SimpleNamespace

    train_data, val_data, test_data = Mock(), Mock(), Mock()
    load = Mock(return_value=(train_data, val_data, test_data))
    model = Mock()
    model.fit.return_value = SimpleNamespace(history={
        "loss": [0.7], "val_loss": [0.69], "accuracy": [0.5], "val_accuracy": [0.5]})
    model.evaluate.return_value = (0.69, 0.5)
    monkeypatch.setattr(tasks, "train_dataset", load)
    monkeypatch.setattr(tasks, "CNN", lambda: model)
    monkeypatch.setattr(tasks, "ROOT", tmp_path)
    result, returned_test = tasks.train(batch_size=4, epochs=1)
    load.assert_called_once_with(4)
    model.compile.assert_called_once_with(
        optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary.assert_called_once()
    assert model.fit.call_args.args == (train_data,)
    assert model.fit.call_args.kwargs["validation_data"] is val_data
    assert model.fit.call_args.kwargs["epochs"] == 1
    assert model.fit.call_args.kwargs["verbose"] == 0
    assert isinstance(model.fit.call_args.kwargs["callbacks"][0], tasks.IntervalLogger)
    model.evaluate.assert_called_once_with(test_data, verbose=0)
    assert result is model
    assert returned_test is test_data
    assert (tmp_path / "training_history.png").exists()


def test_dataset_splits(monkeypatch, tmp_path):
    from PIL import Image
    for split, count in (("train", 10), ("val", 2)):
        for label in tasks.CLASS_NAMES:
            folder = tmp_path / "PetImages" / split / label
            folder.mkdir(parents=True)
            for i in range(count):
                Image.new("RGB", (12, 12), (i, 10, 20)).save(folder / f"{i}.png")
    monkeypatch.setattr(tasks, "ROOT", tmp_path)
    train, val, test = tasks.train_dataset(batch_size=2)
    assert (train.samples, val.samples, test.samples) == (18, 2, 4)
    assert set(train.filepaths).isdisjoint(val.filepaths)
    assert train.class_indices == val.class_indices == test.class_indices == {"Cat": 0, "Dog": 1}
    assert not val.shuffle and not test.shuffle
    assert val.image_data_generator.rotation_range == 0
    assert test.image_data_generator.rotation_range == 0
