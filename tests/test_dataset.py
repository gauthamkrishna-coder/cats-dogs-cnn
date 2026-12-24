from pathlib import Path

from PIL import Image

from src.data import CatDogDataset, split_dataset, validate_images


def test_validate_images_and_labels(tmp_path):
    for class_name in ("Cat", "Dog"):
        folder = tmp_path / class_name
        folder.mkdir()
        Image.new("RGB", (20, 20), "red").save(folder / f"{class_name.lower()}.jpg")
    paths, labels, summary = validate_images(tmp_path)
    assert len(paths) == 2
    assert set(labels) == {0, 1}
    assert summary["valid_images"] == 2
    assert summary["corrupted_images"] == 0


def test_dataset_loading(tmp_path):
    image_path = tmp_path / "cat.jpg"
    Image.new("RGB", (32, 32), "blue").save(image_path)
    dataset = CatDogDataset([image_path], [0])
    image, label = dataset[0]
    assert getattr(image, "size") == (32, 32)
    assert label == 0


def test_stratified_split():
    paths = [Path(str(index)) for index in range(100)]
    labels = [0] * 50 + [1] * 50
    train, val, test = split_dataset(paths, labels, seed=42)
    assert len(train[0]) == 70
    assert len(val[0]) == 15
    assert len(test[0]) == 15
