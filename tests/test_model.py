import torch

from src.model import CatDogCNN
from src.predict import predict_image


def test_cnn_output_dimensions():
    model = CatDogCNN()
    output = model(torch.randn(4, 3, 128, 128))
    assert output.shape == (4, 2)


def test_checkpoint_save_and_load(tmp_path):
    model = CatDogCNN()
    checkpoint = tmp_path / "model.pth"
    torch.save({"model_state_dict": model.state_dict(), "classes": ["Cat", "Dog"], "image_size": 128}, checkpoint)
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert loaded["classes"] == ["Cat", "Dog"]
    new_model = CatDogCNN()
    new_model.load_state_dict(loaded["model_state_dict"])


def test_predict_output_format(tmp_path):
    from PIL import Image

    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (128, 128), "white").save(image_path)
    checkpoint = tmp_path / "model.pth"
    model = CatDogCNN()
    torch.save({"model_state_dict": model.state_dict(), "classes": ["Cat", "Dog"], "image_size": 128}, checkpoint)
    result = predict_image(image_path, checkpoint, force_cpu=True)
    assert set(result) >= {"predicted_class", "confidence", "probabilities", "image_path"}
    assert result["predicted_class"] in ("Cat", "Dog")
