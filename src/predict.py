from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from .config import CONFIG
from .model import CatDogCNN
from .preprocessing import get_eval_transforms


def load_predictor(checkpoint: Path, force_cpu: bool = False):
    device = torch.device("cpu" if force_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint_data = torch.load(checkpoint, map_location=device, weights_only=False)
    classes = list(checkpoint_data["classes"])
    image_size = int(checkpoint_data["image_size"])
    model = CatDogCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(checkpoint_data["model_state_dict"])
    model.eval()
    return model, classes, image_size, device


def predict_image(image_path: Path, checkpoint: Path = CONFIG.model_dir / "best_model.pth", force_cpu: bool = False) -> dict:
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image does not exist: {image_path}")
    model, classes, image_size, device = load_predictor(checkpoint, force_cpu)
    image = Image.open(image_path).convert("RGB")
    tensor = get_eval_transforms(image_size)(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu()
    predicted_index = int(probabilities.argmax().item())
    return {
        "image_path": str(image_path),
        "predicted_class": classes[predicted_index],
        "confidence": float(probabilities[predicted_index].item()),
        "probabilities": {name: float(probabilities[index].item()) for index, name in enumerate(classes)},
    }


def predict_batch(paths: list[Path], checkpoint: Path = CONFIG.model_dir / "best_model.pth", force_cpu: bool = False) -> list[dict]:
    return [predict_image(path, checkpoint, force_cpu) for path in paths]


def parse_args():
    parser = argparse.ArgumentParser(description="Predict Cat or Dog from one or more images")
    parser.add_argument("--image", type=Path, help="One input image")
    parser.add_argument("--batch", nargs="+", type=Path, help="Multiple input images")
    parser.add_argument("--checkpoint", type=Path, default=CONFIG.model_dir / "best_model.pth")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.image:
        print(predict_image(args.image, args.checkpoint, args.cpu))
    elif args.batch:
        for result in predict_batch(args.batch, args.checkpoint, args.cpu):
            print(result)
    else:
        raise SystemExit("Provide --image or --batch")


if __name__ == "__main__":
    main()
