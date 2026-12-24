from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

from .config import CONFIG
from .data import CatDogDataset, split_dataset, validate_images
from .model import CatDogCNN
from .preprocessing import get_eval_transforms


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the saved Cats vs Dogs model")
    parser.add_argument("--checkpoint", type=Path, default=CONFIG.model_dir / "best_model.pth")
    parser.add_argument("--dataset", type=Path, default=CONFIG.dataset_path)
    parser.add_argument("--batch-size", type=int, default=CONFIG.batch_size)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def evaluate(checkpoint: Path, dataset_path: Path = CONFIG.dataset_path, batch_size: int = CONFIG.batch_size, force_cpu: bool = False) -> dict:
    device = torch.device("cpu" if force_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint_data = torch.load(checkpoint, map_location=device, weights_only=False)
    classes = checkpoint_data["classes"]
    image_size = checkpoint_data["image_size"]

    paths, labels, _ = validate_images(dataset_path)
    _, _, test_split = split_dataset(paths, labels, CONFIG.seed)
    test_paths, test_labels = test_split
    test_dataset = CatDogDataset(test_paths, test_labels, get_eval_transforms(image_size))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = CatDogCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(checkpoint_data["model_state_dict"])
    model.eval()

    predictions = []
    targets = []
    with torch.no_grad():
        for images, labels_batch in test_loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(1).cpu().tolist())
            targets.extend(labels_batch.tolist())

    metrics = {
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision_macro": float(precision_score(targets, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(targets, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "test_samples": len(targets),
        "classification_report": classification_report(targets, predictions, target_names=classes, output_dict=True, zero_division=0),
    }

    cm = confusion_matrix(targets, predictions)
    output_dir = CONFIG.output_dir / "metrics"
    plots_dir = CONFIG.output_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    (output_dir / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report_text = classification_report(targets, predictions, target_names=classes, zero_division=0)
    (output_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    return metrics


def main() -> None:
    args = parse_args()
    metrics = evaluate(args.checkpoint, args.dataset, args.batch_size, args.cpu)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
