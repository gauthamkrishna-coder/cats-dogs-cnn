from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import CONFIG
from .data import CatDogDataset, split_dataset, validate_images
from .model import CatDogCNN, count_trainable_parameters
from .preprocessing import get_eval_transforms, get_train_transforms
from .utils import ensure_directories, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Train the Cats vs Dogs CNN")
    parser.add_argument("--epochs", type=int, default=CONFIG.epochs)
    parser.add_argument("--batch-size", type=int, default=CONFIG.batch_size)
    parser.add_argument("--learning-rate", type=float, default=CONFIG.learning_rate)
    parser.add_argument("--image-size", type=int, default=CONFIG.image_size)
    parser.add_argument("--dataset", type=Path, default=CONFIG.dataset_path)
    parser.add_argument("--model-output", type=Path, default=CONFIG.model_dir / "best_model.pth")
    parser.add_argument("--patience", type=int, default=CONFIG.early_stopping_patience)
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")
    return parser.parse_args()


def run_epoch(model, loader, criterion, optimizer, device, train: bool, scaler=None, amp=False):
    model.train() if train else model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, enabled=amp):
                outputs = model(images)
                loss = criterion(outputs, labels)
            if train:
                if scaler:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            running_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, 100.0 * correct / total


def save_plots(history: dict, output_dir: Path) -> None:
    plots_dir = output_dir / "plots"
    ensure_directories([plots_dir])

    plt.figure(figsize=(10, 5))
    plt.plot(history["train_loss"], label="Training loss")
    plt.plot(history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "loss.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(history["train_accuracy"], label="Training accuracy")
    plt.plot(history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "accuracy.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(history["learning_rates"], label="Learning rate")
    plt.xlabel("Epoch")
    plt.ylabel("Learning rate")
    plt.title("Learning Rate Schedule")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "learning_rate.png", dpi=150)
    plt.close()


def train(args=None) -> dict:
    args = args or parse_args()
    seed_everything(CONFIG.seed)
    ensure_directories([CONFIG.model_dir, CONFIG.output_dir])

    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda" and CONFIG.mixed_precision

    paths, labels, dataset_summary = validate_images(args.dataset)
    if not paths:
        raise RuntimeError("No valid JPG, JPEG or PNG images were found")

    (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels) = split_dataset(paths, labels, CONFIG.seed)
    train_dataset = CatDogDataset(train_paths, train_labels, get_train_transforms(args.image_size))
    val_dataset = CatDogDataset(val_paths, val_labels, get_eval_transforms(args.image_size))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=CONFIG.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=CONFIG.num_workers)

    model = CatDogCNN(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = GradScaler("cuda", enabled=amp)

    print("Using device:", device)
    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Testing images:", len(test_paths))
    print("Trainable parameters:", count_trainable_parameters(model))

    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": [], "learning_rates": []}
    best_val_accuracy = -1.0
    epochs_without_improvement = 0
    started = time.time()

    for epoch in range(args.epochs):
        train_loss, train_accuracy = run_epoch(model, train_loader, criterion, optimizer, device, True, scaler, amp)
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, optimizer, device, False)

        scheduler.step(val_accuracy)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)
        history["learning_rates"].append(optimizer.param_groups[0]["lr"])

        print(f"Epoch [{epoch + 1}/{args.epochs}] Train Loss: {train_loss:.4f} Train Accuracy: {train_accuracy:.2f}% | Val Loss: {val_loss:.4f} Val Accuracy: {val_accuracy:.2f}%")

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            epochs_without_improvement = 0
            args.model_output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": ["Cat", "Dog"],
                "image_size": args.image_size,
                "model_type": "CatDogCNN",
                "seed": CONFIG.seed,
                "best_val_accuracy": best_val_accuracy,
                "dataset_summary": dataset_summary,
            }, args.model_output)
            print("Best model saved:", args.model_output)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping triggered")
                break

    save_plots(history, CONFIG.output_dir)
    history["best_val_accuracy"] = best_val_accuracy
    history["training_time_seconds"] = round(time.time() - started, 2)
    (CONFIG.output_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (CONFIG.output_dir / "metrics" / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history

def main() -> None:
    train(parse_args())

if __name__ == "__main__":
    main()