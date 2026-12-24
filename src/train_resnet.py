from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models

from .config import CONFIG
from .data import CatDogDataset, split_dataset, validate_images
from .preprocessing import get_eval_transforms, get_train_transforms


def build_resnet18(freeze_features: bool = True) -> models.ResNet:
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    if freeze_features:
        for parameter in model.parameters():
            parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def train_resnet(args=None) -> dict:
    parser = argparse.ArgumentParser(description="Optional ResNet18 transfer learning experiment")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--fine-tune", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args() if args is None else args

    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    paths, labels, _ = validate_images(CONFIG.dataset_path)
    train_split, val_split, _ = split_dataset(paths, labels, CONFIG.seed)
    train_paths, train_labels = train_split
    val_paths, val_labels = val_split

    train_loader = DataLoader(CatDogDataset(train_paths, train_labels, get_train_transforms(CONFIG.image_size)), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(CatDogDataset(val_paths, val_labels, get_eval_transforms(CONFIG.image_size)), batch_size=args.batch_size)

    model = build_resnet18(freeze_features=not args.fine_tune).to(device)
    optimizer = optim.Adam(filter(lambda parameter: parameter.requires_grad, model.parameters()), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()

    started = time.time()
    for epoch in range(args.epochs):
        model.train()
        correct = total = 0
        for images, labels_batch in train_loader:
            images, labels_batch = images.to(device), labels_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels_batch)
            loss.backward()
            optimizer.step()
            correct += (model(images).argmax(1) == labels_batch).sum().item()
            total += labels_batch.size(0)
        model.eval()
        val_correct = val_total = 0
        with torch.no_grad():
            for images, labels_batch in val_loader:
                images, labels_batch = images.to(device), labels_batch.to(device)
                val_correct += (model(images).argmax(1) == labels_batch).sum().item()
                val_total += labels_batch.size(0)
        print(f"Epoch [{epoch + 1}/{args.epochs}] Train Accuracy: {100 * correct / total:.2f}% Val Accuracy: {100 * val_correct / val_total:.2f}%")

    elapsed = round(time.time() - started, 2)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    torch.save({"model_state_dict": model.state_dict(), "classes": ["Cat", "Dog"], "image_size": CONFIG.image_size, "model_type": "ResNet18"}, CONFIG.model_dir / "resnet18.pth")
    return {"training_time_seconds": elapsed, "trainable_parameters": trainable}


def main() -> None:
    print(train_resnet())


if __name__ == "__main__":
    main()
