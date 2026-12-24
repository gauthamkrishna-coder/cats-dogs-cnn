from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class CatDogDataset(Dataset):
    def __init__(self, paths: list[Path], labels: list[int], transform=None) -> None:
        if len(paths) != len(labels):
            raise ValueError("paths and labels must have the same length")
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        image = Image.open(self.paths[index]).convert("RGB")
        image = self.transform(image) if self.transform else image
        return image, self.labels[index]


def validate_images(dataset_path: Path, class_names: tuple[str, str] = ("Cat", "Dog")) -> tuple[list[Path], list[int], dict]:
    valid_paths: list[Path] = []
    labels: list[int] = []
    corrupted: list[str] = []
    distribution: Counter = Counter()

    for label, class_name in enumerate(class_names):
        folder = dataset_path / class_name
        if not folder.exists():
            raise FileNotFoundError(f"Dataset folder does not exist: {folder}")
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    with Image.open(path) as image:
                        image.verify()
                    valid_paths.append(path)
                    labels.append(label)
                    distribution[class_name] += 1
                except (UnidentifiedImageError, OSError):
                    corrupted.append(str(path))

    summary = {
        "valid_images": len(valid_paths),
        "corrupted_images": len(corrupted),
        "corrupted_paths": corrupted,
        "class_distribution": dict(distribution),
    }
    return valid_paths, labels, summary


def find_duplicate_images(paths: Iterable[Path]) -> dict[str, list[str]]:
    digest_groups: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        digest_groups[digest].append(str(path))
    return {digest: group for digest, group in digest_groups.items() if len(group) > 1}


def split_dataset(paths: list[Path], labels: list[int], seed: int = 42):
    duplicate_groups: dict[str, list[int]] = defaultdict(list)
    for index, path in enumerate(paths):
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except (FileNotFoundError, OSError):
            digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()
        duplicate_groups[digest].append(index)

    group_paths: list[Path] = []
    group_labels: list[int] = []
    group_members: dict[str, list[Path]] = {}
    for digest, indexes in duplicate_groups.items():
        group_labels.append(labels[indexes[0]])
        group_paths.append(paths[indexes[0]])
        group_members[digest] = [paths[index] for index in indexes]

    train_groups, temp_groups, train_labels, temp_labels = train_test_split(
        list(range(len(group_paths))), group_labels, test_size=0.30, random_state=seed, stratify=group_labels
    )
    val_groups, test_groups, val_labels, test_labels = train_test_split(
        temp_groups, temp_labels, test_size=0.50, random_state=seed, stratify=temp_labels
    )

    def expand(group_indexes: list[int]) -> tuple[list[Path], list[int]]:
        expanded_paths: list[Path] = []
        expanded_labels: list[int] = []
        for group_index in group_indexes:
            representative = group_paths[group_index]
            try:
                digest = hashlib.sha256(representative.read_bytes()).hexdigest()
            except (FileNotFoundError, OSError):
                digest = hashlib.sha256(str(representative).encode("utf-8")).hexdigest()
            for path in group_members[digest]:
                expanded_paths.append(path)
                expanded_labels.append(labels[paths.index(path)])
        return expanded_paths, expanded_labels

    return expand(train_groups), expand(val_groups), expand(test_groups)
