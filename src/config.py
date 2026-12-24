from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    dataset_path: Path = PROJECT_ROOT / "dataset"
    cat_folder: str = "Cat"
    dog_folder: str = "Dog"
    image_size: int = 128
    batch_size: int = 32
    epochs: int = 15
    learning_rate: float = 0.001
    seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    early_stopping_patience: int = 5
    mixed_precision: bool = True
    num_workers: int = 0
    model_dir: Path = PROJECT_ROOT / "models"
    output_dir: Path = PROJECT_ROOT / "outputs"


CONFIG = Config()
