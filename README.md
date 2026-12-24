# Cats vs Dogs CNN

A reproducible PyTorch project for binary image classification with a custom CNN and an optional ResNet18 transfer-learning comparison.

## Project Overview

This project predicts whether an RGB image contains a cat or a dog. It includes dataset validation, stratified splitting, augmentation, GPU-enabled training, early stopping, evaluation, and command-line inference.

## Architecture

```mermaid
flowchart LR
    A[Dataset: Cat / Dog] --> B[Validation and Duplicate Check]
    B --> C[70 / 15 / 15 Stratified Split]
    C --> D[Augmentation and Normalization]
    D --> E[Custom CNN]
    E --> F[Training and Validation]
    F --> G[Best Checkpoint]
    G --> H[Test Evaluation]
    G --> I[CLI Prediction]
```

The custom CNN contains three convolution/pooling blocks and a flattened 256-neuron classifier head. It outputs two logits and uses `CrossEntropyLoss`.

## Dataset

Place JPG, JPEG, or PNG files in:

```text
dataset/
├── Cat/
└── Dog/
```

The current dataset is excluded from GitHub by `.gitignore`. Download the Microsoft Cats vs Dogs dataset from Kaggle and arrange the extracted images as above.

## Installation

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Training

```powershell
python -m src.train
```

Useful overrides:

```powershell
python -m src.train --epochs 15 --batch-size 32 --learning-rate 0.001 --image-size 128
python -m src.train --cpu
```

## Evaluation

```powershell
python -m src.evaluate
```

This writes `outputs/metrics/evaluation_metrics.json`, `outputs/metrics/classification_report.txt`, and `outputs/plots/confusion_matrix.png`.

## Prediction

```powershell
python -m src.predict --image dataset/Cat/example.jpg
python -m src.predict --batch dataset/Cat/example.jpg dataset/Dog/example.jpg
```

## Optional ResNet18 Comparison

```powershell
python -m src.train_resnet --epochs 5
python -m src.train_resnet --epochs 5 --fine-tune
```

## Tests

```powershell
python -m pytest -q
```

## Reproducibility

A fixed seed, 70/15/15 stratified split, independent test data, and checkpoint metadata are used. Actual training metrics and graphs are generated only after a training run and are not fabricated.

## Limitations

Training quality depends on dataset size, image quality, and class balance. The baseline CNN is intentionally simple and may benefit from stronger augmentation or transfer learning.
