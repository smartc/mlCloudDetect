#!/usr/bin/env python3
"""
Train a cloud detection model and export to ONNX.

Uses PyTorch with MobileNetV3-Small (pretrained on ImageNet) fine-tuned
for binary classification (Clear/Cloudy). Exports directly to ONNX format
compatible with the mlCloudDetect detector.

Requirements (install on training machine):
    pip install torch torchvision onnx onnxscript

Usage:
    python train_model.py                          # Train from ./images/
    python train_model.py --data ./sorted_images   # Custom data directory
    python train_model.py --epochs 25 --lr 0.0005  # Custom hyperparameters

Data directory should be in ImageFolder format:
    images/
    +-- clear/
    |   +-- img001.jpg
    |   +-- img002.jpg
    +-- cloudy/
        +-- img001.jpg
        +-- img002.jpg

Use sort_images.py to create this structure from training capture data.
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
import datetime as dt
import re


class ModelWithSoftmax(nn.Module):
    """Wraps a model to apply softmax on output for ONNX export."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.model(x), dim=1)


def _capture_group(path: str) -> str | None:
    """Day/night group key from a YYYYMMDD_HHMMSS (UTC) filename."""
    m = re.search(r"(\d{8})_(\d{6})", Path(path).name)
    if not m:
        return None
    t = dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    return (t - dt.timedelta(hours=18)).strftime("%Y-%m-%d")


def train(
    data_dir: str = "./images",
    model_out: str = "model.onnx",
    labels_out: str = "labels.txt",
    img_size: int = 224,
    batch_size: int = 32,
    epochs: int = 15,
    lr: float = 0.001,
    patience: int = 5,
    freeze: bool = True,
    group_split: bool = True,
) -> None:
    """Train the model and export to ONNX.

    Args:
        data_dir: Path to ImageFolder dataset.
        model_out: Output path for ONNX model.
        labels_out: Output path for labels file.
        img_size: Input image size (square).
        batch_size: Training batch size.
        epochs: Maximum training epochs.
        lr: Initial learning rate.
        patience: Early stopping patience (epochs without improvement).
        freeze: Freeze backbone, only train classifier (recommended for <1000 images).
    """
    # --- Transforms ---
    # Normalize to [-1, 1] to match detector preprocessing:
    #   detector does: (pixel / 127.5) - 1.0
    #   ToTensor maps [0,255] -> [0,1], then Normalize([0.5]*3, [0.5]*3)
    #   does: (x - 0.5) / 0.5 = 2x - 1, mapping [0,1] -> [-1,1]
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    # --- Dataset ---
    full_dataset = datasets.ImageFolder(data_dir)
    class_names = full_dataset.classes
    num_classes = len(class_names)

    print(f"Dataset: {len(full_dataset)} images, {num_classes} classes: {class_names}")

    if num_classes < 2:
        print("Error: Need at least 2 classes. Check your data directory structure.")
        sys.exit(1)

    # Stratified split preserves class ratios in train/val sets. Captures minutes
    # apart are near-duplicates, so by default whole days are held out together
    # (grouped by the UTC timestamp in the filename, shifted 18 h so a night stays in one group).
    targets = [s[1] for s in full_dataset.samples]
    groups = [_capture_group(p) for p, _ in full_dataset.samples]
    if group_split and None not in groups:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        train_idx, val_idx = next(sgkf.split(range(len(targets)), targets, groups))
        train_idx, val_idx = list(train_idx), list(val_idx)
        print(f"Grouped split: {len(set(groups))} days, {len({groups[i] for i in val_idx})} held out")
    else:
        if group_split:
            print("Some filenames have no YYYYMMDD_HHMMSS timestamp; using a random split")
        train_idx, val_idx = train_test_split(
            range(len(full_dataset)), test_size=0.2, stratify=targets, random_state=42,
        )

    train_ds = Subset(datasets.ImageFolder(data_dir, transform=train_transform), train_idx)
    val_ds = Subset(datasets.ImageFolder(data_dir, transform=val_transform), val_idx)
    train_size = len(train_idx)
    val_size = len(val_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    # Report class distribution
    train_targets = [targets[i] for i in train_idx]
    for i, name in enumerate(class_names):
        count = train_targets.count(i)
        print(f"  {name}: {count} train, {[targets[j] for j in val_idx].count(i)} val")

    print(f"Split: {train_size} train, {val_size} validation")

    # --- Model ---
    model = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)

    # Freeze backbone to prevent overfitting on small datasets
    if freeze:
        for param in model.features.parameters():
            param.requires_grad = False
        trainable = model.classifier.parameters()
        print("Backbone frozen, training classifier only")
    else:
        trainable = model.parameters()
        print("Training all layers")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Device: {device}")

    # --- Training ---
    # Weight classes inversely to their frequency so the minority class
    # (Clear) gets higher loss, preventing bias toward majority (Cloudy)
    class_counts = torch.tensor([train_targets.count(i) for i in range(num_classes)],
                                dtype=torch.float)
    class_weights = (1.0 / class_counts) * class_counts.sum() / num_classes
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_acc = 0.0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(epochs):
        # Train
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            train_correct += (out.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)

        # Validate
        model.eval()
        val_correct = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(dim=1)
                val_correct += (preds == labels).sum().item()

        scheduler.step()

        train_acc = train_correct / train_total * 100
        val_acc = val_correct / val_size * 100
        avg_loss = running_loss / len(train_loader)

        print(
            f"Epoch {epoch + 1:2d}/{epochs} | "
            f"Loss: {avg_loss:.4f} | "
            f"Train: {train_acc:.1f}% | "
            f"Val: {val_acc:.1f}%",
            end="",
        )

        # Track best model
        if val_acc > best_acc:
            best_acc = val_acc
            # Clone the tensors: state_dict().copy() would keep references that
            # later epochs keep updating, so the "best" model would be the last one.
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
            print(" *best*")
        else:
            epochs_without_improvement += 1
            print()

        # Early stopping
        if epochs_without_improvement >= patience:
            print(f"Early stopping after {patience} epochs without improvement")
            break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"\nBest validation accuracy: {best_acc:.1f}%")

    # Keep the trained weights even if the ONNX export below fails
    checkpoint = str(Path(model_out).with_suffix(".pt"))
    torch.save({"state_dict": model.state_dict(), "classes": class_names}, checkpoint)
    print(f"Saved PyTorch checkpoint: {checkpoint}")

    # --- Export to ONNX ---
    # Wrap with softmax so ONNX model outputs probabilities (matching
    # what the detector expects for confidence values).
    export_model = ModelWithSoftmax(model)
    export_model.eval()
    export_model = export_model.to(device)

    dummy = torch.randn(1, 3, img_size, img_size).to(device)
    torch.onnx.export(
        export_model,
        dummy,
        model_out,
        input_names=["input"],
        output_names=["output"],
    )
    print(f"Saved ONNX model: {model_out}")

    # --- Generate labels.txt ---
    # Format matches what detector._load_labels() expects: "0 Clear\n1 Cloudy\n"
    with open(labels_out, "w") as f:
        for idx, name in enumerate(class_names):
            # Capitalize class names (ImageFolder uses directory names which
            # are typically lowercase)
            f.write(f"{idx} {name.capitalize()}\n")

    print(f"Saved labels: {labels_out}")
    print(f"Class mapping: { {name: idx for idx, name in enumerate(class_names)} }")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train cloud detection model and export to ONNX",
    )
    parser.add_argument(
        "--data", default="./images",
        help="Path to ImageFolder dataset (default: ./images)",
    )
    parser.add_argument(
        "--output", default="model.onnx",
        help="Output ONNX model path (default: model.onnx)",
    )
    parser.add_argument(
        "--labels", default="labels.txt",
        help="Output labels file path (default: labels.txt)",
    )
    parser.add_argument(
        "--epochs", type=int, default=15,
        help="Max training epochs (default: 15)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Batch size (default: 32)",
    )
    parser.add_argument(
        "--lr", type=float, default=0.001,
        help="Learning rate (default: 0.001)",
    )
    parser.add_argument(
        "--patience", type=int, default=5,
        help="Early stopping patience (default: 5)",
    )
    parser.add_argument(
        "--unfreeze", action="store_true",
        help="Train all layers instead of just classifier (use with >1000 images)",
    )
    parser.add_argument(
        "--random-split", action="store_true",
        help="Random train/val split instead of holding out whole days",
    )
    args = parser.parse_args()

    train(
        data_dir=args.data,
        model_out=args.output,
        labels_out=args.labels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        freeze=not args.unfreeze,
        group_split=not args.random_split,
    )


if __name__ == "__main__":
    main()
