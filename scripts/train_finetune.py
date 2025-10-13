"""Fine-tune a pretrained vision model on a domain dataset.

Usage:
  python scripts/train_finetune.py \
    --data-dir /path/to/data \
    --model resnet50 \
    --epochs 10 \
    --batch-size 32 \
    --output ./checkpoints

Expect dataset in ImageFolder layout: `data/train/<class>/*`, `data/val/<class>/*`.

Features:
- Supports model selection (resnet50, efficientnet_b0, efficientnet_b4)
- Uses torchvision pretrained weights and transfer learning
- Basic augmentations and ImageNet normalization
- Checkpointing (best val accuracy) and optional TorchScript/ONNX export
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm


def get_args():
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained model")
    parser.add_argument("--data-dir", required=True, help="Root data directory (ImageFolder layout)")
    parser.add_argument("--model", default="resnet50", choices=["resnet50", "efficientnet_b0", "efficientnet_b4"], help="Model to fine-tune")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output", default="./checkpoints", help="Output directory for checkpoints and exports")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience in epochs")
    parser.add_argument("--min-delta", type=float, default=1e-4, help="Minimum accuracy improvement to reset early stopping")
    parser.add_argument("--export-torchscript", action="store_true")
    parser.add_argument("--export-onnx", action="store_true")
    return parser.parse_args()


def build_transforms(input_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(input_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize(int(input_size * 1.14)),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, val_tf


def load_datasets(data_dir: str, input_size: int, batch_size: int, workers: int):
    train_tf, val_tf = build_transforms(input_size)
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    return train_loader, val_loader, len(train_ds.classes)


def get_model(name: str, num_classes: int):
    name = name.lower()
    if name == "resnet50":
        model = models.resnet50(pretrained=True)
        # replace final fc
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        input_size = 224
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(pretrained=True)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        input_size = 224
    elif name == "efficientnet_b4":
        model = models.efficientnet_b4(pretrained=True)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        input_size = 380
    else:
        raise ValueError(f"Unsupported model: {name}")
    return model, input_size


def evaluate(model: torch.nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total if total > 0 else 0.0


def train(args):
    os.makedirs(args.output, exist_ok=True)
    # provisional model to determine input size
    dummy_model, default_input = get_model(args.model, 1000)
    _, val_tf = build_transforms(default_input)

    train_loader, val_loader, num_classes = load_datasets(args.data_dir, default_input, args.batch_size, args.workers)
    model, input_size = get_model(args.model, num_classes)
    device = torch.device(args.device)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    best_acc = 0.0
    best_path = None
    epochs_no_improve = 0
    patience = args.patience
    min_delta = args.min_delta
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        start_time = time.time()
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", unit="batch")
        for images, labels in loop:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            loop.set_postfix(loss=loss.item())

        scheduler.step()
        epoch_loss = running_loss / (len(train_loader.dataset) or 1)
        val_acc = evaluate(model, val_loader, device)
        epoch_time = time.time() - start_time
        print(f"Epoch {epoch}/{args.epochs} - loss: {epoch_loss:.4f} - val_acc: {val_acc:.4f} - time: {epoch_time:.1f}s")

        # checkpoint best
        if val_acc > best_acc + min_delta:
            best_acc = val_acc
            epochs_no_improve = 0
            best_path = os.path.join(args.output, f"best_{args.model}.pth")
            torch.save({"model_state_dict": model.state_dict(), "acc": best_acc}, best_path)
            print(f"New best model saved to {best_path}")
        else:
            epochs_no_improve += 1
            print(f"No improvement for {epochs_no_improve} epoch(s) (patience={patience})")

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered (no improvement for {patience} epochs)")
            break

    print(f"Training complete. Best val acc: {best_acc:.4f} saved to {best_path}")

    if args.export_torchscript and best_path:
        # load best
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        example = torch.randn(1, 3, input_size, input_size).to(device)
        traced = torch.jit.trace(model, example)
        ts_path = os.path.join(args.output, f"{args.model}_best.pt")
        traced.save(ts_path)
        print(f"Exported TorchScript to {ts_path}")

    if args.export_onnx and best_path:
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        example = torch.randn(1, 3, input_size, input_size).to(device)
        onnx_path = os.path.join(args.output, f"{args.model}_best.onnx")
        torch.onnx.export(model, example, onnx_path, opset_version=12, do_constant_folding=True)
        print(f"Exported ONNX to {onnx_path}")


if __name__ == "__main__":
    args = get_args()
    train(args)


