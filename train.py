#!/usr/bin/env python3
"""Minimal training script for material classification."""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from utils import (setup_logger,
                   MaterialDataset,
                   MaterialClassifier,
                   get_transforms,
                   train_epoch,
                   validate)

logger = setup_logger("train")

MATERIALS = [
    "fabric",
    "foliage",
    "glass",
    "leather",
    "metal",
    "paper",
    "plastic",
    "stone",
    "water",
    "wood"]



def main():
    parser = argparse.ArgumentParser(description="Train material classifier")
    parser.add_argument("--data-dir", type=Path, required=True, help="Data directory containing splits")
    parser.add_argument("--epochs", type=int, default=7, help="Number of epochs (default: 7)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate (default: 3e-4)")
    parser.add_argument("--device", type=str, default=None, help="Device: cpu, cuda, or mps (default: auto)")

    args = parser.parse_args()

    # Setup device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Set random seed
    torch.manual_seed(42)

    # Create dataloaders
    train_dataset = MaterialDataset(
        args.data_dir / "train.txt",
        args.data_dir,
        transform=get_transforms("train")
    )
    val_dataset = MaterialDataset(
        args.data_dir / "val.txt",
        args.data_dir,
        transform=get_transforms("val")
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # Create model
    print("Loading DINOv2 model...")
    model = MaterialClassifier(num_classes=len(MATERIALS))
    model = model.to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable_params:,}")

    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Training loop
    best_val_acc = 0.0

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")

        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc

    print(f"\nTraining complete! Best validation accuracy: {best_val_acc:.2f}%")

    # Export best model to TorchScript
    print("\nExporting best model to TorchScript...")
    model.eval()
    example_input = torch.randn(1, 3, 224, 224, device=device)
    scripted_model = torch.jit.trace(model, example_input)
    torchscript_path = "best_model.pt"
    scripted_model.save(str(torchscript_path))
    print(f"TorchScript model saved to: {torchscript_path}")

if __name__ == "__main__":
    main()
