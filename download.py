#!/usr/bin/env python3
"""Simple FMD dataset downloader and split creator."""

import argparse
import random
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

MATERIALS = ["fabric", "foliage", "glass", "leather", "metal", "paper", "plastic", "stone", "water", "wood"]
FMD_URL = "http://people.csail.mit.edu/celiu/CVPR2010/FMD/FMD.zip"


def download_and_extract(data_dir: Path) -> None:
    """Download and extract FMD dataset."""
    zip_path = data_dir / "FMD.zip"

    if not zip_path.exists():
        print(f"Downloading {FMD_URL}...")
        data_dir.mkdir(exist_ok=True)
        urlretrieve(FMD_URL, zip_path)
        print("Download complete.")

    fmd_dir = data_dir / "FMD"
    if not fmd_dir.exists():
        print("Extracting FMD.zip...")
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(data_dir)
        print("Extraction complete.")


def create_splits(data_dir: Path, train_ratio: float, val_ratio: float) -> None:
    """Create train/val/test splits."""
    image_dir = data_dir / "image"

    # Collect all image files
    all_files = []
    for material in MATERIALS:
        material_dir = image_dir / material
        if material_dir.exists():
            for img in material_dir.glob("*.jpg"):
                all_files.append((img.relative_to(data_dir), material))

    # Shuffle and split
    random.seed(42)
    random.shuffle(all_files)

    total = len(all_files)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    splits = {
        "train": all_files[:train_end],
        "val": all_files[train_end:val_end],
        "test": all_files[val_end:]
    }

    # Write split files
    for split_name, files in splits.items():
        split_file = data_dir / f"{split_name}.txt"
        with open(split_file, 'w') as f:
            for img_path, material in files:
                f.write(f"{img_path} {material}\n")
        print(f"Created {split_file} with {len(files)} images")


def main():
    parser = argparse.ArgumentParser(description="Download FMD dataset and create splits")
    parser.add_argument("--data-dir", type=Path, default="data", help="Data directory (default: data)")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Train split ratio (default: 0.7)")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio (default: 0.15)")

    args = parser.parse_args()

    download_and_extract(args.data_dir)
    create_splits(args.data_dir, args.train_ratio, args.val_ratio)
    print("Done!")


if __name__ == "__main__":
    main()