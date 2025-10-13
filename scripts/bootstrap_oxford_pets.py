"""Download and split Oxford-IIIT Pet dataset into ImageFolder train/val.

Outputs to `data/train/<class>` and `data/val/<class>` with an 80/20 split
by default.

Usage:
  python scripts/bootstrap_oxford_pets.py --output ./data --val-split 0.2
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import tarfile
from pathlib import Path
from typing import List

import urllib.request


IMAGES_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz"
ANNOTATIONS_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz"


def download(url: str, dest: Path) -> None:
    print(f"Downloading {url} to {dest}")
    urllib.request.urlretrieve(url, dest)


def extract_tar(tar_path: Path, dest: Path) -> None:
    print(f"Extracting {tar_path} to {dest}")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=dest)


def split_by_class(images_dir: Path, out_dir: Path, val_split: float = 0.2) -> None:
    # images_dir contains files like Airedale_terrier_1.jpg
    class_to_files = {}
    for p in images_dir.iterdir():
        if not p.is_file():
            continue
        name = p.stem
        # class name is everything before the last underscore
        if "_" in name:
            cls = "_".join(name.split("_")[:-1])
        else:
            cls = name
        class_to_files.setdefault(cls, []).append(p)

    train_dir = out_dir / "train"
    val_dir = out_dir / "val"
    for d in (train_dir, val_dir):
        d.mkdir(parents=True, exist_ok=True)

    for cls, files in class_to_files.items():
        random.shuffle(files)
        cut = int(len(files) * (1.0 - val_split))
        train_files = files[:cut]
        val_files = files[cut:]
        class_train_dir = train_dir / cls
        class_val_dir = val_dir / cls
        class_train_dir.mkdir(parents=True, exist_ok=True)
        class_val_dir.mkdir(parents=True, exist_ok=True)
        for f in train_files:
            shutil.copy(f, class_train_dir / f.name)
        for f in val_files:
            shutil.copy(f, class_val_dir / f.name)


def main():
    parser = argparse.ArgumentParser(description="Bootstrap Oxford-IIIT Pet into ImageFolder")
    parser.add_argument("--output", default="./data", help="Output directory for train/val folders")
    parser.add_argument("--val-split", type=float, default=0.2, help="Fraction for validation split")
    args = parser.parse_args()

    out = Path(args.output)
    tmp = out / "_tmp_oxford"
    tmp.mkdir(parents=True, exist_ok=True)

    images_tar = tmp / "images.tar.gz"
    annotations_tar = tmp / "annotations.tar.gz"

    download(IMAGES_URL, images_tar)
    download(ANNOTATIONS_URL, annotations_tar)

    extract_tar(images_tar, tmp)
    extract_tar(annotations_tar, tmp)

    images_dir = tmp / "images"
    if not images_dir.exists():
        raise RuntimeError("images directory missing after extraction")

    split_by_class(images_dir, out, val_split=args.val_split)

    # cleanup
    shutil.rmtree(tmp)
    print(f"Bootstrapped dataset at {out.resolve()} (train/val)")


if __name__ == "__main__":
    main()


