"""Dataset utilities for preparing and validating ImageFolder datasets.

Provides simple helpers to summarize dataset folders and create a
weighted sampler for imbalanced datasets.
"""
from __future__ import annotations

import os
from collections import Counter
from typing import Dict, Tuple

from torch.utils.data import Dataset, WeightedRandomSampler


def summarize_imagefolder(root: str) -> Dict[str, int]:
    """Return a mapping of class_name -> image_count for the ImageFolder at
    `root` (expects `train`/`val` subdirectories)."""
    summary: Dict[str, int] = {}
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Dataset path not found: {root}")
    for entry in sorted(os.listdir(root)):
        class_path = os.path.join(root, entry)
        if os.path.isdir(class_path):
            cnt = 0
            for _, _, files in os.walk(class_path):
                for f in files:
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                        cnt += 1
            summary[entry] = cnt
    return summary


def create_weighted_sampler(dataset: Dataset) -> WeightedRandomSampler:
    """Create a WeightedRandomSampler to balance classes in an ImageFolder
    dataset. Assumes dataset.targets attribute exists (ImageFolder)."""
    if not hasattr(dataset, "targets"):
        raise ValueError("Dataset does not expose `targets` attribute required for weighting")
    targets = list(dataset.targets)
    count_per_class = Counter(targets)
    # weight for each sample = 1 / (class_count)
    weights = [1.0 / float(count_per_class[t]) for t in targets]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    return sampler


