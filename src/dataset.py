from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Subset
from torchvision.datasets import ImageFolder

from .transforms import get_transforms


def get_folds(dataset: ImageFolder) -> np.ndarray:
    series = [Path(path).stem.rsplit("_", 1)[0] for path, _ in dataset.samples]
    counts = pd.crosstab(series, dataset.targets)
    totals = np.zeros((5, len(dataset.classes)), dtype=int)
    assignments = {}

    # Сначала распределяем серии с редкими классами, затем выравниваем размеры фолдов
    for label in counts.sum().sort_values().index:
        for group, count in counts[label].sort_values(ascending=False, kind="stable").items():
            if count == 0 or group in assignments:
                continue
            fold = min(range(5), key=lambda i: (totals[i, label], totals[i].sum()))
            assignments[group] = fold
            totals[fold] += counts.loc[group].to_numpy()

    return np.array([assignments[group] for group in series])


def get_datasets(data_dir: Path, fold: int, augment: bool = True, use_contrast: bool = False):
    train = ImageFolder(data_dir, transform=get_transforms(use_contrast, augment))
    val = ImageFolder(data_dir, transform=get_transforms(use_contrast))
    folds = get_folds(train)
    train_idx = np.flatnonzero(folds != fold)
    val_idx = np.flatnonzero(folds == fold)

    targets = np.array(train.targets)[train_idx]
    weights = compute_class_weight("balanced", classes=np.arange(len(train.classes)), y=targets)
    return Subset(train, train_idx), Subset(val, val_idx), torch.tensor(weights, dtype=torch.float32)
