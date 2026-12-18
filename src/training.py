from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch import nn
from torch.utils.data import DataLoader

from .dataset import get_datasets
from .models import build_model, set_train_mode


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train_epoch(model, loader, optimizer, criterion, device):
    set_train_mode(model)
    total_loss = torch.zeros((), device=device)
    for images, labels in loader:
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images.to(device)), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.detach() * criterion.weight[labels].sum()

    return total_loss.item() / len(loader.dataset)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    probabilities = []
    for images, _ in loader:
        probabilities.append(model(images.to(device)).softmax(dim=1).cpu())
    return torch.cat(probabilities).numpy()


def evaluate(predictions, classes):
    actual = predictions["label"]
    predicted = predictions[classes].idxmax(axis=1)
    report = classification_report(actual, predicted, labels=classes, output_dict=True, zero_division=0)
    return pd.DataFrame(report).T.loc[classes + ["macro avg"]]


def train_fold(
    data_dir: Path,
    name: str,
    strategy: str,
    fold: int,
    batch_size: int = 16,
    epochs: int = 15,
    patience: int = 4,
    augment: bool = True,
    use_contrast: bool = False,
    seed: int = 42,
):
    torch.manual_seed(seed)
    device = get_device()
    train, val, weights = get_datasets(data_dir, fold, augment, use_contrast)
    classes = train.dataset.classes
    model, head = build_model(name, strategy, len(classes))
    model.to(device)

    groups = [{"params": head.parameters(), "lr": 1e-3}]
    backbone = [p for p in model.parameters() if p.requires_grad and p is not head.weight and p is not head.bias]
    if backbone:
        groups.append({"params": backbone, "lr": 1e-4})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val, batch_size=batch_size)
    paths = [val.dataset.samples[i][0] for i in val.indices]
    labels = [val.dataset.targets[i] for i in val.indices]

    torch.manual_seed(seed)
    history = []
    best_score = -1
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, criterion, device)
        probabilities = predict(model, val_loader, device)
        predicted = probabilities.argmax(axis=1)
        score = f1_score(labels, predicted, average="macro", zero_division=0)
        history.append({
            "epoch": epoch,
            "train_loss": loss,
            "macro_f1": score,
            "accuracy": accuracy_score(labels, predicted),
        })

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_probabilities = probabilities
        elif epoch - best_epoch >= patience:
            break

    predictions = pd.DataFrame(best_probabilities, columns=classes)
    predictions["path"] = [str(Path(path).relative_to(data_dir)) for path in paths]
    predictions["label"] = [classes[i] for i in labels]
    predictions["fold"] = fold
    predictions["epoch"] = best_epoch
    return pd.DataFrame(history), predictions
