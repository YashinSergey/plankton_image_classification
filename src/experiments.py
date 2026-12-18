from itertools import product
from pathlib import Path
from time import monotonic

import pandas as pd

from .training import get_device, train_fold

MODELS = ["resnet18", "densenet121", "mobilenet_v3_small"]
STRATEGIES = ["head", "partial", "full"]
RESULTS = Path("results")
CACHE = RESULTS / "folds"


def configurations():
    for model, strategy in product(MODELS, STRATEGIES):
        yield model, strategy, 16, True, False

    for batch, augment, contrast in [(8, True, False), (32, True, False), (16, False, False), (16, True, True)]:
        yield "resnet18", "partial", batch, augment, contrast


def run():
    CACHE.mkdir(parents=True, exist_ok=True)
    print(get_device(), flush=True)
    histories = []
    predictions = []
    for model, strategy, batch, augment, contrast in configurations():
        key = f"{model}_{strategy}_{batch}_{int(augment)}_{int(contrast)}"
        for fold in range(5):
            history_path = CACHE / f"{key}_{fold}_history.csv"
            pred_path = CACHE / f"{key}_{fold}_predictions.csv"
            if not pred_path.exists():
                start = monotonic()
                history, pred = train_fold(
                    Path("data"), model, strategy, fold, batch_size=batch,
                    augment=augment, use_contrast=contrast,
                )
                history["fold"] = fold
                history.to_csv(history_path, index=False)
                temp = pred_path.with_suffix(".tmp")
                pred.to_csv(temp, index=False)
                temp.replace(pred_path)
                print(key, fold, len(history), round(history.macro_f1.max(), 4),
                      round(monotonic() - start), flush=True)

            params = dict(model=model, strategy=strategy, batch=batch, augment=augment, contrast=contrast)
            histories.append(pd.read_csv(history_path).assign(**params))
            predictions.append(pd.read_csv(pred_path).assign(**params))

    pd.concat(histories).to_csv(RESULTS / "history.csv", index=False)
    pd.concat(predictions).to_csv(RESULTS / "predictions.csv", index=False)


if __name__ == "__main__":
    run()
