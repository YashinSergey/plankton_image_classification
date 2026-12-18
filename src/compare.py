from itertools import combinations

import pandas as pd
from sklearn.metrics import f1_score

from .experiments import MODELS, RESULTS
from .training import evaluate

PARAMS = ["model", "strategy", "batch", "augment", "contrast"]
CLASSES = ["Leegaardiella_ovalis", "Mesodinium_sp", "amoeba"]


def metrics(predictions):
    report = evaluate(predictions, CLASSES)
    predicted = predictions[CLASSES].idxmax(axis=1)
    correct = predictions["label"] == predicted
    scores = []
    for _, fold in predictions.groupby("fold"):
        scores.append(f1_score(fold["label"], predicted.loc[fold.index], average="macro"))

    return {
        "macro_f1": report.loc["macro avg", "f1-score"],
        "fold_mean": pd.Series(scores).mean(),
        "fold_std": pd.Series(scores).std(),
        "accuracy": correct.mean(),
        "errors": (~correct).sum(),
        **{f"f1_{label}": report.loc[label, "f1-score"] for label in CLASSES},
    }


def compare(predictions):
    groups = predictions.groupby(PARAMS, sort=False)
    rows = []
    for params, frame in groups:
        rows.append({**dict(zip(PARAMS, params)), **metrics(frame)})
    summary = pd.DataFrame(rows).sort_values("macro_f1", ascending=False, kind="stable")

    best = {}
    for _, row in summary.drop_duplicates("model").iterrows():
        frame = groups.get_group(tuple(row[PARAMS]))
        best[row.model] = frame.set_index(["path", "label", "fold"])[CLASSES]

    variants = []
    for size in range(1, len(MODELS) + 1):
        for names in combinations(MODELS, size):
            # Индекс связывает вероятности одного снимка даже при разном порядке строк
            probs = sum(best[name] for name in names) / size
            variants.append({"models": " + ".join(names), **metrics(probs.reset_index())})

    return summary, pd.DataFrame(variants).sort_values("macro_f1", ascending=False, kind="stable")


if __name__ == "__main__":
    summary, variants = compare(pd.read_csv(RESULTS / "predictions.csv"))
    summary.to_csv(RESULTS / "experiments.csv", index=False, float_format="%.6f")
    variants.to_csv(RESULTS / "ensembles.csv", index=False, float_format="%.6f")
