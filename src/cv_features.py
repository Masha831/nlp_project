"""Кросс-валидация градиентного бустинга на готовых признаках по фолдам public.
Пишет oof-предсказания в формате id,score,pred для evaluate.py."""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_dataset import public_folds


def best_threshold(y, s):
    qs = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    f1s = [f1_score(y, s >= t) for t in qs]
    return float(qs[int(np.argmax(f1s))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", required=True)
    ap.add_argument("--public", default="data/task/public.parquet")
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", choices=["gbm", "lr"], default="gbm", help="lr - для эмбеддингов")
    args = ap.parse_args()

    public = pd.read_parquet(args.public)
    folds = public_folds(public)
    X = public[["id", "label"]].merge(folds, on="id")
    for path in args.features:
        X = X.merge(pd.read_parquet(path), on="id", how="left")
    cols = [c for c in X.columns if c not in ["id", "label", "fold"] + args.drop]
    y = X.label.values

    oof = np.zeros(len(X))
    pred = np.zeros(len(X), dtype=int)
    for k in sorted(X.fold.unique()):
        tr = X.fold.values != k
        te = ~tr
        if args.model == "lr":
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
        else:
            model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=31,
                                                   l2_regularization=1.0, random_state=0)
        model.fit(X.loc[tr, cols], y[tr])
        oof[te] = model.predict_proba(X.loc[te, cols])[:, 1]
        # на train-части модель переобучена, порог по ней подбирать нельзя, берём 0.5
        pred[te] = (oof[te] >= 0.5).astype(int)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    score = np.log(np.clip(oof, 1e-6, 1 - 1e-6) / np.clip(1 - oof, 1e-6, 1))
    pd.DataFrame({"id": X.id, "score": score, "pred": pred}).to_csv(args.out, index=False)
    print("features:", len(cols))


if __name__ == "__main__":
    main()
