"""Стекинг: бустинг поверх признаков и oof-скоров базовых моделей на public (5 фолдов по домену).

Порог для pred подбирается вложенно: для фолда k порог берётся по oof-скорам остальных фолдов,
так что F1 в отчёте честный. Итоговый порог для predict.py подбирается по всем oof.
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_dataset import public_folds


def best_threshold(y, s):
    qs = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 393)))
    f1s = [f1_score(y, s >= t) for t in qs]
    return float(qs[int(np.argmax(f1s))])


def make_model(kind, seed=0):
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))
    return HistGradientBoostingClassifier(max_iter=500, learning_rate=0.03, max_leaf_nodes=15,
                                          min_samples_leaf=30, l2_regularization=1.0, random_state=seed)


def to_logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def read_table(spec):
    """spec: "путь" или "имя=путь". Колонка score переименовывается в имя_score, pred выкидывается,
    у признаков LM добавляется префикс lm_."""
    name = None
    path = spec
    if "=" in spec:
        name, path = spec.split("=", 1)
    if path.endswith(".csv"):
        t = pd.read_csv(path, dtype={"id": str})
    else:
        t = pd.read_parquet(path)
    t = t.drop(columns=[c for c in t.columns if c == "pred"])
    t["id"] = t["id"].astype(str)
    if "score" in t.columns:
        t = t.rename(columns={"score": (name or "model") + "_score"})
    if name == "lm":
        t = t.rename(columns={c: "lm_" + c for c in t.columns if c != "id"})
    return t


def load_table(public, folds, specs):
    X = public[["id", "label", "generator"]].merge(folds, on="id")
    for spec in specs:
        X = X.merge(read_table(spec), on="id", how="left")
    return X


def run_cv(X, cols, kind, seeds=(0, 1, 2)):
    y = X.label.values
    oof = np.zeros(len(X))
    for seed in seeds:
        for k in sorted(X.fold.unique()):
            tr = X.fold.values != k
            X_tr = X.loc[tr, cols]
            X_te = X.loc[~tr, cols]
            # логрегрессия не умеет в пропуски, бустинг умеет сам
            if kind == "lr":
                X_tr = X_tr.fillna(0)
                X_te = X_te.fillna(0)
            model = make_model(kind, seed)
            model.fit(X_tr, y[tr])
            oof[~tr] += model.predict_proba(X_te)[:, 1] / len(seeds)
    score = to_logit(oof)
    pred = np.zeros(len(X), dtype=int)
    for k in sorted(X.fold.unique()):
        te = X.fold.values == k
        thr = best_threshold(y[~te], score[~te])
        pred[te] = (score[te] >= thr).astype(int)
    return score, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", default="data/task/public.parquet")
    ap.add_argument("--features", nargs="+", required=True)
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--kind", default="gbm", choices=["gbm", "lr"])
    ap.add_argument("--out", required=True, help="oof csv для evaluate.py")
    ap.add_argument("--save_model", default="")
    args = ap.parse_args()

    public = pd.read_parquet(args.public)
    folds = public_folds(public)
    X = load_table(public, folds, args.features)
    cols = []
    for c in X.columns:
        if c in ["id", "label", "generator", "fold"] or c in args.drop:
            continue
        cols.append(c)
    print("n features", len(cols))

    score, pred = run_cv(X, cols, args.kind)
    pd.DataFrame({"id": X.id, "score": score, "pred": pred}).to_csv(args.out, index=False)

    if args.save_model:
        y = X.label.values
        X_all = X[cols]
        if args.kind == "lr":
            X_all = X_all.fillna(0)
        models = []
        for seed in (0, 1, 2):
            model = make_model(args.kind, seed)
            model.fit(X_all, y)
            models.append(model)
        thr = best_threshold(y, score)
        with open(args.save_model, "wb") as f:
            pickle.dump({"models": models, "cols": cols, "kind": args.kind, "threshold": thr}, f)
        print(json.dumps({"threshold": thr}))


if __name__ == "__main__":
    main()
