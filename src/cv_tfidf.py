"""Бейзлайн из задания (char TF-IDF + LR), но оценка через кросс-валидацию по доменам,
чтобы получить предсказания на всю публичную выборку без утечки."""
import argparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

MAX_CHARS = 10000


def make_model(variant="char24"):
    if variant == "word12":
        vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=400000, sublinear_tf=True,
                              min_df=2, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    elif variant == "char35":
        vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=500000, sublinear_tf=True, min_df=3)
    else:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=300000, sublinear_tf=True,
                              min_df=3)
    return make_pipeline(vec, LogisticRegression(C=4, max_iter=2000, class_weight="balanced"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/task/public.parquet")
    ap.add_argument("--out", default="results/oof_tfidf_public.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--corpus", default="", help="добавить в обучение корпус (pubgen по фолдам и/или fineweb)")
    ap.add_argument("--use", default="pubgen,fineweb")
    ap.add_argument("--variant", default="char24")
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    domains = df.url.str.extract(r"https?://(?:www\.)?([^/]+)")[0].fillna("none").values
    texts = df.text.str[:MAX_CHARS]
    y = df.label.values

    extra = None
    if args.corpus:
        extra = pd.read_parquet(args.corpus)
        parts = []
        if "pubgen" in args.use:
            parts.append(extra[extra.origin == "public"])
        if "fineweb" in args.use:
            parts.append(extra[extra.origin == "fineweb"])
        extra = pd.concat(parts)

    oof = np.zeros(len(df))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    for fold, (tr, te) in enumerate(cv.split(texts, y, domains)):
        model = make_model(args.variant)
        X_tr = texts.iloc[tr]
        y_tr = y[tr]
        if extra is not None:
            # pubgen-тексты из тестового фолда в обучение не берём, иначе утечка через исходный документ
            ex = extra[(extra.origin == "fineweb") | (extra.fold != fold)]
            X_tr = pd.concat([X_tr, ex.text.str[:MAX_CHARS]])
            y_tr = np.concatenate([y_tr, ex.label.values])
        model.fit(X_tr, y_tr)
        oof[te] = model.decision_function(texts.iloc[te])
        print("fold", fold, "done")

    # порог 0 у логрега с class_weight=balanced, отдельно не подбираем
    pd.DataFrame({"id": df.id, "score": oof, "pred": (oof >= 0).astype(int)}).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
