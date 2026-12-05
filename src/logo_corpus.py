"""Leave-one-generator-out на нашем корпусе.

Для генератора g (или целого семейства, например обе модели GigaChat) учимся на train без его текстов,
тестируем на corpus_test: все человеческие тексты + тексты g. Считаем ROC-AUC и TPR@FPR1%, как в
метрике задания для незнакомых генераторов. Скоры энкодера для LOGO считались на kaggle
(notebooks/encoder, файлы encoder_logo_<g>.csv), здесь они просто подклеиваются.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline

from lm_features import FEATURE_NAMES

GROUPS = {
    "GigaChat (оба)": ["GigaChat-2", "GigaChat-2-Max"],
}


def tpr_at(y, s, fpr_max=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= fpr_max].max())


def gbm():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=0)


def fit_score(method, tr, te, hc, lm):
    if method == "tfidf":
        m = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=300000,
                                          sublinear_tf=True, min_df=3),
                          LogisticRegression(C=4, max_iter=2000, class_weight="balanced"))
        m.fit(tr.text.str[:10000], tr.label)
        return m.decision_function(te.text.str[:10000])
    if method == "handcrafted":
        X = hc
    elif method == "lm_features":
        X = lm
    else:
        X = hc.join(lm.add_prefix("lm_"))
    m = gbm().fit(X.loc[tr.id], tr.label)
    return m.predict_proba(X.loc[te.id])[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus.parquet")
    ap.add_argument("--handcrafted", default="results/feat_handcrafted_all.parquet")
    ap.add_argument("--lm", default="results/lmfeat_all.parquet")
    ap.add_argument("--encoder_logo_dir", default="results/encoder_logo")
    ap.add_argument("--methods", nargs="+", default=["tfidf", "handcrafted", "lm_features", "features_all"])
    ap.add_argument("--out", default="results/logo_corpus.json")
    args = ap.parse_args()

    corpus = pd.read_parquet(args.corpus)
    fw = corpus[corpus.origin == "fineweb"]
    train = fw[(fw.split == "train") & fw.length_matched]
    test = fw[fw.split == "test"]
    hc = pd.read_parquet(args.handcrafted).set_index("id")
    lm = pd.read_parquet(args.lm).set_index("id")[FEATURE_NAMES]

    holdouts = {g: [g] for g in sorted(fw.generator.unique()) if g != "human"}
    holdouts.update(GROUPS)

    rows = []
    for name, gens in holdouts.items():
        tr = train[~train.generator.isin(gens)]
        te = test[(test.label == 0) | test.generator.isin(gens)]
        for method in args.methods:
            s = fit_score(method, tr, te, hc, lm)
            rows.append({"holdout": name, "method": method, "n_llm": int(te.label.sum()),
                         "roc_auc": round(roc_auc_score(te.label, s), 4),
                         "tpr_at_fpr_1pct": round(tpr_at(te.label.values, s), 4)})
            print(rows[-1], flush=True)
        # для сравнения: та же модель, но генератор g в обучении был (обычный режим)
        for method in args.methods:
            s = fit_score(method, train, te, hc, lm)
            rows.append({"holdout": name, "method": method + " (seen)", "n_llm": int(te.label.sum()),
                         "roc_auc": round(roc_auc_score(te.label, s), 4),
                         "tpr_at_fpr_1pct": round(tpr_at(te.label.values, s), 4)})

    for path in sorted(glob.glob(os.path.join(args.encoder_logo_dir, "encoder_logo_*.csv"))):
        g = os.path.basename(path)[len("encoder_logo_"):-4]
        enc = pd.read_csv(path, dtype={"id": str}).set_index("id").score
        te = test[(test.label == 0) | (test.generator == g)]
        s = enc.loc[te.id].values
        rows.append({"holdout": g, "method": "mdeberta", "n_llm": int(te.label.sum()),
                     "roc_auc": round(roc_auc_score(te.label, s), 4),
                     "tpr_at_fpr_1pct": round(tpr_at(te.label.values, s), 4)})

    table = pd.DataFrame(rows)
    table.to_csv(args.out.replace(".json", ".csv"), index=False)
    pivot = table.pivot(index="holdout", columns="method", values="tpr_at_fpr_1pct")
    print(pivot.to_string())
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
