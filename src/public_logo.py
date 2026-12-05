"""Leave-one-generator-out на public: имитация незнакомых генераторов закрытой выборки.

Для генератора g: обучаемся на train-фолдах public без LLM-текстов g (и, по желанию, на нашем корпусе),
тестируем на тестовом фолде (все human + LLM от g). Склеиваем по фолдам и считаем TPR@FPR1% и ROC-AUC
на подвыборке "все human + g", как в официальной метрике для незнакомых генераторов.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve

from build_dataset import public_folds
from cv_tfidf import MAX_CHARS, make_model


def tpr_at(y, s, fpr_max=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= fpr_max].max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", default="data/task/public.parquet")
    ap.add_argument("--corpus", default="")
    ap.add_argument("--use", default="pubgen,fineweb")
    ap.add_argument("--model", choices=["tfidf", "handcrafted"], default="tfidf")
    ap.add_argument("--handcrafted", default="results/feat_handcrafted_all.parquet")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pub = pd.read_parquet(args.public).merge(public_folds(pd.read_parquet(args.public)), on="id")
    extra = None
    if args.corpus:
        c = pd.read_parquet(args.corpus)
        parts = []
        if "pubgen" in args.use:
            parts.append(c[c.origin == "public"])
        if "fineweb" in args.use:
            parts.append(c[c.origin == "fineweb"])
        extra = pd.concat(parts)
    hc = pd.read_parquet(args.handcrafted).set_index("id") if args.model == "handcrafted" else None

    gens = [g for g in pub.generator.unique() if g != "human"]
    res = {}
    for g in gens:
        scores = {}
        for k in range(5):
            tr = pub[(pub.fold != k) & (pub.generator != g)]
            te = pub[(pub.fold == k) & pub.generator.isin(["human", g])]
            ids_tr = list(tr.id)
            y_tr = list(tr.label)
            texts_tr = list(tr.text.str[:MAX_CHARS])
            if extra is not None:
                ex = extra[(extra.origin == "fineweb") | (extra.fold != k)]
                ids_tr += list(ex.id)
                y_tr += list(ex.label)
                texts_tr += list(ex.text.str[:MAX_CHARS])
            if args.model == "tfidf":
                m = make_model().fit(texts_tr, y_tr)
                s = m.decision_function(te.text.str[:MAX_CHARS])
            else:
                m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
                m.fit(hc.loc[ids_tr], y_tr)
                s = m.predict_proba(hc.loc[te.id])[:, 1]
            for i, v in zip(te.id, s):
                scores[i] = v
        d = pub[pub.id.isin(scores)]
        s = d.id.map(scores).values
        res[g] = {"n_llm": int(d.label.sum()), "roc_auc": round(roc_auc_score(d.label, s), 4),
                  "tpr_at_fpr_1pct": round(tpr_at(d.label.values, s), 4)}
        print(g, res[g], flush=True)
    res["mean_tpr_at_fpr_1pct"] = round(float(np.mean([v["tpr_at_fpr_1pct"] for v in res.values()])), 4)
    print(res["mean_tpr_at_fpr_1pct"])
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
