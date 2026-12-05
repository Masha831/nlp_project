"""Сравнение методов по одному протоколу.

Все обучаемые методы учатся на corpus split=train (только fineweb-пары), пороги и стекинг подбираются
на split=val, оценка на split=test (in-domain) и на public.parquet (внешний тест, в обучении не участвует).
Метрики считаются функцией evaluate() из официального evaluate.py.

На выходе: results/research/scores_all.parquet (скоры всех методов на всех текстах),
results/research/metrics.csv и thresholds.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import evaluate  # noqa: E402
from lm_features import FEATURE_NAMES  # noqa: E402

TFIDF_MAX_CHARS = 10000


def best_threshold(y, s):
    qs = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 393)))
    f1s = [f1_score(y, s >= t) for t in qs]
    return float(qs[int(np.argmax(f1s))])


def gbm(seed=0):
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=seed)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus.parquet")
    ap.add_argument("--all_texts", default="data/all_texts.parquet")
    ap.add_argument("--public", default="data/task/public.parquet")
    ap.add_argument("--handcrafted", default="results/feat_handcrafted_all.parquet")
    ap.add_argument("--lm", default="results/lmfeat_all.parquet")
    ap.add_argument("--encoder", default="results/encoder_split_all.csv")
    ap.add_argument("--emb", default="results/emb_e5base_all.parquet")
    ap.add_argument("--judge", default="results/judge_all.parquet")
    ap.add_argument("--out_dir", default="results/research")
    ap.add_argument("--n_boot", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    texts = pd.read_parquet(args.all_texts)
    corpus = pd.read_parquet(args.corpus)
    fw = corpus[corpus.origin == "fineweb"]
    # обучаемся и подбираем пороги на подвыборке с выровненной длиной, тест берём весь
    tr = fw[(fw.split == "train") & fw.length_matched]
    va = fw[(fw.split == "val") & fw.length_matched]

    # все скоры считаем для всех текстов кроме train
    target = texts[texts.set != "corpus_train"][["id", "text", "set"]].reset_index(drop=True)
    scores = target[["id", "set"]].copy()

    hc = pd.read_parquet(args.handcrafted).set_index("id")
    hc_cols = list(hc.columns)

    print("tfidf", flush=True)
    tfidf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=300000,
                                          sublinear_tf=True, min_df=3),
                          LogisticRegression(C=4, max_iter=2000, class_weight="balanced"))
    tfidf.fit(tr.text.str[:TFIDF_MAX_CHARS], tr.label)
    scores["tfidf"] = tfidf.decision_function(target.text.str[:TFIDF_MAX_CHARS])

    print("handcrafted", flush=True)
    m = gbm().fit(hc.loc[tr.id], tr.label)
    scores["handcrafted"] = logit(m.predict_proba(hc.loc[target.id])[:, 1])

    if os.path.exists(args.lm):
        lm = pd.read_parquet(args.lm).set_index("id")[FEATURE_NAMES]
        # zero-shot варианты без обучения: у Binoculars меньше значение - больше похоже на LLM
        scores["binoculars_zeroshot"] = -lm.loc[target.id, "binoculars"].values
        scores["fastdetect_zeroshot"] = lm.loc[target.id, "fastdetect"].values
        scores["ppl_zeroshot"] = -lm.loc[target.id, "obs_logppl"].values
        m = gbm().fit(lm.loc[tr.id], tr.label)
        scores["lm_features"] = logit(m.predict_proba(lm.loc[target.id])[:, 1])
        both = hc.join(lm.add_prefix("lm_"))
        m = gbm().fit(both.loc[tr.id], tr.label)
        scores["features_all"] = logit(m.predict_proba(both.loc[target.id])[:, 1])

    if os.path.exists(args.emb):
        emb = pd.read_parquet(args.emb).set_index("id")
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
        lr.fit(emb.loc[tr.id], tr.label)
        scores["e5_frozen"] = lr.decision_function(emb.loc[target.id])

    if os.path.exists(args.encoder):
        enc = pd.read_csv(args.encoder, dtype={"id": str}).set_index("id").score
        scores["mdeberta"] = enc.reindex(target.id).values

    if os.path.exists(args.judge):
        jd = pd.read_parquet(args.judge).set_index("id").judge_score
        scores["llm_judge"] = jd.reindex(target.id).values

    # стекинг: учим на val (на нём базовые модели не учились), признаки - скоры методов + сырые признаки
    base = []
    for c in scores.columns:
        if c in ["id", "set", "llm_judge"] or c.endswith("zeroshot"):
            continue
        base.append(c)
    S = scores.set_index("id")
    stack_X = S[base].join(hc)
    if os.path.exists(args.lm):
        stack_X = stack_X.join(lm.add_prefix("lm_"))
    stack_models = []
    for seed in range(3):
        stack_models.append(gbm(seed).fit(stack_X.loc[va.id], va.label))
    p = np.mean([mm.predict_proba(stack_X)[:, 1] for mm in stack_models], axis=0)
    scores["stack"] = logit(p)
    # для честной оценки стекинга на самом val нужен cv, здесь val используется только для обучения стека

    scores.to_parquet(os.path.join(args.out_dir, "scores_all.parquet"), index=False)

    methods = [c for c in scores.columns if c not in ["id", "set"]]
    S = scores.set_index("id")
    thresholds = {}
    for meth in methods:
        if meth == "stack":
            # у стека порог по val подбирать нельзя (он на нём учился), берём 0 (вероятность 0.5)
            thresholds[meth] = 0.0
        else:
            thresholds[meth] = best_threshold(va.label.values, S.loc[va.id, meth].fillna(-99).values)
    with open(os.path.join(args.out_dir, "thresholds.json"), "w") as f:
        json.dump(thresholds, f, indent=1)

    te = fw[fw.split == "test"][["id", "label", "generator", "lang", "length", "gen_type"]]
    public = pd.read_parquet(args.public)
    rows = []
    for test_name, labels in [("corpus_test", te), ("public", public)]:
        for meth in methods:
            s = S.loc[labels.id, meth].values
            if np.isnan(s).all():
                continue
            s = np.nan_to_num(s, nan=np.nanmedian(s))
            preds = pd.DataFrame({"id": labels.id.values, "score": s, "pred": (s >= thresholds[meth]).astype(int)})
            res = evaluate(labels, preds, n_boot=args.n_boot)
            row = {"test": test_name, "method": meth}
            for k in ["pr_auc", "roc_auc", "tpr_at_fpr_1pct", "f1", "fpr", "tpr", "worst_generator_roc_auc"]:
                row[k] = round(res[k], 4)
            if "pr_auc_ci95" in res:
                row["pr_auc_ci95"] = "%.3f-%.3f" % tuple(res["pr_auc_ci95"])
            for lang in ["en", "ru"]:
                if lang in res["by_lang"]:
                    row["roc_auc_" + lang] = round(res["by_lang"][lang]["roc_auc"], 4)
            if "<1k" in res["by_length"]:
                row["roc_auc_short"] = round(res["by_length"]["<1k"]["roc_auc"], 4)
            rows.append(row)
            with open(os.path.join(args.out_dir, "eval_%s_%s.json" % (test_name, meth)), "w") as f:
                json.dump(res, f, indent=1, ensure_ascii=False)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(args.out_dir, "metrics.csv"), index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
