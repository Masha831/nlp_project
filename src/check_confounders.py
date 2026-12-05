"""Проверка конфаундеров: насколько класс угадывается без содержания текста,
только по длине, разметке и языку."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from meta_features import add_lang_dummies, meta_features

FEATURE_SETS = {
    "length": ["log_len", "log_words"],
    "markup": ["n_lines_log", "empty_line_frac", "md_header_frac", "list_frac", "bold_per_1k",
               "table_frac", "link_per_1k", "mean_line_len"],
    "lang": ["lang_en", "lang_ru", "lang_other"],
    "char_stats": ["digit_frac", "upper_frac", "punct_frac"],
}


def cv_scores(X, y, groups, seed=0):
    oof = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, groups):
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
        model.fit(X.iloc[tr], y[tr])
        oof[te] = model.predict_proba(X.iloc[te])[:, 1]
    return roc_auc_score(y, oof), average_precision_score(y, oof)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/task/public.parquet")
    ap.add_argument("--group_col", default="domain")
    ap.add_argument("--out", default="results/confounders_public.json")
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    if "domain" not in df and "url" in df:
        df["domain"] = df.url.str.extract(r"https?://(?:www\.)?([^/]+)")[0].fillna("none")
    texts = df.text.tolist()
    X = add_lang_dummies(meta_features(texts), texts)
    y = df.label.values
    groups = df[args.group_col].values

    res = {"n": len(df), "llm_share": float(y.mean())}
    for name, cols in FEATURE_SETS.items():
        auc, ap_ = cv_scores(X[cols], y, groups)
        res[name] = {"roc_auc": round(auc, 4), "pr_auc": round(ap_, 4)}
    auc, ap_ = cv_scores(X, y, groups)
    res["all_meta"] = {"roc_auc": round(auc, 4), "pr_auc": round(ap_, 4)}

    # средние значения признаков по классам, чтобы было видно, в чем разница
    means = X.groupby(y).mean().T
    means.columns = ["human", "llm"]
    res["means"] = means.round(4).to_dict(orient="index")

    print(json.dumps({k: v for k, v in res.items() if k != "means"}, indent=1))
    print(means.round(3).to_string())
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
