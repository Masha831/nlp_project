"""Сводная таблица метрик всех методов на public.parquet через evaluate() из evaluate.py.

Два протокола:
- cv: метод обучается на public, 5 фолдов StratifiedGroupKFold по домену, предсказания out-of-fold;
- transfer: метод обучен только на нашем корпусе (results/research), public в обучении не участвует.
Zero-shot методы ничего не обучают, у них только порог (подобран на val корпуса).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import evaluate  # noqa: E402

CV_FILES = [
    ("TF-IDF char 2-4 + LR (бейзлайн)", "results/oof_tfidf_public.csv"),
    ("стилометрия + мета, бустинг", "results/oof_handcrafted_public.csv"),
    ("LM-признаки Qwen2.5-1.5B, бустинг", "results/oof_lm_public.csv"),
    ("e5-base замороженный + LR", "results/oof_e5_public.csv"),
    ("mdeberta-v3 (учится на public)", "results/oof_encoder_pub_public.csv"),
    ("mdeberta-v3 (public + корпус)", "results/oof_encoder_all_public.csv"),
    ("стек: стилометрия + TF-IDF", "results/oof_stack_cpu.csv"),
    ("стек: + LM-признаки", "results/oof_stack_hc_tfidf_lm.csv"),
    ("стек: + LM + mdeberta (сабмит)", "results/oof_stack_final.csv"),
]
ZERO_SHOT = [
    ("Binoculars (zero-shot)", "binoculars_zeroshot"),
    ("Fast-DetectGPT (zero-shot)", "fastdetect_zeroshot"),
    ("перплексия (zero-shot)", "ppl_zeroshot"),
    ("LLM-судья Qwen2.5-7B (zero-shot)", "llm_judge"),
]
TRANSFER = ["tfidf", "handcrafted", "features_all", "e5_frozen", "mdeberta", "stack"]
KEYS = ["pr_auc", "roc_auc", "tpr_at_fpr_1pct", "f1", "fpr", "worst_generator_roc_auc"]


def row(name, protocol, labels, preds, n_boot):
    res = evaluate(labels, preds, n_boot=n_boot)
    r = {"method": name, "protocol": protocol}
    for k in KEYS:
        r[k] = round(res[k], 3)
    if "pr_auc_ci95" in res:
        r["pr_auc_ci95"] = "%.3f-%.3f" % tuple(res["pr_auc_ci95"])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", default="data/task/public.parquet")
    ap.add_argument("--research_dir", default="results/research")
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--out", default="results/public_table.csv")
    args = ap.parse_args()

    labels = pd.read_parquet(args.public)
    rows = []
    for name, path in CV_FILES:
        preds = pd.read_csv(path, dtype={"id": str})
        rows.append(row(name, "cv", labels, preds, args.n_boot))
        print(rows[-1], flush=True)

    S = pd.read_parquet(os.path.join(args.research_dir, "scores_all.parquet")).set_index("id")
    with open(os.path.join(args.research_dir, "thresholds.json")) as f:
        thr = json.load(f)
    for name, col in ZERO_SHOT:
        s = S.loc[labels.id, col].values
        preds = pd.DataFrame({"id": labels.id.values, "score": s, "pred": (s >= thr[col]).astype(int)})
        rows.append(row(name, "zero-shot", labels, preds, args.n_boot))
        print(rows[-1], flush=True)
    for col in TRANSFER:
        s = np.nan_to_num(S.loc[labels.id, col].values)
        preds = pd.DataFrame({"id": labels.id.values, "score": s, "pred": (s >= thr[col]).astype(int)})
        rows.append(row(col, "transfer", labels, preds, args.n_boot))
        print(rows[-1], flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
