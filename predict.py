"""Разметка: python predict.py --input input.jsonl --output predictions.csv

Пайплайн: стилометрия + char TF-IDF + признаки на паре Qwen2.5 (Binoculars и др.) + дообученный mdeberta,
сверху стекинг (градиентный бустинг). Веса лежат в папке models/ (см. README).
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from lm_features import FEATURE_NAMES, compute, load_models  # noqa: E402
from style_features import all_handcrafted  # noqa: E402

TFIDF_MAX_CHARS = 10000


def set_determinism(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False


def encoder_scores(texts, model_dir, max_len, device):
    from train_encoder import predict
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    return predict(model, tok, texts, max_len, 32, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--models", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
    ap.add_argument("--save_features", default="", help="сохранить промежуточные признаки (для отладки)")
    args = ap.parse_args()
    set_determinism()
    t0 = time.time()

    with open(os.path.join(args.models, "config.json")) as f:
        cfg = json.load(f)

    df = pd.read_json(args.input, lines=True, dtype={"id": str})
    df["id"] = df["id"].astype(str)
    texts = df.text.fillna("").astype(str).tolist()
    print("docs", len(texts), flush=True)

    feats = all_handcrafted(texts)
    print("handcrafted", round(time.time() - t0), "s", flush=True)

    with open(os.path.join(args.models, "tfidf.pkl"), "rb") as f:
        tfidf = pickle.load(f)
    feats["tfidf_score"] = tfidf.decision_function([t[:TFIDF_MAX_CHARS] for t in texts])

    n_gpu = torch.cuda.device_count()
    dev0 = "cuda:0" if n_gpu else "cpu"
    dev1 = "cuda:1" if n_gpu > 1 else dev0

    if cfg.get("use_lm", True):
        tok, obs, perf = load_models(cfg["lm_observer"], cfg["lm_performer"], dev0, dev1)
        lm = compute(texts, tok, obs, perf, cfg["lm_max_tokens"], cfg["lm_windows"], cfg.get("lm_batch_size", 4))
        for c in FEATURE_NAMES:
            feats["lm_" + c] = lm[c].values
        del obs, perf
        if n_gpu:
            torch.cuda.empty_cache()
        print("lm features", round(time.time() - t0), "s", flush=True)

    if cfg.get("use_encoder", True):
        feats["encoder_score"] = encoder_scores(texts, os.path.join(args.models, "encoder"),
                                                cfg["encoder_max_len"], dev0)
        print("encoder", round(time.time() - t0), "s", flush=True)

    with open(os.path.join(args.models, "stack.pkl"), "rb") as f:
        stack = pickle.load(f)
    X = feats[stack["cols"]]
    if stack["kind"] == "lr":
        X = X.fillna(0)
    prob = np.mean([m.predict_proba(X)[:, 1] for m in stack["models"]], axis=0)
    prob = np.clip(prob, 1e-6, 1 - 1e-6)
    score = np.log(prob / (1 - prob))
    score = np.nan_to_num(score, nan=0.0, posinf=20.0, neginf=-20.0)
    pred = (score >= stack["threshold"]).astype(int)

    out = pd.DataFrame({"id": df.id, "score": np.round(score, 6), "pred": pred})
    out.to_csv(args.output, index=False)
    if args.save_features:
        feats.insert(0, "id", df.id.values)
        feats.to_parquet(args.save_features, index=False)
    print("done", len(out), "rows,", round(time.time() - t0), "s total, llm share", round(pred.mean(), 3))


if __name__ == "__main__":
    main()
