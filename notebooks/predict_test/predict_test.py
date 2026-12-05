"""Проверка финального predict.py на GPU: время на 3000 документах, детерминированность,
и скоры сабмит-модели на наборах для проверок устойчивости."""
import glob
import os
import shutil
import subprocess
import sys
import time

import pandas as pd

W = "/kaggle/working/"
CODE = glob.glob("/kaggle/input/**/predict.py", recursive=True)[0].rsplit("/", 1)[0]
MODELS = glob.glob("/kaggle/input/**/stack.pkl", recursive=True)[0].rsplit("/", 1)[0]
# энкодер берём из выхода ядра обучения, чтобы не заливать гигабайт заново
ENCODER = glob.glob("/kaggle/input/**/full_all/encoder", recursive=True)[0]
TEXTS = glob.glob("/kaggle/input/**/all_texts.parquet", recursive=True)[0]

# pickle-модели сохранены этой версией sklearn
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn==1.9.1"], check=True)

shutil.copytree(CODE, W + "repo", dirs_exist_ok=True)
shutil.copytree(MODELS, W + "repo/models", dirs_exist_ok=True)
shutil.copytree(ENCODER, W + "repo/models/encoder", dirs_exist_ok=True)
os.chdir(W + "repo")

texts = pd.read_parquet(TEXTS)
pub = texts[texts.set == "public"].sample(3000, random_state=0)
pub[["id", "text"]].to_json(W + "pub3000.jsonl", orient="records", lines=True, force_ascii=False)
rob = texts[texts.set.isin(["robust", "nonweb", "hc3", "corpus_test"])]
rob[["id", "text"]].to_json(W + "robust_in.jsonl", orient="records", lines=True, force_ascii=False)


def run(inp, out):
    t = time.time()
    r = subprocess.run([sys.executable, "predict.py", "--input", inp, "--output", out])
    print("=== predict", inp, "code", r.returncode, "sec", round(time.time() - t), flush=True)


try:
    run("data/task/sample_input.jsonl", W + "sample_a.csv")
    run("data/task/sample_input.jsonl", W + "sample_b.csv")
    a = pd.read_csv(W + "sample_a.csv")
    b = pd.read_csv(W + "sample_b.csv")
    print("=== same pred:", (a.pred == b.pred).all(), "max score diff:", (a.score - b.score).abs().max(), flush=True)

    run(W + "pub3000.jsonl", W + "pred_pub3000.csv")
    run(W + "pub3000.jsonl", W + "pred_pub3000_b.csv")
    a = pd.read_csv(W + "pred_pub3000.csv")
    b = pd.read_csv(W + "pred_pub3000_b.csv")
    print("=== pub3000 same pred:", (a.pred == b.pred).all(), "n diff:", int((a.pred != b.pred).sum()),
          "max score diff:", (a.score - b.score).abs().max(), flush=True)
    run(W + "robust_in.jsonl", W + "pred_robust.csv")
finally:
    # чтобы в выходах ядра не лежала копия весов на гигабайт
    shutil.rmtree(W + "repo", ignore_errors=True)
print("=== all done", flush=True)
