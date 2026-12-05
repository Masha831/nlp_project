"""Признаки LM для всех текстов (две половины на двух GPU параллельно) и zero-shot судья."""
import glob
import os
import subprocess
import sys
import time

import pandas as pd

CODE = glob.glob("/kaggle/input/**/lm_features.py", recursive=True)[0].rsplit("/", 1)[0]
DATA = glob.glob("/kaggle/input/**/all_texts.parquet", recursive=True)[0].rsplit("/", 1)[0]
W = "/kaggle/working/"

texts = pd.read_parquet(DATA + "/all_texts.parquet")
print(texts.groupby("set").size(), flush=True)
half = len(texts) // 2
texts.iloc[:half].to_parquet(W + "part0.parquet", index=False)
texts.iloc[half:].to_parquet(W + "part1.parquet", index=False)

t = time.time()
procs = []
for k in range(2):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k))
    procs.append(subprocess.Popen([sys.executable, CODE + "/lm_features.py", "--input", W + "part%d.parquet" % k,
                                   "--output", W + "lm_part%d.parquet" % k, "--observer", "Qwen/Qwen2.5-1.5B",
                                   "--performer", "Qwen/Qwen2.5-1.5B-Instruct", "--max_tokens", "512",
                                   "--n_windows", "2", "--batch_size", "2"], env=env))
for p in procs:
    p.wait()
    print("lm proc exit", p.returncode, flush=True)
lm = pd.concat([pd.read_parquet(W + "lm_part%d.parquet" % k) for k in range(2)])
lm.to_parquet(W + "lmfeat_all.parquet", index=False)
print("=== lm done min", round((time.time() - t) / 60, 1), flush=True)

judge_sets = ["public", "corpus_test", "nonweb", "hc3", "robust"]
jt = texts[texts.set.isin(judge_sets)]
jt.to_parquet(W + "judge_in.parquet", index=False)
t = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "nvidia-cutlass-dsl"], check=True)
subprocess.run([sys.executable, CODE + "/llm_judge.py", "--input", W + "judge_in.parquet",
                "--output", W + "judge_all.parquet"], check=True)
print("=== judge done min", round((time.time() - t) / 60, 1), flush=True)
for f in ["part0.parquet", "part1.parquet", "judge_in.parquet"]:
    os.remove(W + f)
