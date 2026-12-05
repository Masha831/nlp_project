import glob
import os
import subprocess
import sys
import time

import pandas as pd

CODE = glob.glob("/kaggle/input/**/train_encoder.py", recursive=True)[0].rsplit("/", 1)[0]
DATA = glob.glob("/kaggle/input/**/corpus.parquet", recursive=True)[0].rsplit("/", 1)[0]
W = "/kaggle/working/"

runs = [["--mode", "split", "--all_texts", DATA + "/all_texts.parquet", "--save_model", "--out_dir", W + "split"]]
for k in range(5):
    runs.append(["--mode", "fold", "--fold", str(k), "--public_only", "--out_dir", W + "folds"])
for k in range(5):
    runs.append(["--mode", "fold", "--fold", str(k), "--out_dir", W + "folds"])
runs.append(["--mode", "full", "--public_only", "--save_model", "--out_dir", W + "full_pub"])
runs.append(["--mode", "full", "--save_model", "--out_dir", W + "full_all"])
gens = pd.read_parquet(DATA + "/corpus.parquet", columns=["generator"]).generator.unique()
for g in sorted(gens):
    if g != "human":
        runs.append(["--mode", "split", "--exclude_generator", g, "--epochs", "1", "--out_dir", W + "logo"])

t = time.time()
queue = list(runs)
running = {}
while queue or running:
    for gpu in range(2):
        if gpu not in running and queue:
            args = queue.pop(0)
            cmd = [sys.executable, CODE + "/train_encoder.py", "--corpus", DATA + "/corpus.parquet",
                   "--public", CODE + "/public.parquet", "--device", "cuda:0"] + args
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            running[gpu] = (subprocess.Popen(cmd, env=env), args)
            print("start gpu", gpu, args, flush=True)
    for gpu in list(running):
        p, args = running[gpu]
        if p.poll() is not None:
            print("=== finished", args, "code", p.returncode, "min", round((time.time() - t) / 60, 1), flush=True)
            del running[gpu]
            # если не влезло в память, пробуем ещё раз с меньшим батчем
            if p.returncode != 0 and "--batch_size" not in args:
                queue.insert(0, args + ["--batch_size", "4"])
    time.sleep(10)
print("=== all done min", round((time.time() - t) / 60, 1), flush=True)
