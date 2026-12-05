import glob
import os
import subprocess
import sys
import time

INPUT = glob.glob("/kaggle/input/**/gen_vllm.py", recursive=True)[0].rsplit("/", 1)[0]
GENERATORS = sys.argv[1:] or [
    "Phi-4-mini-instruct",
    "Qwen2.5-7B-Instruct",
    "YandexGPT-5-Lite-8B-instruct",
    "Mistral-Nemo-Instruct-2407",
]

t = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "nvidia-cutlass-dsl"], check=True)
print("install sec", round(time.time() - t), flush=True)

for gen in GENERATORS:
    t = time.time()
    out = "/kaggle/working/out_%s.jsonl" % gen
    res = subprocess.run([sys.executable, INPUT + "/gen_vllm.py", "--jobs", INPUT + "/jobs.parquet",
                          "--generator", gen, "--out", out])
    n = 0
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            n = len(f.readlines())
    print("=== finished", gen, "code", res.returncode, "rows", n, "min", round((time.time() - t) / 60, 1), flush=True)
