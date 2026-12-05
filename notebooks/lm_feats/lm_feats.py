import glob
import subprocess
import sys
import time

CODE = glob.glob("/kaggle/input/**/lm_features.py", recursive=True)[0].rsplit("/", 1)[0]
PAIRS = [
    ("qwen1.5b", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"),
    ("qwen3b", "Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct"),
]
for name, obs, perf in PAIRS:
    t = time.time()
    subprocess.run([sys.executable, CODE + "/lm_features.py", "--input", CODE + "/public.parquet",
                    "--output", "/kaggle/working/lmfeat_%s_public.parquet" % name,
                    "--observer", obs, "--performer", perf, "--max_tokens", "512", "--n_windows", "2",
                    "--batch_size", "4"], check=True)
    print("=== done", name, "min", round((time.time() - t) / 60, 1), flush=True)
