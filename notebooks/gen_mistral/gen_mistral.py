import glob
import subprocess
import sys
import time

INPUT = glob.glob("/kaggle/input/**/gen_vllm.py", recursive=True)[0].rsplit("/", 1)[0]
GEN = "Ministral-8B-Instruct-2410"

t = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "nvidia-cutlass-dsl"], check=True)
print("install sec", round(time.time() - t), flush=True)

for jobs, out in [("jobs.parquet", "out_%s.jsonl" % GEN), ("robust_jobs.parquet", "robust_%s.jsonl" % GEN)]:
    t = time.time()
    res = subprocess.run([sys.executable, INPUT + "/gen_vllm.py", "--jobs", INPUT + "/" + jobs, "--generator", GEN,
                          "--out", "/kaggle/working/" + out])
    print("=== finished", jobs, "code", res.returncode, "min", round((time.time() - t) / 60, 1), flush=True)
