"""Генерация через GigaChat API по готовому списку заданий (jobs.parquet).
Результат дописывается в jsonl, при перезапуске уже сделанные задания пропускаются."""
import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from gen_prompts import clean_output
from gigachat_client import GigaChat

lock = threading.Lock()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="data/gen/jobs.parquet")
    ap.add_argument("--out", default="data/gen/out_gigachat.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    jobs = pd.read_parquet(args.jobs)
    jobs = jobs[jobs.generator.str.startswith("GigaChat")]
    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                done.add(json.loads(line)["job_id"])
    jobs = jobs[~jobs.job_id.isin(done)]
    if args.limit:
        jobs = jobs.head(args.limit)
    print("todo", len(jobs), "done", len(done), flush=True)

    client = GigaChat()

    def run(job):
        system = job.system if isinstance(job.system, str) else None
        text = client.chat(job.prompt, model=job.generator, temperature=job.temperature,
                           max_tokens=int(job.max_tokens), system=system)
        return {"job_id": job.job_id, "src_id": job.src_id, "generator": job.generator,
                "gen_type": job.gen_type, "lang": job.lang, "raw": text, "text": clean_output(text)}

    n_ok = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(run, job) for job in jobs.itertuples()]
        with open(args.out, "a", encoding="utf-8") as f:
            for fut in as_completed(futures):
                try:
                    rec = fut.result()
                except Exception as e:
                    print("error", repr(e)[:200], flush=True)
                    continue
                with lock:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                n_ok += 1
                if n_ok % 50 == 0:
                    print("done", n_ok, flush=True)


if __name__ == "__main__":
    main()
