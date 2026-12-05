"""Собирает таблицу источников и список заданий на генерацию."""
import argparse
import hashlib
import os

import pandas as pd

from gen_prompts import make_jobs

GENERATORS = [
    "Qwen2.5-7B-Instruct",
    "Ministral-8B-Instruct-2410",
    "YandexGPT-5-Lite-8B-instruct",
    "Phi-4-mini-instruct",
    "GigaChat-2",
    "GigaChat-2-Max",
]


def short_hash(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fineweb", default="data/raw/human_sources.parquet")
    ap.add_argument("--public", default="data/task/public.parquet")
    ap.add_argument("--out_dir", default="data/gen")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    fw = pd.read_parquet(args.fineweb)
    fw = pd.DataFrame({
        "src_id": ["fw_" + short_hash(x) for x in fw.id],
        "text": fw.text.values, "lang": fw.lang.values, "origin": "fineweb",
        "domain": fw.domain.values, "year": fw.year.values, "url": fw.url.values,
    })

    pub = pd.read_parquet(args.public)
    pub = pub[(pub.label == 0) & (pub.lang.isin(["en", "ru"]))]
    pub = pd.DataFrame({
        "src_id": ["pub_" + x for x in pub.id],
        "text": pub.text.values, "lang": pub.lang.values, "origin": "public",
        "domain": pub.url.str.extract(r"https?://(?:www\.)?([^/:]+)")[0].fillna("none").str.lower().values,
        "year": -1, "url": pub.url.values,
    })

    sources = pd.concat([fw, pub], ignore_index=True).drop_duplicates("src_id")
    sources.to_parquet(os.path.join(args.out_dir, "sources.parquet"), index=False)

    jobs = pd.DataFrame(make_jobs(sources, GENERATORS, seed=args.seed))
    jobs["job_id"] = jobs.src_id + "__" + jobs.generator
    jobs.to_parquet(os.path.join(args.out_dir, "jobs.parquet"), index=False)

    print(sources.groupby(["origin", "lang"]).size().to_string())
    print(pd.crosstab(jobs.generator, jobs.lang).to_string())
    print(pd.crosstab(jobs.generator, jobs.gen_type).to_string())


if __name__ == "__main__":
    main()
