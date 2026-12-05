"""Собирает все тексты, по которым нужно посчитать признаки на GPU, в один файл id, text, set."""
import argparse
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", default="data/task/public.parquet")
    ap.add_argument("--corpus", default="data/corpus.parquet")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--extra", nargs="*", default=[], help="доп. parquet с id,text и колонкой set")
    ap.add_argument("--out", default="data/all_texts.parquet")
    args = ap.parse_args()

    parts = []
    pub = pd.read_parquet(args.public, columns=["id", "text"])
    parts.append(pub.assign(set="public"))

    corpus = pd.read_parquet(args.corpus, columns=["id", "text", "split"])
    corpus["set"] = "corpus_" + corpus.split
    parts.append(corpus[["id", "text", "set"]])

    for name, fname in [("nonweb", "nonweb_human.parquet"), ("hc3", "hc3_sample.parquet"),
                        ("cc", "cc_slices.parquet")]:
        path = os.path.join(args.raw, fname)
        if os.path.exists(path):
            t = pd.read_parquet(path, columns=["id", "text"])
            parts.append(t.assign(set=name))

    for path in args.extra:
        parts.append(pd.read_parquet(path, columns=["id", "text", "set"]))

    df = pd.concat(parts, ignore_index=True)
    df["id"] = df["id"].astype(str)
    df = df.drop_duplicates("id")
    df.to_parquet(args.out, index=False)
    print(df.groupby("set").size().to_string())


if __name__ == "__main__":
    main()
