"""Обучает char TF-IDF + LR на всём public и сохраняет в models/tfidf.pkl (для predict.py)."""
import argparse
import pickle

import pandas as pd

from cv_tfidf import MAX_CHARS, make_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/task/public.parquet")
    ap.add_argument("--out", default="models/tfidf.pkl")
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    model = make_model().fit(df.text.str[:MAX_CHARS], df.label)
    with open(args.out, "wb") as f:
        pickle.dump(model, f)
    print("saved", args.out)


if __name__ == "__main__":
    main()
