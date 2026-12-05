"""Собирает итоговый корпус из источников и генераций.

Две части:
  fineweb - пары (человек из FineWeb до 2022, LLM-версия), сплиты train/val/test по домену
  pubgen  - LLM-версии human-документов из public.parquet; у каждой записи fold как у исходного документа
            в public (те же 5 фолдов по домену, что и в cv), чтобы при кросс-валидации не было утечки
"""
import argparse
import glob
import hashlib
import os
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from format_utils import harmonize

REFUSAL_RE = re.compile(
    r"не люблю менять тему|что-то в вашем вопросе меня смущает|я не могу (помочь|выполнить|написать)|"
    r"как языковая модель|i can't (help|assist|write)|i cannot (help|assist|write)|i'm sorry, but|as an ai",
    re.IGNORECASE,
)


CJK_RE = re.compile(r"[぀-ヿ一-鿿]")


def domain_of(url):
    m = re.match(r"https?://(?:www\.)?([^/:]+)", str(url))
    if m:
        return m.group(1).lower()
    return "none"


def hash_split(key, val_share=0.15, test_share=0.15):
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < test_share:
        return "test"
    if h < test_share + val_share:
        return "val"
    return "train"


def public_folds(public, n_folds=5, seed=0):
    domains = public.url.map(domain_of).values
    folds = np.zeros(len(public), dtype=int)
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(cv.split(public, public.label, domains)):
        folds[te] = k
    return pd.DataFrame({"id": public.id.values, "fold": folds})


def load_generations(gen_dir):
    frames = []
    for path in glob.glob(os.path.join(gen_dir, "out_*.jsonl")):
        frames.append(pd.read_json(path, lines=True))
    gens = pd.concat(frames, ignore_index=True)
    gens = gens.drop_duplicates("job_id")
    return gens


def length_match(df, n_bins=20, seed=0):
    """Подвыборка, в которой распределение длины одинаковое у классов внутри каждого языка."""
    rng = np.random.default_rng(seed)
    keep = []
    for lang, part in df.groupby("lang"):
        bins = pd.qcut(np.log1p(part.length), n_bins, labels=False, duplicates="drop")
        for b in np.unique(bins):
            cell = part[bins == b]
            hum = cell[cell.label == 0].index.values
            llm = cell[cell.label == 1].index.values
            n = min(len(hum), len(llm))
            keep.extend(rng.choice(hum, n, replace=False))
            keep.extend(rng.choice(llm, n, replace=False))
    return df.index.isin(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="data/gen/sources.parquet")
    ap.add_argument("--gen_dir", default="data/gen")
    ap.add_argument("--public", default="data/task/public.parquet")
    ap.add_argument("--out", default="data/corpus.parquet")
    args = ap.parse_args()

    sources = pd.read_parquet(args.sources)
    gens = load_generations(args.gen_dir)
    n_raw = len(gens)

    gens["text"] = gens.text.fillna("").str.strip()
    bad = gens.text.str.len() < 50
    bad |= gens.text.str[:400].str.contains(REFUSAL_RE)
    # qwen иногда переходит на китайский посреди русского текста, это слишком простой признак
    src_text = sources.set_index("src_id").text
    has_cjk = gens.text.str.contains(CJK_RE)
    src_cjk = src_text.reindex(gens.src_id).str.contains(CJK_RE).fillna(False).values
    bad |= has_cjk & ~src_cjk
    print("generations", n_raw, "dropped short or refusal", int(bad.sum()))
    gens = gens[~bad].copy()
    gens["text"] = [harmonize(t, src_text.loc[s]) for t, s in zip(gens.text, gens.src_id)]
    gens = gens[gens.text.str.len() >= 50]
    gens = gens.drop_duplicates("text")

    src = sources.set_index("src_id")
    llm = pd.DataFrame({
        "text": gens.text.values, "label": 1, "generator": gens.generator.values,
        "gen_type": gens.gen_type.values, "lang": gens.lang.values, "src_id": gens.src_id.values,
    })
    llm["origin"] = src.loc[llm.src_id, "origin"].values
    llm["domain"] = src.loc[llm.src_id, "domain"].values

    hum = sources.assign(label=0, generator="human", gen_type="human")
    # human-сторона берётся только для тех источников, по которым есть генерация,
    # для public-источников human уже есть в самом public, второй раз их не кладём
    hum = hum[hum.src_id.isin(llm.src_id) & (hum.origin == "fineweb")]
    hum = hum[["text", "label", "generator", "gen_type", "lang", "src_id", "origin", "domain"]]

    df = pd.concat([hum, llm], ignore_index=True)
    df["length"] = df.text.str.len()
    df["id"] = [hashlib.md5((s + g + t[:50]).encode("utf-8")).hexdigest()[:16]
                for s, g, t in zip(df.src_id, df.generator, df.text)]

    df["split"] = "pubgen"
    fw = df.origin == "fineweb"
    df.loc[fw, "split"] = [hash_split(d) for d in df.loc[fw, "domain"]]

    public = pd.read_parquet(args.public)
    folds = public_folds(public).set_index("id").fold
    df["fold"] = -1
    pg = df.origin == "public"
    df.loc[pg, "fold"] = folds.loc[df.loc[pg, "src_id"].str[4:]].values

    df["length_matched"] = False
    df.loc[fw, "length_matched"] = length_match(df[fw])

    df.to_parquet(args.out, index=False)
    public_folds(public).to_csv(os.path.join(os.path.dirname(args.out), "public_folds.csv"), index=False)

    print(pd.crosstab([df.origin, df.split], df.label).to_string())
    print(pd.crosstab(df.generator, df.lang).to_string())
    print("length median by label (fineweb):", df[fw].groupby("label").length.median().to_dict())
    print("length matched rows:", int(df.length_matched.sum()))


if __name__ == "__main__":
    main()
