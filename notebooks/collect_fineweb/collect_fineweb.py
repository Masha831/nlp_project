"""Выгрузка текстов из FineWeb (en) и FineWeb-2 (rus_Cyrl).

Делает два файла:
  human_sources.parquet - человеческие тексты из краулов до 2022 года, из них потом генерируем пары
  cc_slices.parquet     - случайные срезы по годам 2018-2025 для оценки доли LLM-текста

Читаем не файлы целиком (они по 2-5 ГБ), а отдельные row group'ы по HTTP.
"""
import random
import re
import time

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

SEED = 42
YEARS = list(range(2018, 2026))
SLICE_PER_YEAR = 1500
SOURCES_PER_LANG = 3000
COLS = ["text", "id", "dump", "url", "date"]

random.seed(SEED)
api = HfApi()
fs = HfFileSystem()


def open_pf(repo, path):
    return pq.ParquetFile(fs.open("datasets/" + repo + "/" + path, block_size=4 * 2**20))


def read_groups(repo, path, n_groups):
    pf = open_pf(repo, path)
    groups = random.sample(range(pf.metadata.num_row_groups), min(n_groups, pf.metadata.num_row_groups))
    parts = []
    for g in groups:
        parts.append(pf.read_row_group(g, columns=COLS).to_pandas())
    return pd.concat(parts)


def collect_en():
    dumps = [p.path.split("/")[-1] for p in api.list_repo_tree("HuggingFaceFW/fineweb", path_in_repo="data",
                                                               repo_type="dataset")]
    frames = []
    for year in YEARS:
        year_dumps = [d for d in dumps if d.startswith("CC-MAIN-%d-" % year)]
        # по два краула на год, чтобы не зависеть от одного снимка
        chosen = random.sample(year_dumps, min(2, len(year_dumps)))
        for dump in chosen:
            files = [f.path for f in api.list_repo_tree("HuggingFaceFW/fineweb", path_in_repo="data/" + dump,
                                                        repo_type="dataset")]
            for path in random.sample(files, 3):
                t = time.time()
                df = read_groups("HuggingFaceFW/fineweb", path, 2)
                df["lang"] = "en"
                frames.append(df)
                print(year, dump, path, len(df), round(time.time() - t, 1), flush=True)
    return pd.concat(frames, ignore_index=True)


def collect_ru():
    files = [f.path for f in api.list_repo_tree("HuggingFaceFW/fineweb-2", path_in_repo="data/rus_Cyrl/train",
                                                repo_type="dataset")]
    random.shuffle(files)
    # в fineweb-2 файлы перемешаны по краулам, поэтому смотрим статистики колонки dump в футере
    # и выбираем row group'ы нужных годов
    need = {y: 3 for y in YEARS}
    frames = []
    for path in files:
        if all(v <= 0 for v in need.values()):
            break
        pf = open_pf("HuggingFaceFW/fineweb-2", path)
        dump_idx = pf.schema_arrow.get_field_index("dump")
        groups = list(range(pf.metadata.num_row_groups))
        random.shuffle(groups)
        for g in groups[:40]:
            stats = pf.metadata.row_group(g).column(dump_idx).statistics
            if stats is None or not stats.has_min_max:
                continue
            y_min = int(str(stats.min)[8:12])
            y_max = int(str(stats.max)[8:12])
            if y_min != y_max or need.get(y_min, 0) <= 0:
                continue
            df = pf.read_row_group(g, columns=COLS).to_pandas()
            df["lang"] = "ru"
            frames.append(df)
            need[y_min] -= 1
            print("ru", y_min, path, g, len(df), flush=True)
        print("left", need, flush=True)
    return pd.concat(frames, ignore_index=True)


def clean(df):
    df = df.copy()
    df["year"] = df.dump.str[8:12].astype(int)
    df["domain"] = df.url.str.extract(r"https?://(?:www\.)?([^/:]+)")[0].fillna("none").str.lower()
    df["length"] = df.text.str.len()
    df = df[df.length >= 200]
    df = df.drop_duplicates("text").drop_duplicates("url")
    return df


def main():
    en = collect_en()
    ru = collect_ru()
    df = clean(pd.concat([en, ru], ignore_index=True))
    print(df.groupby(["lang", "year"]).size().to_string(), flush=True)

    slices = []
    for (lang, year), part in df.groupby(["lang", "year"]):
        slices.append(part.sample(min(SLICE_PER_YEAR, len(part)), random_state=SEED))
    slices = pd.concat(slices)
    slices.to_parquet("cc_slices.parquet", index=False)

    # источники для генерации: только до 2022, не пересекаются со срезами,
    # не больше 2 документов с одного домена, длина как у типичной веб-страницы
    rest = df[(df.year <= 2021) & (~df.id.isin(slices.id)) & (df.length.between(400, 15000))]
    rest = rest.sample(frac=1, random_state=SEED).groupby("domain").head(2)
    sources = []
    for lang in ["en", "ru"]:
        part = rest[rest.lang == lang]
        sources.append(part.head(SOURCES_PER_LANG))
    sources = pd.concat(sources)
    sources.to_parquet("human_sources.parquet", index=False)
    print("slices", len(slices), "sources", sources.groupby("lang").size().to_dict(), flush=True)


if __name__ == "__main__":
    main()
