"""Не-веб тексты для проверки устойчивости: наука, Q&A, форумы, код в тексте. Только человеческие,
LLM-версии потом генерируются теми же промптами. Плюс HC3 (человек vs ChatGPT) как готовый внешний тест."""
import gzip
import io
import json
import random
import re

import pandas as pd
import zstandard
from huggingface_hub import hf_hub_download

random.seed(0)
N = 200
rows = []


def take(items, domain, lang, n=N):
    items = [t for t in items if 300 <= len(t) <= 8000]
    random.shuffle(items)
    for t in items[:n]:
        rows.append({"text": t, "domain": domain, "lang": lang, "label": 0, "generator": "human"})
    print(domain, min(n, len(items)), flush=True)


# arXiv аннотации (до 2021)
p = hf_hub_download("gfissore/arxiv-abstracts-2021", "arxiv-abstracts.jsonl.gz", repo_type="dataset")
texts = []
with gzip.open(p, "rt", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i % 50 != 0:
            continue
        d = json.loads(line)
        texts.append(re.sub(r"\s+", " ", d["abstract"]).strip())
        if len(texts) > 5000:
            break
take(texts, "science_en", "en")

# StackExchange, ответы с кодом
texts = []
for site in ["unix.stackexchange.com", "codereview.stackexchange.com"]:
    p = hf_hub_download("HuggingFaceH4/stack-exchange-preferences", "data/%s/train-00000-of-00004.parquet" % site,
                        repo_type="dataset")
    df = pd.read_parquet(p).sample(3000, random_state=0)
    for q, answers in zip(df.question, df.answers):
        if len(answers):
            texts.append(q + "\n\n" + answers[0]["text"])
take(texts, "qa_code_en", "en")

# Яндекс.Кью
p = hf_hub_download("its5Q/yandex-q", "full.jsonl.gz", repo_type="dataset")
texts = []
with gzip.open(p, "rt", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i % 20 != 0:
            continue
        d = json.loads(line)
        ans = d.get("answer") or ""
        q = d.get("question") or ""
        if ans:
            texts.append((q + "\n\n" + ans).strip())
        if len(texts) > 5000:
            break
take(texts, "qa_ru", "ru")

# Pikabu
p = hf_hub_download("IlyaGusev/pikabu", "00.jsonl.zst", repo_type="dataset")
texts = []
with open(p, "rb") as fh:
    reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
    for i, line in enumerate(reader):
        d = json.loads(line)
        t = d.get("text_markdown") or d.get("text") or ""
        if t:
            texts.append(((d.get("title") or "") + "\n\n" + t).strip())
        if len(texts) > 5000:
            break
take(texts, "forum_ru", "ru")

human = pd.DataFrame(rows)
human["id"] = ["nw_%05d" % i for i in range(len(human))]
human.to_parquet("nonweb_human.parquet", index=False)

# HC3: готовые пары человек / ChatGPT
p = hf_hub_download("Hello-SimpleAI/HC3", "all.jsonl", repo_type="dataset")
hc = []
with open(p, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        for a in d["human_answers"][:1]:
            hc.append({"text": a, "label": 0, "generator": "human", "domain": "hc3_" + d["source"]})
        for a in d["chatgpt_answers"][:1]:
            hc.append({"text": a, "label": 1, "generator": "ChatGPT-3.5", "domain": "hc3_" + d["source"]})
hc = pd.DataFrame(hc)
hc = hc[hc.text.str.len() >= 100].groupby(["domain", "label"]).sample(n=100, random_state=0, replace=False)
hc["lang"] = "en"
hc["id"] = ["hc3_%05d" % i for i in range(len(hc))]
hc.to_parquet("hc3_sample.parquet", index=False)
print(human.groupby("domain").size(), hc.groupby(["domain", "label"]).size())
