"""Задания для проверок устойчивости:
  nonweb_llm  - LLM-версии не-веб текстов (наука, Q&A с кодом, форум)
  paraphrase  - атака: LLM-текст перефразирован другой моделью (метка 1)
  human_edit  - человеческий текст, в котором LLM только исправил ошибки (пограничный случай)
"""
import argparse
import hashlib
import json
import random

import pandas as pd

from build_dataset import hash_split
from gen_prompts import build_prompt

PARAPHRASE = {
    "en": "Paraphrase the following text thoroughly: change the sentence structure and the word choice, "
          "but keep the meaning, the facts and about the same length. Output only the paraphrased text.\n\n"
          "Text:\n{text}",
    "ru": "Перефразируй следующий текст основательно: поменяй структуру предложений и слова, "
          "но сохрани смысл, факты и примерно ту же длину. Выведи только перефразированный текст.\n\n"
          "Текст:\n{text}",
}
EDIT = {
    "en": "Fix grammar, spelling and punctuation mistakes in the following text. Change as little as possible, "
          "do not rephrase sentences that are already correct. Output only the corrected text.\n\nText:\n{text}",
    "ru": "Исправь грамматические, орфографические и пунктуационные ошибки в тексте. Меняй как можно меньше, "
          "не переписывай предложения, в которых нет ошибок. Выведи только исправленный текст.\n\nТекст:\n{text}",
}


def job(src_id, kind, text, lang, generator, template, rng):
    text = text[:5000]
    n_tokens = int(len(text.split()) * 2.2) + 100
    return {"job_id": kind + "__" + src_id, "src_id": src_id, "gen_type": kind, "lang": lang,
            "generator": generator, "system": None, "temperature": 0.7,
            "max_tokens": min(n_tokens, 2500), "prompt": template[lang].format(text=text),
            "target_words": len(text.split())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", default="data/task/public.parquet")
    ap.add_argument("--sources", default="data/gen/sources.parquet")
    ap.add_argument("--gigachat", default="data/gen/out_gigachat.jsonl")
    ap.add_argument("--nonweb", default="data/raw/nonweb_human.parquet")
    ap.add_argument("--out", default="data/gen/robust_jobs.parquet")
    args = ap.parse_args()
    rng = random.Random(0)
    jobs = []

    nonweb = pd.read_parquet(args.nonweb)
    for i, row in enumerate(nonweb.itertuples()):
        gen = "Qwen2.5-7B-Instruct" if i % 2 == 0 else "Ministral-8B-Instruct-2410"
        gen_type = rng.choice(["rewrite", "title", "continue"])
        p = build_prompt(row.text, row.lang, gen_type, rng)
        p.update({"job_id": "nonweb_llm__" + row.id, "src_id": row.id, "gen_type": "nonweb_" + gen_type,
                  "lang": row.lang, "generator": gen})
        jobs.append(p)

    public = pd.read_parquet(args.public)
    pub_llm = public[(public.label == 1) & public.lang.isin(["en", "ru"])].sample(300, random_state=0)
    for row in pub_llm.itertuples():
        jobs.append(job(row.id, "paraphrase", row.text, row.lang, "Ministral-8B-Instruct-2410", PARAPHRASE, rng))

    rows = [json.loads(line) for line in open(args.gigachat, encoding="utf-8")]
    gc = pd.DataFrame(rows)
    sources = pd.read_parquet(args.sources).set_index("src_id")
    gc = gc[gc.src_id.str.startswith("fw_")]
    gc["split"] = [hash_split(d) for d in sources.loc[gc.src_id, "domain"]]
    gc = gc[gc.split == "test"].head(200)
    for row in gc.itertuples():
        jobs.append(job(row.job_id, "paraphrase", row.text, row.lang, "Ministral-8B-Instruct-2410", PARAPHRASE, rng))

    pub_h = public[(public.label == 0) & public.lang.isin(["en", "ru"])].sample(200, random_state=0)
    for row in pub_h.itertuples():
        jobs.append(job(row.id, "human_edit", row.text, row.lang, "Qwen2.5-7B-Instruct", EDIT, rng))
    fw = sources[sources.origin == "fineweb"].copy()
    fw["split"] = [hash_split(d) for d in fw.domain]
    fw_test = fw[fw.split == "test"].sample(200, random_state=0)
    for src_id, row in fw_test.iterrows():
        jobs.append(job(src_id, "human_edit", row.text, row.lang, "Qwen2.5-7B-Instruct", EDIT, rng))

    jobs = pd.DataFrame(jobs)
    jobs["job_id"] = [hashlib.md5(j.encode()).hexdigest()[:16] + "_" + j.split("__")[0] for j in jobs.job_id]
    jobs.to_parquet(args.out, index=False)
    print(pd.crosstab(jobs.gen_type, jobs.generator).to_string())


if __name__ == "__main__":
    main()
