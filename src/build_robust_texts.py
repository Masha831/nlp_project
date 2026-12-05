"""Собирает тексты для проверок устойчивости в один файл с метками.
kind: paraphrase (LLM-текст, перефразированный другой моделью, метка 1),
      nonweb_llm (LLM-версия не-веб текста, метка 1),
      human_edit (человеческий текст, в котором LLM исправил ошибки; метка 0 по нашей трактовке, см. отчёт)."""
import argparse
import glob

import pandas as pd

from build_dataset import CJK_RE, REFUSAL_RE
from format_utils import harmonize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robust_dir", default="data/gen/robust")
    ap.add_argument("--jobs", default="data/gen/robust_jobs.parquet")
    ap.add_argument("--nonweb", default="data/raw/nonweb_human.parquet")
    ap.add_argument("--public", default="data/task/public.parquet")
    ap.add_argument("--sources", default="data/gen/sources.parquet")
    ap.add_argument("--gigachat", default="data/gen/out_gigachat.jsonl")
    ap.add_argument("--out", default="data/robust_texts.parquet")
    args = ap.parse_args()

    gens = pd.concat([pd.read_json(p, lines=True) for p in glob.glob(args.robust_dir + "/robust_*.jsonl")])
    gens["text"] = gens.text.fillna("").str.strip()
    too_short = gens.text.str.len() < 50
    refusal = gens.text.str[:400].str.contains(REFUSAL_RE)
    cjk = gens.text.str.contains(CJK_RE)
    gens = gens[~(too_short | refusal | cjk)]

    nonweb = pd.read_parquet(args.nonweb).set_index("id")
    # исходные тексты для выравнивания оформления
    src = pd.concat([
        pd.read_parquet(args.public).set_index("id").text,
        pd.read_parquet(args.sources).set_index("src_id").text,
        nonweb.text,
        pd.read_json(args.gigachat, lines=True).set_index("job_id").text,
    ])
    src = src[~src.index.duplicated()]
    gens["text"] = [harmonize(t, src.get(s, t)) for t, s in zip(gens.text, gens.src_id)]
    rows = []
    for g in gens.itertuples():
        if g.src_id.startswith("fw_"):
            domain = "corpus_test"
        else:
            domain = "public"
        if g.gen_type.startswith("nonweb_"):
            kind = "nonweb_llm"
            label = 1
            domain = nonweb.loc[g.src_id, "domain"]
        elif g.gen_type == "paraphrase":
            kind = "paraphrase"
            label = 1
        else:
            kind = "human_edit"
            label = 0
        rows.append({"id": "rb_" + g.job_id, "text": g.text, "set": "robust", "kind": kind, "label": label,
                     "lang": g.lang, "domain": domain, "src_id": g.src_id, "generator": g.generator,
                     "gen_type": g.gen_type})
    df = pd.DataFrame(rows)
    df["length"] = df.text.str.len()
    df.to_parquet(args.out, index=False)
    print(pd.crosstab(df.kind, df.generator).to_string())


if __name__ == "__main__":
    main()
