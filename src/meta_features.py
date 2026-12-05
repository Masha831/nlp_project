import re

import numpy as np
import pandas as pd


def detect_lang(text):
    cyr = len(re.findall(r"[а-яА-ЯёЁ]", text))
    lat = len(re.findall(r"[a-zA-Z]", text))
    # примерно как в public: если букв кириллицы и латиницы мало, это другой язык
    if cyr + lat < 0.25 * max(len(text), 1):
        return "other"
    if cyr > lat:
        return "ru"
    return "en"


def meta_features(texts):
    rows = []
    for t in texts:
        lines = t.split("\n")
        n_lines = max(len(lines), 1)
        n_chars = max(len(t), 1)
        words = t.split()
        rows.append({
            "log_len": np.log1p(len(t)),
            "log_words": np.log1p(len(words)),
            "n_lines_log": np.log1p(n_lines),
            "empty_line_frac": sum(1 for l in lines if not l.strip()) / n_lines,
            "md_header_frac": sum(1 for l in lines if l.lstrip().startswith("#")) / n_lines,
            "list_frac": sum(1 for l in lines if re.match(r"\s*([*\-+]|\d+[.)])\s", l)) / n_lines,
            "bold_per_1k": t.count("**") / n_chars * 1000,
            "table_frac": sum(1 for l in lines if l.count("|") >= 2) / n_lines,
            "link_per_1k": len(re.findall(r"\]\(|https?://", t)) / n_chars * 1000,
            "digit_frac": sum(c.isdigit() for c in t) / n_chars,
            "upper_frac": sum(c.isupper() for c in t) / n_chars,
            "punct_frac": len(re.findall(r"[^\w\s]", t)) / n_chars,
            "mean_line_len": np.mean([len(l) for l in lines]),
        })
    return pd.DataFrame(rows)


def add_lang_dummies(feats, texts):
    langs = pd.Series([detect_lang(t) for t in texts])
    for l in ["en", "ru", "other"]:
        feats["lang_" + l] = (langs == l).astype(int).values
    return feats
