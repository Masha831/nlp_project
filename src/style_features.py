"""Стилометрические признаки. Считаются быстро на CPU, используются в семействе детекторов на признаках."""
import re

import numpy as np
import pandas as pd

from meta_features import add_lang_dummies, meta_features

LLM_WORDS_EN = [
    "delve", "furthermore", "moreover", "additionally", "in conclusion", "overall", "it's important to note",
    "it is important to note", "crucial", "vibrant", "seamless", "tapestry", "landscape", "elevate", "ensure",
    "enhance", "comprehensive", "innovative", "showcase", "foster", "realm", "pivotal", "boasts", "nestled",
    "whether you're", "in today's", "unlock", "embark", "testament", "plethora", "robust", "notably",
]
LLM_WORDS_RU = [
    "важно отметить", "кроме того", "таким образом", "в заключение", "является", "позволяет", "благодаря",
    "уникальн", "широкий спектр", "играет важную роль", "в целом", "стоит отметить", "следует отметить",
    "необходимо", "обеспечива", "эффективн", "комфорт", "идеальн", "незабываем", "современн", "данный",
    "в первую очередь", "помимо этого", "при этом", "подчеркива",
]
WORD_RE = re.compile(r"\w+", re.UNICODE)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def style_row(text):
    low = text.lower()
    n_chars = max(len(text), 1)
    words = WORD_RE.findall(low)
    n_words = max(len(words), 1)
    sents = [s for s in SENT_SPLIT_RE.split(text.replace("\n", " ")) if len(s.strip()) > 1]
    if sents:
        sent_lens = np.array([len(WORD_RE.findall(s)) for s in sents])
    else:
        sent_lens = np.array([0])

    if words:
        word_len_mean = np.mean([len(w) for w in words])
        counts = pd.Series(words).value_counts()
        hapax_frac = (counts == 1).sum() / n_words
    else:
        word_len_mean = 0
        hapax_frac = 0

    llm_en = sum(low.count(w) for w in LLM_WORDS_EN)
    llm_ru = sum(low.count(w) for w in LLM_WORDS_RU)
    lower_starts = sum(1 for s in sents if s.strip()[:1].islower())

    return {
        "llm_words_per_100": (llm_en + llm_ru) / n_words * 100,
        "em_dash_per_1k": (text.count("—") + text.count("–")) / n_chars * 1000,
        "hyphen_space_per_1k": text.count(" - ") / n_chars * 1000,
        "guillemets_per_1k": (text.count("«") + text.count("»")) / n_chars * 1000,
        "curly_quotes_per_1k": (text.count("“") + text.count("”") + text.count("’")) / n_chars * 1000,
        "ellipsis_per_1k": (text.count("...") + text.count("…")) / n_chars * 1000,
        "excl_per_1k": text.count("!") / n_chars * 1000,
        "question_per_1k": text.count("?") / n_chars * 1000,
        "comma_per_word": text.count(",") / n_words,
        "colon_per_1k": text.count(":") / n_chars * 1000,
        "paren_per_1k": text.count("(") / n_chars * 1000,
        "double_space_per_1k": text.count("  ") / n_chars * 1000,
        "lower_sent_start_frac": lower_starts / max(len(sents), 1),
        "sent_len_mean": sent_lens.mean(),
        "sent_len_std": sent_lens.std(),
        "sent_len_cv": sent_lens.std() / max(sent_lens.mean(), 1),
        "word_len_mean": word_len_mean,
        "ttr": len(set(words)) / n_words,
        "ttr_first200": len(set(words[:200])) / max(min(n_words, 200), 1),
        "hapax_frac": hapax_frac,
        "emoji_per_1k": len(re.findall(r"[\U0001F300-\U0001FAFF]", text)) / n_chars * 1000,
    }


def style_features(texts):
    return pd.DataFrame([style_row(t[:30000]) for t in texts])


def all_handcrafted(texts):
    meta = add_lang_dummies(meta_features(texts), texts)
    style = style_features(texts)
    return pd.concat([meta, style], axis=1)
