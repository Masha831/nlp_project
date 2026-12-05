"""Приведение оформления LLM-текста к соглашениям исходного документа.

В FineWeb абзацы разделены одним переводом строки и нет markdown, а модели почти всегда ставят пустую
строку между абзацами и любят **жирный**. Без выравнивания классификатор учится на этом формате, а не на
тексте (ROC-AUC 0.99 только по признакам разметки). Поэтому то, чего нет в исходнике, убираем и из генерации.
"""
import re

BLANK_RE = re.compile(r"\n[ \t]*\n+")
BOLD_RE = re.compile(r"\*\*|__")
HEADER_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+", re.MULTILINE)
BULLET_RE = re.compile(r"^[ \t]*[*\-+][ \t]+", re.MULTILINE)
TRAILING_RE = re.compile(r"[ \t]+\n")


def harmonize(text, source):
    text = TRAILING_RE.sub("\n", text)
    if not BLANK_RE.search(source):
        text = BLANK_RE.sub("\n", text)
    if not BOLD_RE.search(source):
        text = BOLD_RE.sub("", text)
    if not HEADER_RE.search(source):
        text = HEADER_RE.sub("", text)
    if not BULLET_RE.search(source):
        text = BULLET_RE.sub("", text)
    return text.strip()
