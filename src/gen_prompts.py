"""Промпты для генерации пар. Один и тот же модуль используется в kaggle (vllm) и для GigaChat."""
import random
import re

GEN_TYPES = ["rewrite", "title", "continue", "summary"]
MAX_SOURCE_CHARS = 6000

SYSTEMS = {
    "en": [
        None,
        "You are a helpful assistant.",
        "You write content for websites. Write naturally, like the original author of the site.",
    ],
    "ru": [
        None,
        "Ты полезный ассистент.",
        "Ты пишешь тексты для сайтов. Пиши естественно, как автор этого сайта.",
    ],
}

FORMAT_HINT = {
    "en": {
        "plain": "Write plain text without markdown, headings or bullet lists, the way the source looks.",
        "md": "Keep a similar formatting style to the source (headings and lists only where the source has them).",
    },
    "ru": {
        "plain": "Пиши обычным текстом без markdown, заголовков и списков, как в исходнике.",
        "md": "Сохрани похожее оформление, как в исходнике (заголовки и списки только там, где они есть в исходнике).",
    },
}

TITLE_MD_HINT = {
    "en": "You may use markdown headings and lists.",
    "ru": "Можно использовать markdown-заголовки и списки.",
}

TEMPLATES = {
    "en": {
        "rewrite": "Rewrite the following web page in your own words. Keep all the facts and the meaning, "
                   "keep about the same length (around {n_words} words). {fmt} Output only the new text.\n\n"
                   "Page:\n{text}",
        "title": "Write a web page with the title \"{title}\". Length about {n_words} words. {fmt} "
                 "Output only the text of the page.",
        "continue": "Here is the beginning of a web page. Continue it, about {n_words} more words. {fmt} "
                    "Output only the continuation, do not repeat the beginning.\n\nBeginning:\n{text}",
        "summary": "Retell the following web page briefly in your own words, about {n_words} words. {fmt} "
                   "Output only the retelling.\n\nPage:\n{text}",
    },
    "ru": {
        "rewrite": "Перепиши следующую веб-страницу своими словами. Сохрани все факты и смысл, "
                   "примерно ту же длину (около {n_words} слов). {fmt} Выведи только новый текст.\n\n"
                   "Страница:\n{text}",
        "title": "Напиши веб-страницу с заголовком \"{title}\". Длина около {n_words} слов. {fmt} "
                 "Выведи только текст страницы.",
        "continue": "Вот начало веб-страницы. Продолжи его, примерно {n_words} слов. {fmt} "
                    "Выведи только продолжение, не повторяй начало.\n\nНачало:\n{text}",
        "summary": "Кратко перескажи своими словами следующую веб-страницу, около {n_words} слов. {fmt} "
                   "Выведи только пересказ.\n\nСтраница:\n{text}",
    },
}


def has_markdown(text):
    lines = text.split("\n")
    md_lines = 0
    for line in lines:
        if re.match(r"\s*(#{1,6}\s|[*\-+]\s|\d+[.)]\s|\|)", line):
            md_lines += 1
    return md_lines >= 2


def cut_at_sentence(text, pos):
    # ищем ближайший конец предложения или строки после pos
    m = re.compile(r"[.!?]\s|\n").search(text, pos)
    if m and m.end() < len(text) - 100:
        return m.end()
    return pos


def get_title(text):
    for line in text.split("\n"):
        line = line.strip().lstrip("#").strip()
        if 10 <= len(line) <= 150:
            return line
    return text.strip()[:100]


def build_prompt(text, lang, gen_type, rng):
    if lang not in TEMPLATES:
        lang = "en"
    text = text[:MAX_SOURCE_CHARS]
    n_words = len(text.split())
    fmt = FORMAT_HINT[lang]["md" if has_markdown(text) else "plain"]
    if gen_type == "title" and has_markdown(text):
        # исходник модель не видит, поэтому просто разрешаем разметку
        fmt = TITLE_MD_HINT[lang]

    if gen_type == "rewrite":
        target = n_words
        body = text
    elif gen_type == "title":
        target = n_words
        body = None
    elif gen_type == "continue":
        # даём первую четверть, просим дописать остальное
        cut = cut_at_sentence(text, max(200, len(text) // 4))
        body = text[:cut]
        target = len(text[cut:].split())
    else:
        target = max(40, n_words // 3)
        body = text

    target = int(min(max(target, 40), 900))
    # немного шума в целевой длине, чтобы длины не совпадали один в один
    target = int(target * rng.uniform(0.8, 1.2))
    prompt = TEMPLATES[lang][gen_type].format(n_words=target, fmt=fmt, text=body, title=get_title(text))
    system = rng.choice(SYSTEMS[lang])
    temperature = rng.choice([0.5, 0.7, 0.9, 1.0])
    max_tokens = int(target * 2.2) + 100
    return {"prompt": prompt, "system": system, "temperature": temperature, "max_tokens": max_tokens,
            "target_words": target}


PREAMBLE_RE = re.compile(
    r"^\s*(sure|certainly|of course|here is|here's|below is|конечно|вот |ниже |разумеется)[^\n]{0,120}[:!.]\s*\n",
    re.IGNORECASE,
)


def clean_output(text):
    text = text.strip()
    # модели любят начинать с "Конечно! Вот переписанный текст:", такое сразу выдаёт класс
    for _ in range(2):
        text = PREAMBLE_RE.sub("", text, count=1).strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.strip("`").strip()
    return text


def make_jobs(sources, generators, seed=0):
    """sources: dataframe с колонками src_id, text, lang. Каждому источнику один генератор и один тип."""
    rng = random.Random(seed)
    jobs = []
    for row in sources.itertuples():
        # генераторы можно задать общим списком или отдельно для каждого языка
        if isinstance(generators, dict):
            gen = rng.choice(generators[row.lang])
        else:
            gen = rng.choice(generators)
        gen_type = rng.choice(GEN_TYPES)
        p = build_prompt(row.text, row.lang, gen_type, rng)
        p.update({"src_id": row.src_id, "lang": row.lang, "generator": gen, "gen_type": gen_type})
        jobs.append(p)
    return jobs
