"""Карточка данных: data/DATA_CARD.md, всё посчитано по data/corpus.parquet."""
import argparse

import pandas as pd

from gen_prompts import FORMAT_HINT, SYSTEMS, TEMPLATES

LICENSES = {
    "Qwen2.5-7B-Instruct": "Apache 2.0",
    "Ministral-8B-Instruct-2410": "Mistral Research License (исследовательское использование)",
    "YandexGPT-5-Lite-8B-instruct": "YandexGPT-5-Lite license (некоммерческое использование)",
    "Phi-4-mini-instruct": "MIT",
    "GigaChat-2": "GigaChat API, условия использования Сбера",
    "GigaChat-2-Max": "GigaChat API, условия использования Сбера",
}
FAMILIES = {
    "Qwen2.5-7B-Instruct": "Qwen (Alibaba)",
    "Ministral-8B-Instruct-2410": "Mistral",
    "YandexGPT-5-Lite-8B-instruct": "YandexGPT (Яндекс)",
    "Phi-4-mini-instruct": "Phi (Microsoft)",
    "GigaChat-2": "GigaChat (Сбер), коммерческий API",
    "GigaChat-2-Max": "GigaChat (Сбер), коммерческий API",
}


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus.parquet")
    ap.add_argument("--out", default="data/DATA_CARD.md")
    args = ap.parse_args()
    df = pd.read_parquet(args.corpus)

    parts = []
    parts.append("# Карточка данных: корпус пар человек / LLM\n")
    parts.append("Файл: `corpus.parquet`, %d текстов, из них LLM %d (%.0f%%).\n"
                 % (len(df), df.label.sum(), 100 * df.label.mean()))
    parts.append("## Колонки\n\n"
                 "- id: идентификатор текста\n- text: текст\n- label: 1 = LLM, 0 = человек\n"
                 "- generator: модель или human\n- gen_type: rewrite / title / continue / summary / human\n"
                 "- lang: en / ru\n- src_id: исходный человеческий документ (у пары общий)\n"
                 "- origin: fineweb (пары из FineWeb) или public (LLM-версии human-документов из public.parquet)\n"
                 "- domain: домен исходной страницы\n- split: train / val / test (по хешу домена) или pubgen\n"
                 "- fold: для pubgen номер фолда исходного документа в public (как в нашей кросс-валидации)\n"
                 "- length: длина в символах\n- length_matched: входит в подвыборку с выровненной длиной\n")

    parts.append("## Источники человеческих текстов\n\n"
                 "- FineWeb (HuggingFaceFW/fineweb), краулы 2018-2021, английский. Лицензия ODC-By 1.0.\n"
                 "- FineWeb-2 (HuggingFaceFW/fineweb-2, rus_Cyrl), краулы 2018-2021, русский. Лицензия ODC-By 1.0.\n"
                 "- Все документы до 2022 года, то есть почти наверняка написаны людьми. Длина 400-15000 символов,\n"
                 "  не больше 2 документов с одного домена.\n"
                 "- human-документы public.parquet (только как источники для pubgen, сами они в корпус не копируются).\n")

    llm = df[df.label == 1]
    gens = pd.crosstab(llm.generator, llm.lang)[["en", "ru"]]
    gens.insert(0, "n", gens.sum(axis=1))
    gens = gens.reset_index()
    gens.columns.name = None
    gens["family"] = gens.generator.map(FAMILIES)
    gens["license"] = gens.generator.map(LICENSES)
    parts.append("## Генераторы\n\n" + md_table(gens) + "\n")
    parts.append("Открытые модели запускались через vLLM (fp16, 2xT4 в Kaggle), top_p 0.95, "
                 "repetition_penalty 1.05, температура случайно из {0.5, 0.7, 0.9, 1.0}. "
                 "GigaChat через официальный API с той же температурой.\n")

    types = pd.crosstab(llm.generator, llm.gen_type).reset_index()
    parts.append("## Типы генерации и промпты\n\n" + md_table(types)
                 + "\n\nШаблоны (английская версия, русская аналогичная):\n")
    for name, tpl in TEMPLATES["en"].items():
        parts.append("- %s: `%s`" % (name, tpl.replace("\n", " ")))
    parts.append("\nПодсказка про оформление: если в исходнике есть markdown, `%s`, иначе `%s`."
                 % (FORMAT_HINT["en"]["md"], FORMAT_HINT["en"]["plain"]))
    parts.append("\nСистемный промпт случайно из: %s.\n" % "; ".join(str(s) for s in SYSTEMS["en"]))
    parts.append("Целевая длина берётся из исходника (для пересказа треть) с шумом x0.8-1.2. "
                 "Из ответов удаляются вступления вида \"Конечно! Вот текст:\", отказы и тексты короче 50 символов "
                 "выкидываются.\n")

    sizes = pd.crosstab([df.origin, df.split], [df.lang, df.label])
    names = []
    for lang, label in sizes.columns:
        if label == 1:
            names.append(lang + " llm")
        else:
            names.append(lang + " human")
    sizes.columns = names
    parts.append("## Размеры и сплиты\n\n" + md_table(sizes.reset_index()) + "\n")
    parts.append("Сплит train/val/test делается по хешу домена исходной страницы, поэтому человеческий текст "
                 "и все его LLM-версии всегда в одном сплите, и один домен не попадает в разные сплиты. "
                 "Дубликаты текстов удалены.\n")

    fw = df[df.origin == "fineweb"]
    med = fw.groupby(["lang", "label"]).length.median().unstack()
    parts.append("## Конфаундеры\n\nМедианная длина (символы), fineweb-часть:\n\n" + md_table(med.reset_index())
                 + "\n\nПроверка конфаундеров (классификатор только на длине, разметке и языке) описана в отчёте. "
                 "Колонка length_matched задаёт подвыборку, в которой распределения длины у классов совпадают "
                 "внутри каждого языка (20 квантильных бинов).\n")
    parts.append("## Ограничения\n\n- Источники человеческих текстов отфильтрованы пайплайном FineWeb, "
                 "поэтому это скорее \"чистый\" веб, чем весь Common Crawl.\n"
                 "- В FineWeb текст без markdown, а в public разметка сохранена; поэтому добавлена часть pubgen.\n"
                 "- Ministral-8B в fp16 часто возвращал пустой ответ на длинных промптах (около 40%), пустые "
                 "ответы выкинуты, поэтому его текстов меньше и среди них больше генераций по заголовку.\n"
                 "- У LLM-текстов оформление приведено к оформлению исходника (src/format_utils.py: убраны "
                 "пустые строки, жирный шрифт, заголовки и списки, если их не было в исходнике). Без этого "
                 "классификатор только на признаках разметки отделял классы с ROC-AUC 0.99.\n"
                 "- Qwen иногда вставлял китайские иероглифы в русский текст, такие ответы выкинуты.\n")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print("written", args.out)


if __name__ == "__main__":
    main()
