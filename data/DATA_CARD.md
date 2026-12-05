# Карточка данных: корпус пар человек / LLM

Файл: `corpus.parquet`, 13258 текстов, из них LLM 7950 (60%).

## Колонки

- id: идентификатор текста
- text: текст
- label: 1 = LLM, 0 = человек
- generator: модель или human
- gen_type: rewrite / title / continue / summary / human
- lang: en / ru
- src_id: исходный человеческий документ (у пары общий)
- origin: fineweb (пары из FineWeb) или public (LLM-версии human-документов из public.parquet)
- domain: домен исходной страницы
- split: train / val / test (по хешу домена) или pubgen
- fold: для pubgen номер фолда исходного документа в public (как в нашей кросс-валидации)
- length: длина в символах
- length_matched: входит в подвыборку с выровненной длиной

## Источники человеческих текстов

- FineWeb (HuggingFaceFW/fineweb), краулы 2018-2021, английский. Лицензия ODC-By 1.0.
- FineWeb-2 (HuggingFaceFW/fineweb-2, rus_Cyrl), краулы 2018-2021, русский. Лицензия ODC-By 1.0.
- Все документы до 2022 года, то есть почти наверняка написаны людьми. Длина 400-15000 символов,
  не больше 2 документов с одного домена.
- human-документы public.parquet (только как источники для pubgen, сами они в корпус не копируются).

## Генераторы

| generator | n | en | ru | family | license |
|---|---|---|---|---|---|
| GigaChat-2 | 1435 | 883 | 552 | GigaChat (Сбер), коммерческий API | GigaChat API, условия использования Сбера |
| GigaChat-2-Max | 1359 | 835 | 524 | GigaChat (Сбер), коммерческий API | GigaChat API, условия использования Сбера |
| Ministral-8B-Instruct-2410 | 880 | 513 | 367 | Mistral | Mistral Research License (исследовательское использование) |
| Phi-4-mini-instruct | 1412 | 852 | 560 | Phi (Microsoft) | MIT |
| Qwen2.5-7B-Instruct | 1380 | 860 | 520 | Qwen (Alibaba) | Apache 2.0 |
| YandexGPT-5-Lite-8B-instruct | 1484 | 880 | 604 | YandexGPT (Яндекс) | YandexGPT-5-Lite license (некоммерческое использование) |

Открытые модели запускались через vLLM (fp16, 2xT4 в Kaggle), top_p 0.95, repetition_penalty 1.05, температура случайно из {0.5, 0.7, 0.9, 1.0}. GigaChat через официальный API с той же температурой.

## Типы генерации и промпты

| generator | continue | rewrite | summary | title |
|---|---|---|---|---|
| GigaChat-2 | 374 | 315 | 399 | 347 |
| GigaChat-2-Max | 339 | 308 | 338 | 374 |
| Ministral-8B-Instruct-2410 | 139 | 194 | 199 | 348 |
| Phi-4-mini-instruct | 375 | 347 | 345 | 345 |
| Qwen2.5-7B-Instruct | 348 | 351 | 345 | 336 |
| YandexGPT-5-Lite-8B-instruct | 364 | 382 | 365 | 373 |

Шаблоны (английская версия, русская аналогичная):

- rewrite: `Rewrite the following web page in your own words. Keep all the facts and the meaning, keep about the same length (around {n_words} words). {fmt} Output only the new text.  Page: {text}`
- title: `Write a web page with the title "{title}". Length about {n_words} words. {fmt} Output only the text of the page.`
- continue: `Here is the beginning of a web page. Continue it, about {n_words} more words. {fmt} Output only the continuation, do not repeat the beginning.  Beginning: {text}`
- summary: `Retell the following web page briefly in your own words, about {n_words} words. {fmt} Output only the retelling.  Page: {text}`

Подсказка про оформление: если в исходнике есть markdown, `Keep a similar formatting style to the source (headings and lists only where the source has them).`, иначе `Write plain text without markdown, headings or bullet lists, the way the source looks.`.

Системный промпт случайно из: None; You are a helpful assistant.; You write content for websites. Write naturally, like the original author of the site..

Целевая длина берётся из исходника (для пересказа треть) с шумом x0.8-1.2. Из ответов удаляются вступления вида "Конечно! Вот текст:", отказы и тексты короче 50 символов выкидываются.

## Размеры и сплиты

| origin | split | en human | en llm | ru human | ru llm |
|---|---|---|---|---|---|
| fineweb | test | 413 | 413 | 392 | 392 |
| fineweb | train | 1907 | 1907 | 1822 | 1822 |
| fineweb | val | 405 | 405 | 369 | 369 |
| public | pubgen | 0 | 2098 | 0 | 544 |

Сплит train/val/test делается по хешу домена исходной страницы, поэтому человеческий текст и все его LLM-версии всегда в одном сплите, и один домен не попадает в разные сплиты. Дубликаты текстов удалены.

## Конфаундеры

Медианная длина (символы), fineweb-часть:

| lang | 0 | 1 |
|---|---|---|
| en | 1929.0 | 1316.0 |
| ru | 2036.0 | 1089.0 |

Проверка конфаундеров (классификатор только на длине, разметке и языке) описана в отчёте. Колонка length_matched задаёт подвыборку, в которой распределения длины у классов совпадают внутри каждого языка (20 квантильных бинов).

## Ограничения

- Источники человеческих текстов отфильтрованы пайплайном FineWeb, поэтому это скорее "чистый" веб, чем весь Common Crawl.
- В FineWeb текст без markdown, а в public разметка сохранена; поэтому добавлена часть pubgen.
- Ministral-8B в fp16 часто возвращал пустой ответ на длинных промптах (около 40%), пустые ответы выкинуты, поэтому его текстов меньше и среди них больше генераций по заголовку.
- У LLM-текстов оформление приведено к оформлению исходника (src/format_utils.py: убраны пустые строки, жирный шрифт, заголовки и списки, если их не было в исходнике). Без этого классификатор только на признаках разметки отделял классы с ROC-AUC 0.99.
- Qwen иногда вставлял китайские иероглифы в русский текст, такие ответы выкинуты.
