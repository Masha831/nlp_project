# Детектор LLM-текста в вебе (ЦУ x GigaChat)

Бинарная классификация документов: 1 - текст написан или переписан LLM, 0 - человеческий.
Отчёт: reports/report.md, карточка датасета: data/DATA_CARD.md, доля LLM-текста в Common Crawl: cc_share.csv.

## Быстрый запуск

Нужен Python 3.10+ (проверяли на 3.12 и 3.13). Для полной версии нужна видеокарта: на Kaggle 2xT4
3000 документов размечаются за 14 минут, на одной A100 должно быть быстрее (обе LM тогда на одной карте,
батч можно поднять в models/config.json). Без видеокарты есть облегчённая CPU-версия, см. ниже.
Видеокарта: проверяли на Kaggle 2xT4 по 16 ГБ (две LM разнесены по картам). На одной карте от 16 ГБ тоже
должно влезать: обе Qwen2.5-1.5B в fp16 занимают около 6 ГБ. Библиотеки CUDA ставятся вместе с torch
из requirements.txt, отдельно нужен только драйвер NVIDIA. CPU-версия работала на ноутбуке с 12 ГБ ОЗУ.
Результат детерминированный: повторный запуск даёт те же score и pred.

    git clone https://github.com/Masha831/nlp_project.git
    cd nlp_project
    pip install -r requirements.txt
    # веса: kaggle.com/datasets/mashapolkovnikova/nlp-slop-detector
    kaggle datasets download mashapolkovnikova/nlp-slop-detector -p weights --unzip
    mv weights/models/models models
    python predict.py --input input.jsonl --output predictions.csv

Веса можно скачать и без kaggle CLI, кнопкой Download на странице датасета, потом так же положить папку
models (с config.json, tfidf.pkl, stack.pkl и encoder/) в корень репозитория.

На входе jsonl с полями id и text, на выходе csv с колонками id, score, pred. score - логит вероятности
LLM, pred = 1 если score >= порога из models/stack.pkl. Внешние API не используются, всё считается локально.
Модели Qwen2.5-1.5B (base и instruct) при первом запуске скачиваются с Hugging Face, если нет интернета,
их можно положить локально и прописать путь в models/config.json (lm_observer, lm_performer).

Веса и датасет: https://www.kaggle.com/datasets/mashapolkovnikova/nlp-slop-detector
(models - полная модель, models_cpu - облегчённая, dataset - corpus.parquet, robust_texts.parquet и карточка
данных DATA_CARD.md).

Качество на public (5 фолдов по доменам, out-of-fold, evaluate.py): PR-AUC 0.980, ROC-AUC 0.991,
TPR@FPR1% 0.903, F1 0.931 (бейзлайн из задания: 0.846 / 0.935 / 0.402 / 0.764).

    models/
      config.json      какие части пайплайна включены и пути к LM
      tfidf.pkl        char TF-IDF + логрег
      encoder/         дообученный mdeberta-v3-base
      stack.pkl        бустинг поверх всех признаков и порог

CPU-версия (только стилометрия + TF-IDF, без нейросетей, public oof PR-AUC 0.948, TPR@FPR1% 0.769,
F1 0.881; 3000 документов около минуты на ноутбуке): папка weights/models_cpu/models_cpu из того же датасета,
положить в корень как models_cpu, запуск
`python predict.py --input input.jsonl --output predictions.csv --models models_cpu`.

Проверка качества на публичной выборке: `python evaluate.py --labels data/task/public.parquet --predictions predictions.csv`.

## Как всё воспроизвести

Тяжёлые шаги (генерация, признаки на LM, дообучение) запускались в Kaggle kernels, скрипты лежат в notebooks/.
Код в src/, скрипты запускаются из корня репозитория: `python src/<скрипт>.py`.

1. Сбор человеческих текстов: notebooks/collect_fineweb (FineWeb и FineWeb-2, документы до 2022 года плюс
   срезы по годам 2018-2025 для оценки доли), notebooks/collect_nonweb (форумы, Q&A, научные тексты, HC3).
2. Задания на генерацию: `python src/build_jobs.py`, генерация GigaChat: `python src/generate_gigachat.py`
   (ключ берётся из ~/.gigachat_key), открытые модели через vLLM: notebooks/gen_open, gen_mistral.
3. Корпус: `python src/build_dataset.py` -> data/corpus.parquet, `python src/make_datacard.py` -> data/DATA_CARD.md.
4. Тексты для устойчивости: build_robust_jobs.py, notebooks/gen_robust и gen_para, build_robust_texts.py.
5. Признаки: style_features.py (на CPU), lm_features.py и llm_judge.py (notebooks/feats_judge),
   train_encoder.py и embed_features.py (notebooks/encoder).
6. Сравнение методов: `python src/research_eval.py` -> results/research/metrics.csv.
7. Финальная модель:
   `python src/cv_tfidf.py` (oof TF-IDF), `python src/train_tfidf_full.py` (models/tfidf.pkl),
   энкодер в notebooks/encoder (фолды для oof и полная модель models/encoder),
   `cd src && python stack.py --public ../data/task/public.parquet --features ../results/feat_handcrafted_public.parquet tfidf=../results/oof_tfidf_public.csv lm=../results/lmfeat_public.parquet encoder=../results/oof_encoder_all_public.csv --out ../results/oof_stack_final.csv --save_model ../models/stack.pkl`.
   Таблица всех методов на public: `python src/public_table.py`.
   Проверка predict.py на GPU (время, детерминированность): notebooks/predict_test.
8. Устойчивость: `python src/logo_corpus.py`, `python src/robustness.py ...`, `python src/public_logo.py ...`.
9. Доля в Common Crawl: `python src/cc_share.py --slice_scores results/cc_scores.csv --calib results/cc_calib_corpus_test.csv --threshold 0` -> cc_share.csv.

## Структура

    data/task/      файлы задания (public.parquet, sample_input.jsonl)
    data/           корпус и карточка данных
    src/            код
    notebooks/      скрипты kaggle kernels
    results/        метрики, oof-предсказания
    reports/        отчёт
