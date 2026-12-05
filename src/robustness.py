"""Проверки устойчивости по готовым скорам.

На вход файл со скорами (id + колонки методов) и пороги. Считаем:
- paraphrase: доля пойманных перефразированных LLM-текстов против доли пойманных исходников;
- human_edit: как часто срабатываем на человеческом тексте, который LLM только поправил, против исходника;
- nonweb: FPR на человеческих текстах форумов, Q&A и науки, TPR на их LLM-версиях;
- hc3: человек против ChatGPT (генератора нет в обучении) по доменам HC3;
- short: тексты короче 1000 символов из корпуса и public.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, roc_curve


def tpr_at(y, s, fpr_max=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= fpr_max].max())


def binary_metrics(y, s, thr):
    y = np.asarray(y)
    s = np.asarray(s)
    pred = s >= thr
    res = {"n": len(y), "n_llm": int(y.sum())}
    if 0 < y.sum() < len(y):
        res["roc_auc"] = roc_auc_score(y, s)
        res["tpr_at_fpr_1pct"] = tpr_at(y, s)
        res["f1"] = f1_score(y, pred)
    if (y == 0).any():
        res["fpr"] = pred[y == 0].mean()
    if (y == 1).any():
        res["tpr"] = pred[y == 1].mean()
    return {k: round(float(v), 4) for k, v in res.items()}


def load_labels(args):
    corpus = pd.read_parquet(args.corpus)
    # в robust_texts исходник LLM-текста записан как job_id = src_id__generator
    corpus["key"] = np.where(corpus.label == 1, corpus.src_id + "__" + corpus.generator, corpus.src_id)
    public = pd.read_parquet(args.public)
    public["length"] = public.text.str.len()
    robust = pd.read_parquet(args.robust)
    nonweb = pd.read_parquet(args.nonweb)
    hc3 = pd.read_parquet(args.hc3)
    return corpus, public, robust, nonweb, hc3


def run_method(S, meth, thr, corpus, public, robust, nonweb, hc3, which):
    s = S[meth]
    out = {}
    key2id = dict(zip(corpus.key, corpus.id))
    test = corpus[(corpus.origin == "fineweb") & (corpus.split == "test")]

    # тексты, по которым оцениваем модель: для research это корпус, для сабмита public (по oof)
    if which == "research":
        domains = ["corpus_test", "public"]
    else:
        domains = ["public", "corpus_test"]
    for kind in ["paraphrase", "human_edit"]:
        for dom in domains:
            part = robust[(robust.kind == kind) & (robust.domain == dom)]
            if dom == "public":
                src_ids = part.src_id
            else:
                src_ids = part.src_id.map(key2id)
            ok = src_ids.isin(S.index).values & part.id.isin(S.index).values
            if ok.sum() == 0:
                continue
            new = s.loc[part.id[ok]].values
            old = s.loc[src_ids[ok]].values
            out["%s_%s" % (kind, dom)] = {
                "n": int(ok.sum()),
                "flag_rate_source": round(float((old >= thr).mean()), 4),
                "flag_rate_modified": round(float((new >= thr).mean()), 4),
                "mean_score_source": round(float(old.mean()), 3),
                "mean_score_modified": round(float(new.mean()), 3),
            }
            # ROC перефразов против людей того же источника
            if kind == "paraphrase":
                if dom == "public":
                    hum = public[public.label == 0].id
                else:
                    hum = test[test.label == 0].id
                hum = hum[hum.isin(S.index)]
                y = np.r_[np.ones(len(new)), np.zeros(len(hum))]
                out["%s_%s" % (kind, dom)]["roc_auc_vs_human"] = round(
                    roc_auc_score(y, np.r_[new, s.loc[hum].values]), 4)

    nw_llm = robust[robust.kind == "nonweb_llm"]
    for dom in sorted(nonweb.domain.unique()):
        h = nonweb[nonweb.domain == dom].id
        l = nw_llm[nw_llm.domain == dom].id
        h = h[h.isin(S.index)]
        l = l[l.isin(S.index)]
        y = np.r_[np.zeros(len(h)), np.ones(len(l))]
        out["nonweb_" + dom] = binary_metrics(y, np.r_[s.loc[h].values, s.loc[l].values], thr)

    for dom in sorted(hc3.domain.unique()):
        part = hc3[(hc3.domain == dom) & hc3.id.isin(S.index)]
        out[dom] = binary_metrics(part.label.values, s.loc[part.id].values, thr)
    part = hc3[hc3.id.isin(S.index)]
    out["hc3_all"] = binary_metrics(part.label.values, s.loc[part.id].values, thr)

    for name, d in [("corpus_test", test), ("public", public)]:
        d = d[d.id.isin(S.index)]
        short = d[d.length < 1000]
        out["short_" + name] = binary_metrics(short.label.values, s.loc[short.id].values, thr)
        out["long_" + name] = binary_metrics(d[d.length >= 1000].label.values,
                                             s.loc[d[d.length >= 1000].id].values, thr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="parquet/csv с id и колонками методов")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--thresholds", required=True, help="json {метод: порог} или число для всех")
    ap.add_argument("--which", choices=["research", "submission"], default="research")
    ap.add_argument("--corpus", default="data/corpus.parquet")
    ap.add_argument("--public", default="data/task/public.parquet")
    ap.add_argument("--robust", default="data/robust_texts.parquet")
    ap.add_argument("--nonweb", default="data/raw/nonweb_human.parquet")
    ap.add_argument("--hc3", default="data/raw/hc3_sample.parquet")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.scores.endswith(".csv"):
        S = pd.read_csv(args.scores, dtype={"id": str})
    else:
        S = pd.read_parquet(args.scores)
    S = S.set_index("id")
    try:
        thr_all = float(args.thresholds)
        thresholds = {m: thr_all for m in args.methods}
    except ValueError:
        with open(args.thresholds) as f:
            thresholds = json.load(f)

    labels = load_labels(args)
    res = {}
    rows = []
    for meth in args.methods:
        res[meth] = run_method(S, meth, thresholds[meth], *labels, args.which)
        for test, m in res[meth].items():
            rows.append({"method": meth, "test": test, **m})
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    table = pd.DataFrame(rows)
    table.to_csv(args.out.replace(".json", ".csv"), index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
