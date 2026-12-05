"""Оценка доли LLM-текста в срезах Common Crawl (FineWeb / FineWeb-2) по годам, языкам и тематикам.

Наивная доля q = доля срабатываний детектора. Поправка (Rogan-Gladen):
    p = (q - FPR) / (TPR - FPR)
FPR и TPR оцениваются на отложенном тесте корпуса (тот же FineWeb до 2022, отдельно для каждого языка).
Доверительный интервал: бутстреп, в каждой итерации пересэмплируем и документы среза, и калибровочный тест.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

N_TOPICS = 10
RU_STOP = ("это как так его для что все она они при уже или еще было быть был была были если только также "
           "может могут более можно очень нас вас вам нам мне меня когда где кто чем того этого этой этот эти "
           "свой своих после года году лет который которые которых также тем без над под между").split()


def assign_topics(df, seed=0):
    topics = pd.Series("", index=df.index)
    for lang, part in df.groupby("lang"):
        stop = "english" if lang == "en" else RU_STOP
        vec = TfidfVectorizer(max_features=30000, min_df=5, max_df=0.2, sublinear_tf=True, stop_words=stop,
                              token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
        X = vec.fit_transform(part.text.str[:5000])
        km = KMeans(N_TOPICS, random_state=seed, n_init=5).fit(X)
        terms = np.array(vec.get_feature_names_out())
        names = {}
        for k in range(N_TOPICS):
            top = terms[np.argsort(-km.cluster_centers_[k])[:3]]
            names[k] = "topic:" + "_".join(top)
        topics.loc[part.index] = [names[k] for k in km.labels_]
    return topics


def corrected(q, fpr, tpr):
    denom = max(tpr - fpr, 1e-6)
    return (q - fpr) / denom


def estimate(flags, calib_h, calib_l, n_boot, rng):
    q = flags.mean()
    fpr = calib_h.mean()
    tpr = calib_l.mean()
    p = corrected(q, fpr, tpr)
    boots = np.zeros(n_boot)
    for b in range(n_boot):
        qb = rng.choice(flags, len(flags)).mean()
        fb = rng.choice(calib_h, len(calib_h)).mean()
        tb = rng.choice(calib_l, len(calib_l)).mean()
        boots[b] = corrected(qb, fb, tb)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # доля не может быть вне [0, 1], сами точечные оценки тоже обрезаем
    return q, float(np.clip(p, 0, 1)), float(np.clip(lo, 0, 1)), float(np.clip(hi, 0, 1)), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices", default="data/raw/cc_slices.parquet")
    ap.add_argument("--slice_scores", required=True, help="csv id,score для срезов")
    ap.add_argument("--calib", required=True, help="csv id,score,label,lang для отложенного теста корпуса")
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out", default="cc_share.csv")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    df = pd.read_parquet(args.slices)
    df["id"] = df["id"].astype(str)
    df = df.merge(pd.read_csv(args.slice_scores, dtype={"id": str}), on="id")
    df["flag"] = (df.score >= args.threshold).astype(int)
    df["topic"] = assign_topics(df)
    df["tld"] = "tld:" + df.domain.str.extract(r"\.([a-z]+)$")[0].fillna("none")

    calib = pd.read_csv(args.calib, dtype={"id": str})
    calib["flag"] = (calib.score >= args.threshold).astype(int)

    rows = []
    for lang in sorted(df.lang.unique()):
        cal = calib[calib.lang == lang]
        cal_h = cal[cal.label == 0].flag.values
        cal_l = cal[cal.label == 1].flag.values
        print(lang, "calib FPR", round(cal_h.mean(), 4), "TPR", round(cal_l.mean(), 4))
        part = df[df.lang == lang]
        top_topics = part.topic.value_counts().index[:N_TOPICS]
        top_tlds = part.tld.value_counts().index[:6]
        for year in sorted(part.year.unique()):
            py = part[part.year == year]
            groups = [("all", py)]
            for t in top_topics:
                groups.append((t, py[py.topic == t]))
            for t in top_tlds:
                groups.append((t, py[py.tld == t]))
            for name, g in groups:
                if len(g) < 20:
                    continue
                q, p, lo, hi, p_raw = estimate(g.flag.values, cal_h, cal_l, args.n_boot, rng)
                rows.append({"year": int(year), "lang": lang, "domain": name, "n_docs": len(g),
                             "raw_share": round(q, 4), "corrected_share": round(p, 4),
                             "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                             "corrected_unclipped": round(p_raw, 4)})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(out[out.domain == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
