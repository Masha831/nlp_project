"""Признаки на паре языковых моделей (observer = base, performer = instruct):
Binoculars (Hans et al. 2024), Fast-DetectGPT (Bao et al. 2024), перплексия, ранги и энтропия токенов.

Текст режем на окна по max_tokens токенов и берём до n_windows окон, признаки усредняем по окнам.
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

FEATURE_NAMES = [
    "obs_logppl", "perf_logppl", "xent", "binoculars", "fastdetect", "fastdetect_rev",
    "obs_entropy", "logprob_std", "rank_log_mean", "top1_frac", "top10_frac", "n_tokens_log",
]


def load_models(observer, performer, device_obs, device_perf):
    tok = AutoTokenizer.from_pretrained(observer)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    dtype = torch.float16 if "cuda" in device_obs else torch.float32
    obs = AutoModelForCausalLM.from_pretrained(observer, torch_dtype=dtype).to(device_obs).eval()
    perf = AutoModelForCausalLM.from_pretrained(performer, torch_dtype=dtype).to(device_perf).eval()
    return tok, obs, perf


def make_windows(tok, texts, max_tokens, n_windows):
    """Возвращает список (номер текста, id токенов окна)."""
    items = []
    for i, text in enumerate(texts):
        # 50000 символов хватает на несколько окон, дальше токенизировать незачем
        ids = tok(text[:50000], add_special_tokens=False).input_ids
        if len(ids) < 2:
            ids = ids + [tok.eos_token_id] * (2 - len(ids))
        starts = list(range(0, max(len(ids) - 1, 1), max_tokens))[:n_windows]
        for s in starts:
            window = ids[s:s + max_tokens]
            if len(window) >= 2 or s == 0:
                items.append((i, window))
    return items


@torch.no_grad()
def window_features(obs, perf, input_ids, attn):
    logits_o = obs(input_ids=input_ids.to(obs.device), attention_mask=attn.to(obs.device)).logits[:, :-1].float()
    logits_p = perf(input_ids=input_ids.to(perf.device), attention_mask=attn.to(perf.device)).logits[:, :-1].float()
    logits_p = logits_p.to(logits_o.device)
    target = input_ids[:, 1:].to(logits_o.device)
    mask = attn[:, 1:].to(logits_o.device).float()
    n = mask.sum(1).clamp(min=1)

    lp_o = F.log_softmax(logits_o, -1)
    lp_p = F.log_softmax(logits_p, -1)
    p_o = lp_o.exp()
    p_p = lp_p.exp()

    tok_lp_o = lp_o.gather(-1, target[..., None]).squeeze(-1)
    tok_lp_p = lp_p.gather(-1, target[..., None]).squeeze(-1)

    obs_logppl = -(tok_lp_o * mask).sum(1) / n
    perf_logppl = -(tok_lp_p * mask).sum(1) / n
    # кросс-перплексия: насколько observer удивлён распределением performer
    xent_tok = -(p_p * lp_o).sum(-1)
    xent = (xent_tok * mask).sum(1) / n
    binoculars = obs_logppl / xent

    # fast-detectgpt: сэмплирующая модель performer, скорящая observer (аналитическая формула)
    mean_ref = (p_p * lp_o).sum(-1)
    var_ref = (p_p * lp_o.pow(2)).sum(-1) - mean_ref.pow(2)
    fd = ((tok_lp_o - mean_ref) * mask).sum(1) / ((var_ref * mask).sum(1).clamp(min=1e-6).sqrt())
    # и наоборот, сэмплирует observer, скорит performer
    mean_ref2 = (p_o * lp_p).sum(-1)
    var_ref2 = (p_o * lp_p.pow(2)).sum(-1) - mean_ref2.pow(2)
    fd2 = ((tok_lp_p - mean_ref2) * mask).sum(1) / ((var_ref2 * mask).sum(1).clamp(min=1e-6).sqrt())

    entropy = (-(p_o * lp_o).sum(-1) * mask).sum(1) / n
    lp_mean = (tok_lp_o * mask).sum(1, keepdim=True) / n[:, None]
    lp_std = ((((tok_lp_o - lp_mean) ** 2) * mask).sum(1) / n).sqrt()
    rank = (lp_o > tok_lp_o[..., None]).sum(-1).float()
    rank_log = (torch.log1p(rank) * mask).sum(1) / n
    top1 = ((rank == 0).float() * mask).sum(1) / n
    top10 = ((rank < 10).float() * mask).sum(1) / n

    feats = torch.stack([obs_logppl, perf_logppl, xent, binoculars, fd, fd2, entropy, lp_std,
                         rank_log, top1, top10, torch.log(n)], 1)
    return feats.cpu().numpy()


def compute(texts, tok, obs, perf, max_tokens=512, n_windows=2, batch_size=2):
    items = make_windows(tok, texts, max_tokens, n_windows)
    # сортируем по длине, чтобы меньше паддинга
    order = sorted(range(len(items)), key=lambda k: len(items[k][1]))
    win_feats = np.zeros((len(items), len(FEATURE_NAMES)), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        max_len = max(len(items[k][1]) for k in idx)
        input_ids = torch.full((len(idx), max_len), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(idx), max_len), dtype=torch.long)
        for row, k in enumerate(idx):
            ids = items[k][1]
            input_ids[row, :len(ids)] = torch.tensor(ids)
            attn[row, :len(ids)] = 1
        try:
            win_feats[idx] = window_features(obs, perf, input_ids, attn)
        except torch.OutOfMemoryError:
            # на маленькой видеокарте батч может не влезть (словарь Qwen 151k), тогда по одному окну
            torch.cuda.empty_cache()
            for row, k in enumerate(idx):
                n_tok = len(items[k][1])
                one_ids = input_ids[row:row + 1, :n_tok]
                one_attn = attn[row:row + 1, :n_tok]
                win_feats[k] = window_features(obs, perf, one_ids, one_attn)[0]
        if start % (batch_size * 200) == 0:
            print("windows", start, "/", len(order), flush=True)

    doc_ids = np.array([it[0] for it in items])
    out = pd.DataFrame(win_feats, columns=FEATURE_NAMES)
    out["doc"] = doc_ids
    # n_tokens считаем суммой, остальное усредняем
    agg = out.groupby("doc").mean()
    agg["n_tokens_log"] = np.log(out.assign(n=np.exp(out.n_tokens_log)).groupby("doc").n.sum())
    agg = agg.reindex(range(len(texts)))
    return agg.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="parquet или jsonl с колонками id, text")
    ap.add_argument("--output", required=True)
    ap.add_argument("--observer", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--performer", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--n_windows", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=2)
    args = ap.parse_args()

    if args.input.endswith(".parquet"):
        df = pd.read_parquet(args.input)
    else:
        df = pd.read_json(args.input, lines=True, dtype={"id": str})
    n_gpu = torch.cuda.device_count()
    dev_o = "cuda:0" if n_gpu else "cpu"
    dev_p = "cuda:1" if n_gpu > 1 else dev_o
    tok, obs, perf = load_models(args.observer, args.performer, dev_o, dev_p)
    feats = compute(df.text.fillna("").tolist(), tok, obs, perf, args.max_tokens, args.n_windows, args.batch_size)
    feats.insert(0, "id", df.id.astype(str).values)
    feats.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
