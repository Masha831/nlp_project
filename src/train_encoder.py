"""Дообучение мультиязычного энкодера (mdeberta-v3-base) на бинарную классификацию.

Режимы:
  --mode split : учим на corpus split=train, ранняя остановка по val, предсказываем на test и на public
  --mode fold  : учим на всём fineweb-корпусе + pubgen + public без фолда k, предсказываем фолд k public
  --mode full  : учим на всём (для финальной модели в predict.py)
"""
import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from build_dataset import public_folds


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def head_tail(text, n_chars=6000):
    # для длинных текстов берём начало и кусок из середины, модель всё равно видит 512 токенов
    if len(text) <= n_chars:
        return text
    mid = len(text) // 2
    return text[:n_chars // 2] + "\n" + text[mid:mid + n_chars // 2]


class Collator:
    def __init__(self, tok, max_len):
        self.tok = tok
        self.max_len = max_len

    def __call__(self, batch):
        texts = [b[0] for b in batch]
        enc = self.tok(texts, truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([b[1] for b in batch], dtype=torch.float)
        return enc


@torch.no_grad()
def predict(model, tok, texts, max_len, batch_size, device):
    model.eval()
    order = np.argsort([len(t) for t in texts])
    scores = np.zeros(len(texts))
    collate = Collator(tok, max_len)
    for start in range(0, len(texts), batch_size):
        idx = order[start:start + batch_size]
        enc = collate([(head_tail(texts[i]), 0) for i in idx])
        enc.pop("labels")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            logits = model(**enc).logits.float().squeeze(-1)
        scores[idx] = logits.cpu().numpy()
    return scores


def train(train_df, val_df, args, device):
    tok = AutoTokenizer.from_pretrained(args.model)
    # новые версии transformers могут загрузить веса в fp16, а для обучения с GradScaler нужны fp32
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).float().to(device)
    data = list(zip([head_tail(t) for t in train_df.text], train_df.label))
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, collate_fn=Collator(tok, args.max_len))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.amp.GradScaler(enabled=device.startswith("cuda"))
    # классы несбалансированы, поэтому взвешиваем положительный класс
    pos_weight = torch.tensor((train_df.label == 0).sum() / max((train_df.label == 1).sum(), 1), device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_ap = -1
    best_state = None
    step = 0
    for epoch in range(args.epochs):
        model.train()
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                logits = model(**batch).logits.float().squeeze(-1)
            loss = loss_fn(logits, labels)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 200 == 0:
                print("epoch", epoch, "step", step, "/", total, "loss", round(loss.item(), 4), flush=True)
        if val_df is not None and len(val_df):
            s = predict(model, tok, val_df.text.tolist(), args.max_len, args.batch_size * 2, device)
            ap = average_precision_score(val_df.label, s)
            print("epoch", epoch, "val pr_auc", round(ap, 4), flush=True)
            if ap > best_ap:
                best_ap = ap
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--public", required=True)
    ap.add_argument("--mode", choices=["split", "fold", "full"], required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--model", default="microsoft/mdeberta-v3-base")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--public_only", action="store_true", help="в режимах fold/full учиться только на public")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--save_model", action="store_true")
    ap.add_argument("--all_texts", default="", help="all_texts.parquet: в режиме split предсказываем по нему")
    ap.add_argument("--exclude_generator", default="", help="leave-one-generator-out: убрать генератор из train")
    args = ap.parse_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    corpus = pd.read_parquet(args.corpus)
    public = pd.read_parquet(args.public)
    public = public.merge(public_folds(public), on="id")
    fw = corpus[corpus.origin == "fineweb"]
    # в исследовательском режиме учимся только на подвыборке с выровненной длиной (контроль конфаундера)
    fw_matched = fw[fw.length_matched]
    pubgen = corpus[corpus.origin == "public"]

    if args.mode == "split" and args.exclude_generator:
        g = args.exclude_generator
        train_df = fw_matched[(fw_matched.split == "train") & (fw_matched.generator != g)]
        val_df = fw_matched[(fw_matched.split == "val") & (fw_matched.generator != g)]
        model, tok = train(train_df, val_df, args, args.device)
        te = fw[fw.split == "test"]
        s = predict(model, tok, te.text.tolist(), args.max_len, args.batch_size * 2, args.device)
        pd.DataFrame({"id": te.id.values, "score": s}).to_csv(
            os.path.join(args.out_dir, "encoder_logo_%s.csv" % g), index=False)
    elif args.mode == "split":
        train_df = fw_matched[fw_matched.split == "train"]
        val_df = fw_matched[fw_matched.split == "val"]
        model, tok = train(train_df, val_df, args, args.device)
        if args.all_texts:
            df = pd.read_parquet(args.all_texts)
            df = df[~df.set.isin(["corpus_train", "corpus_pubgen"])]
        else:
            df = pd.concat([fw[fw.split != "train"][["id", "text"]], public[["id", "text"]]])
        s = predict(model, tok, df.text.tolist(), args.max_len, args.batch_size * 2, args.device)
        pd.DataFrame({"id": df.id.values, "score": s}).to_csv(
            os.path.join(args.out_dir, "encoder_split_all.csv"), index=False)
    elif args.mode == "fold":
        k = args.fold
        cols = ["text", "label"]
        if args.public_only:
            train_df = public[public.fold != k][cols]
        else:
            train_df = pd.concat([fw[cols], pubgen[pubgen.fold != k][cols], public[public.fold != k][cols]])
        model, tok = train(train_df, None, args, args.device)
        te = public[public.fold == k]
        s = predict(model, tok, te.text.tolist(), args.max_len, args.batch_size * 2, args.device)
        name = "encoder_fold%d.csv" % k
        if args.public_only:
            name = "encoder_fold%d_pub.csv" % k
        pd.DataFrame({"id": te.id.values, "score": s}).to_csv(os.path.join(args.out_dir, name), index=False)
    else:
        cols = ["text", "label"]
        if args.public_only:
            train_df = public[cols]
        else:
            train_df = pd.concat([fw[cols], pubgen[cols], public[cols]])
        model, tok = train(train_df, None, args, args.device)

    if args.save_model:
        model.save_pretrained(os.path.join(args.out_dir, "encoder"))
        tok.save_pretrained(os.path.join(args.out_dir, "encoder"))
    with open(os.path.join(args.out_dir, "encoder_args_%s_%d.json" % (args.mode, args.fold)), "w") as f:
        json.dump(vars(args), f, indent=1)


if __name__ == "__main__":
    main()
