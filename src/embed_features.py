"""Эмбеддинги текстов замороженной моделью (multilingual-e5), mean pooling по первым max_len токенам."""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


@torch.no_grad()
def embed(texts, model_name, max_len=512, batch_size=16, device="cpu"):
    tok = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
    # e5 ждёт префикс "query: " или "passage: "
    texts = ["passage: " + t[:8000] for t in texts]
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([texts[i] for i in idx], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        hidden = model(**enc).last_hidden_state.float()
        mask = enc["attention_mask"][..., None].float()
        emb = (hidden * mask).sum(1) / mask.sum(1)
        out[idx] = F.normalize(emb, dim=-1).cpu().numpy()
        if start % (batch_size * 50) == 0:
            print("embedded", start, "/", len(texts), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="intfloat/multilingual-e5-base")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    frames = []
    for path in args.input:
        if path.endswith(".parquet"):
            frames.append(pd.read_parquet(path, columns=["id", "text"]))
        else:
            frames.append(pd.read_json(path, lines=True, dtype={"id": str})[["id", "text"]])
    df = pd.concat(frames).drop_duplicates("id")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    emb = embed(df.text.fillna("").tolist(), args.model, args.max_len, args.batch_size, device)
    out = pd.DataFrame(emb, columns=["emb_%d" % i for i in range(emb.shape[1])])
    out.insert(0, "id", df.id.astype(str).values)
    out.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
