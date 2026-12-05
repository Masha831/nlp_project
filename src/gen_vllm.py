"""Генерация открытыми моделями через vllm (запускается в kaggle на 2xT4)."""
import argparse
import json
import os

import pandas as pd

from gen_prompts import clean_output

HF_IDS = {
    "Qwen2.5-7B-Instruct": "Qwen/Qwen2.5-7B-Instruct",
    "Mistral-Nemo-Instruct-2407": "mistralai/Mistral-Nemo-Instruct-2407",
    "Ministral-8B-Instruct-2410": "mistralai/Ministral-8B-Instruct-2410",
    "YandexGPT-5-Lite-8B-instruct": "yandex/YandexGPT-5-Lite-8B-instruct",
    "Phi-4-mini-instruct": "microsoft/Phi-4-mini-instruct",
}
NO_SYSTEM_ROLE = {"Mistral-Nemo-Instruct-2407", "Ministral-8B-Instruct-2410", "YandexGPT-5-Lite-8B-instruct"}


def to_messages(job, generator):
    system = job["system"] if isinstance(job["system"], str) else None
    if system and generator in NO_SYSTEM_ROLE:
        return [{"role": "user", "content": system + "\n\n" + job["prompt"]}]
    if system:
        return [{"role": "system", "content": system}, {"role": "user", "content": job["prompt"]}]
    return [{"role": "user", "content": job["prompt"]}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--generator", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    jobs = pd.read_parquet(args.jobs)
    jobs = jobs[jobs.generator == args.generator]
    if args.limit:
        jobs = jobs.head(args.limit)
    if os.path.exists(args.out):
        done = set(pd.read_json(args.out, lines=True).job_id)
        jobs = jobs[~jobs.job_id.isin(done)]
    print(args.generator, "jobs", len(jobs), flush=True)
    if len(jobs) == 0:
        return

    llm = LLM(HF_IDS[args.generator], dtype="float16", tensor_parallel_size=args.tp,
              max_model_len=args.max_model_len, gpu_memory_utilization=0.92, seed=0)
    tok = llm.get_tokenizer()

    records = jobs.to_dict("records")
    prompts = []
    params = []
    for i, job in enumerate(records):
        msgs = to_messages(job, args.generator)
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        # источник уже обрезан до 6000 символов, но на всякий случай не выходим за контекст
        n_prompt = len(tok(prompt, add_special_tokens=False).input_ids)
        max_tokens = min(int(job["max_tokens"]), args.max_model_len - n_prompt - 16)
        prompts.append(prompt)
        params.append(SamplingParams(temperature=float(job["temperature"]), top_p=0.95,
                                     max_tokens=max(max_tokens, 64), seed=i, repetition_penalty=1.05))

    # пишем кусками, чтобы при падении не потерять всё
    chunk = 256
    with open(args.out, "a", encoding="utf-8") as f:
        for start in range(0, len(prompts), chunk):
            outs = llm.generate(prompts[start:start + chunk], params[start:start + chunk])
            for job, out in zip(records[start:start + chunk], outs):
                raw = out.outputs[0].text
                rec = {"job_id": job["job_id"], "src_id": job["src_id"], "generator": args.generator,
                       "gen_type": job["gen_type"], "lang": job["lang"], "raw": raw, "text": clean_output(raw),
                       "finish_reason": out.outputs[0].finish_reason}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(args.generator, "done", start + chunk, flush=True)


if __name__ == "__main__":
    main()
