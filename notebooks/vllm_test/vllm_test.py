import subprocess
import sys
import time

t = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "nvidia-cutlass-dsl"], check=True)
print("install sec", time.time() - t, flush=True)
subprocess.run(["nvidia-smi"])

from vllm import LLM, SamplingParams

t = time.time()
llm = LLM("Qwen/Qwen2.5-7B-Instruct", dtype="float16", tensor_parallel_size=2, max_model_len=8192,
          gpu_memory_utilization=0.9, enforce_eager=False)
print("load sec", time.time() - t, flush=True)
prompts = [[{"role": "user", "content": "Write a 300 word web page about topic number %d." % i}] for i in range(64)]
t = time.time()
outs = llm.chat(prompts, SamplingParams(temperature=0.8, max_tokens=600))
n_tok = sum(len(o.outputs[0].token_ids) for o in outs)
print("gen sec", time.time() - t, "tokens", n_tok, "tok/s", n_tok / (time.time() - t), flush=True)
print(outs[0].outputs[0].text[:500])
