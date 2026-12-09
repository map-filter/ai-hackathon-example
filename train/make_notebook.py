"""Генерирует kaggle/tutor-sft.ipynb (чтобы ноутбук не правили руками в JSON).

  python train/make_notebook.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


CELLS = [
    md("""
# ИИ-репетитор: дообучение Qwen3.5-0.8B -> model.gguf

Accelerator: **GPU T4 x2**, Internet: **On**. Run All: ноутбук клонирует репозиторий команды,
дообучает `Qwen/Qwen3.5-0.8B` (LoRA r=64 на всех линейных слоях языковой части, merge в базу)
на `data/train.csv` + `data/synth/*.csv` и собирает `/kaggle/working/model.gguf` (Q4_K_M, квантуется из f16 без requantize; рядом model-Q8_0.gguf)
конвертером llama.cpp **b13075** (та же версия, что в базовом образе `ghcr.io/pavlentiyys/ai-hackathon-base`).

Формат обучения совпадает с инференсом сервиса: system из `prompts/system.txt`, user = `app.tutor.user_message(row)`,
assistant = `app.tutor.reference_json(row)`, chat template Qwen с `enable_thinking=False`, без few-shot.
Loss только на ответе. 5% данных - валидация. Код обучения: `train/sft.py`, сборка GGUF: `train/export_gguf.sh`.
"""),
    code("""
# ---- параметры (всё, что влияет на модель, - здесь)
REPO_URL = "https://github.com/map-filter/ai-hackathon-example"
REPO_REF = "main"            # ветка или тег
REPO_COMMIT = ""             # конкретный коммит (пусто = последний на REPO_REF)

MODEL_ID = "Qwen/Qwen3.5-0.8B"
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"   # снапшот HF, на котором проверено

SEED = 42
EPOCHS = 3
LR = 2e-4
LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05
BATCH_PER_GPU = 1
EFFECTIVE_BATCH = 16          # = BATCH_PER_GPU * GPU * GRAD_ACCUM, не зависит от числа GPU
MAX_LEN = 1024
VAL_FRAC = 0.05
USE_SYNTH = True              # брать data/synth/*.csv

QUANT = "Q4_K_M"              # что станет model.gguf: Q4_K_M (сдаём, быстрее; квантуется из f16) или Q8_0
LLAMA_TAG = "b13075"          # версия llama.cpp в базовом образе
TEST_GGUF = True              # после сборки: 2 ответа llama-server на model.gguf (CPU)

WORK = "/tmp/work"            # всё промежуточное - вне /kaggle/working
OUT = "/kaggle/working"       # здесь остаётся только model.gguf
"""),
    code("""
import os, subprocess, sys, shutil, json
os.makedirs(WORK, exist_ok=True)
subprocess.run(["nvidia-smi"], check=False)
# Версии зафиксированы; torch - предустановленный Kaggle (сборка под их драйвер CUDA), версия печатается ниже.
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==5.20.2", "peft==0.21.3", "accelerate==1.15.0",
                "safetensors==0.8.0", "sentencepiece==0.2.3", "gguf==0.19.0"], check=True)
# В образе Kaggle старый torchao 0.10 ломает import peft (нужен >=0.16, а он нам не нужен): удаляем
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
import torch, transformers, peft, accelerate, numpy
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| transformers", transformers.__version__, "| peft", peft.__version__,
      "| accelerate", accelerate.__version__, "| numpy", numpy.__version__)
NGPU = max(1, min(2, torch.cuda.device_count()))
GRAD_ACCUM = max(1, EFFECTIVE_BATCH // (BATCH_PER_GPU * NGPU))
print("GPU:", NGPU, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "grad_accum:", GRAD_ACCUM)
"""),
    code("""
REPO = f"{WORK}/repo"
shutil.rmtree(REPO, ignore_errors=True)
subprocess.run(["git", "clone", "-q", "--branch", REPO_REF, REPO_URL, REPO], check=True)
if REPO_COMMIT:
    subprocess.run(["git", "-C", REPO, "checkout", "-q", REPO_COMMIT], check=True)
print("repo @", subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip())
subprocess.run(f"ls {REPO}/data {REPO}/data/synth 2>/dev/null; wc -l {REPO}/data/*.csv {REPO}/data/synth/*.csv 2>/dev/null",
               shell=True)
"""),
    code("""
# ---- обучение + merge (DDP на двух T4)
def run(cmd, log):
    print("$", " ".join(cmd), flush=True)
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True); f.write(line)
    assert p.wait() == 0, f"ошибка, см. {log}"

train_cmd = ([sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={NGPU}"] if NGPU > 1 else [sys.executable]) + [
    "train/sft.py", "--out", f"{WORK}/out",
    "--model", MODEL_ID, "--revision", MODEL_REVISION,
    "--epochs", str(EPOCHS), "--lr", str(LR),
    "--lora-r", str(LORA_R), "--lora-alpha", str(LORA_ALPHA), "--lora-dropout", str(LORA_DROPOUT),
    "--batch", str(BATCH_PER_GPU), "--grad-accum", str(GRAD_ACCUM),
    "--max-len", str(MAX_LEN), "--val-frac", str(VAL_FRAC), "--seed", str(SEED),
] + ([] if USE_SYNTH else ["--synth-glob", ""])
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
run(train_cmd, f"{WORK}/train.log")
print(open(f"{WORK}/out/metrics.json").read())
"""),
    code("""
# ---- HF -> GGUF f16 (convert_hf_to_gguf.py из b13075) -> Q8_0 / Q4_K_M -> /kaggle/working/model.gguf
env = dict(os.environ, QUANT=QUANT, LLAMA_TAG=LLAMA_TAG, WORK_DIR=f"{WORK}/gguf", PYTHON=sys.executable)
p = subprocess.run(["bash", f"{REPO}/train/export_gguf.sh", f"{WORK}/out/merged", OUT], env=env)
assert p.returncode == 0
# Q8_0 (тоже из f16) - вторым файлом в Output, для сравнения; Q4_K_M уже лежит как model.gguf
shutil.copy(f"{WORK}/gguf/model-Q8_0.gguf", f"{OUT}/model-Q8_0.gguf")
"""),
    code("""
# ---- проверка GGUF тем же llama-server b13075 (CPU), промпт - как в сервисе (build_messages без few-shot)
if TEST_GGUF:
    import time, csv, requests
    sys.path.insert(0, REPO)
    from app.tutor import build_messages, parse_answer
    bindir = f"{WORK}/gguf/llama-bin-{LLAMA_TAG}"
    server = f"{bindir}/llama-server"
    if not os.path.exists(server):
        print("llama-server релиза не найден (quantize собран из исходников) - пропускаю проверку")
    else:
        srv = subprocess.Popen([server, "-m", f"{OUT}/model.gguf", "--port", "8081", "-t", "4", "-c", "4096", "-lv", "4"],
                               env=dict(os.environ, LD_LIBRARY_PATH=bindir),
                               stdout=open(f"{WORK}/llama-server.log", "w"), stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                try:
                    if requests.get("http://127.0.0.1:8081/health", timeout=1).ok: break
                except Exception: pass
                time.sleep(1)
            rows = list(csv.DictReader(open(f"{REPO}/data/check.csv", encoding="utf-8")))
            for row in [next(r for r in rows if r["language"] == "ru"), next(r for r in rows if r["language"] == "kk")]:
                t = time.time()
                r = requests.post("http://127.0.0.1:8081/v1/chat/completions", timeout=120, json={
                    "messages": build_messages(row, []), "temperature": 0, "max_tokens": 256,
                    "chat_template_kwargs": {"enable_thinking": False}}).json()
                txt = r["choices"][0]["message"]["content"]
                print(f"[{row['language']}] {time.time() - t:.1f}s JSON={'ok' if parse_answer(txt) else 'BAD'}: {txt}")
        finally:
            srv.terminate()
        subprocess.run(f"grep -E 'print_info: (arch|n_layer|model type|file type)' {WORK}/llama-server.log", shell=True)
"""),
    code("""
# ---- итог: в Output model.gguf (Q4_K_M из f16) и model-Q8_0.gguf
for name in os.listdir(OUT):
    if name not in ("model.gguf", "model-Q8_0.gguf"):
        path = os.path.join(OUT, name)
        shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
subprocess.run(f"ls -la {OUT}; sha256sum {OUT}/*.gguf; du -h {OUT}/*.gguf", shell=True)
"""),
]

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True,
                   "language": "python", "sourceType": "notebook"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

if __name__ == "__main__":
    dst = ROOT / "kaggle" / "tutor-sft.ipynb"
    dst.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("->", dst)
