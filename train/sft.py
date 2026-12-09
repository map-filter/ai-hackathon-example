"""Дообучение Qwen3.5-0.8B репетитором: LoRA на всех линейных слоях языковой части + merge.

Формат обучения = формат инференса сервиса (app/tutor.py):
  system    = prompts/system.txt (app.tutor.SYSTEM_PROMPT)
  user      = app.tutor.user_message(row)
  assistant = app.tutor.reference_json(row)
  шаблон    = chat template Qwen, add_generation_prompt=True, enable_thinking=False, без few-shot.
Loss считается только на токенах ответа ассистента (+ <|im_end|>).

Запуск:
  python train/sft.py --out /tmp/out                      # 1 GPU / CPU
  torchrun --nproc_per_node=2 train/sft.py --out /tmp/out # Kaggle T4 x2
Итог: <out>/adapter (LoRA), <out>/merged (полная модель HF для convert_hf_to_gguf.py).

Почему LoRA, а не полное SFT: T4 не умеет bf16, а полное SFT в fp16 с AdamW требует fp32-мастер-веса
и состояния оптимизатора (~16 байт на параметр, ~13-14 ГБ на 0.85B) + активации со словарём 248k:
на 16 ГБ T4 это на грани OOM. LoRA: базовые веса в fp32 (3.4 ГБ), обучаются только адаптеры,
матмулы в fp16 через autocast (GradScaler), запас по памяти большой и нет переполнений fp16 в весах.
"""

from __future__ import annotations

import argparse
import glob
import csv
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Промпт берём из кода сервиса: если его поменяют, обучение и инференс останутся одинаковыми.
from app.tutor import SYSTEM_PROMPT, reference_json, user_message  # noqa: E402

DEFAULTS = dict(
    model="Qwen/Qwen3.5-0.8B",
    revision=None,
    train_csv=str(ROOT / "data" / "train.csv"),
    synth_glob=str(ROOT / "data" / "synth" / "*.csv"),
    overrides_glob=str(ROOT / "data" / "overrides" / "*.csv"),
    epochs=3.0,
    lr=2e-4,
    lora_r=64,
    lora_alpha=128,
    lora_dropout=0.05,
    batch=8,
    grad_accum=2,
    max_len=1024,
    val_frac=0.05,
    warmup_frac=0.05,
    weight_decay=0.0,
    seed=42,
)

REQUIRED = ("language", "subject", "task", "correct_answer", "student_answer",
            "ref_diagnosis", "ref_hints", "ref_check")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULTS["model"], help="имя на HF или локальная папка")
    p.add_argument("--revision", default=DEFAULTS["revision"], help="коммит модели на HF (воспроизводимость)")
    p.add_argument("--train-csv", default=DEFAULTS["train_csv"])
    p.add_argument("--synth-glob", default=DEFAULTS["synth_glob"], help="доп. CSV той же схемы; '' = не брать")
    p.add_argument("--overrides-glob", default=DEFAULTS["overrides_glob"],
                   help="CSV id,ref_hints,ref_check: заменяют эталон у строк с этим id; '' = не брать")
    p.add_argument("--out", required=True, help="папка результатов: adapter/, merged/, metrics.json")
    p.add_argument("--epochs", type=float, default=DEFAULTS["epochs"])
    p.add_argument("--max-steps", type=int, default=-1, help=">0 переопределяет эпохи (дымовой тест)")
    p.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    p.add_argument("--lora-r", type=int, default=DEFAULTS["lora_r"])
    p.add_argument("--lora-alpha", type=int, default=DEFAULTS["lora_alpha"])
    p.add_argument("--lora-dropout", type=float, default=DEFAULTS["lora_dropout"])
    p.add_argument("--batch", type=int, default=DEFAULTS["batch"], help="на одно устройство")
    p.add_argument("--grad-accum", type=int, default=DEFAULTS["grad_accum"])
    p.add_argument("--max-len", type=int, default=DEFAULTS["max_len"], help="длиннее - выкидываем")
    p.add_argument("--val-frac", type=float, default=DEFAULTS["val_frac"])
    p.add_argument("--warmup-frac", type=float, default=DEFAULTS["warmup_frac"])
    p.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--limit", type=int, default=0, help=">0: взять только N строк (дымовой тест)")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--save-dtype", default="float32", choices=["float32", "bfloat16", "float16"],
                   help="dtype весов merged/ (convert_hf_to_gguf сам приведёт к f16)")
    p.add_argument("--sample-gen", type=int, default=3, help="сколько val-примеров сгенерировать после merge")
    p.add_argument("--no-merge", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------- данные

def load_rows(train_csv: str, synth_glob: str) -> tuple[list[dict], dict]:
    files = [train_csv] + (sorted(glob.glob(synth_glob)) if synth_glob else [])
    rows, stats = [], {}
    for path in files:
        n_ok = n_bad = 0
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if all((row.get(k) or "").strip() for k in REQUIRED) and \
                        any(s.strip() for s in row["ref_hints"].split(" | ")):
                    row["_src"] = Path(path).name
                    rows.append(row)
                    n_ok += 1
                else:
                    n_bad += 1
        stats[Path(path).name] = {"ok": n_ok, "skipped": n_bad}
    return rows, stats


def apply_overrides(rows: list[dict], overrides_glob: str) -> int:
    """Подменяет ref_hints/ref_check по id (переписанные эталоны для верных ответов ученика)."""
    if not overrides_glob:
        return 0
    over = {}
    for path in sorted(glob.glob(overrides_glob)):
        with open(path, encoding="utf-8", newline="") as f:
            for o in csv.DictReader(f):
                over[o["id"].strip()] = o
    n = 0
    for row in rows:
        o = over.get((row.get("id") or "").strip())
        if o:
            for k in ("ref_hints", "ref_check"):
                if (o.get(k) or "").strip():
                    row[k] = o[k].strip()
            n += 1
    return n


def build_example(tok, row: dict, max_len: int) -> dict | None:
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message(row)}]
    # Ровно тот же префикс, что llama-server строит в инференсе (enable_thinking=False).
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    answer = reference_json(row) + "<|im_end|>"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    ids = p_ids + a_ids
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [-100] * len(p_ids) + a_ids, "prompt": prompt}


class ListDataset:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collator(pad_id: int):
    import torch

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):  # правый паддинг: каузальной модели паддинг после текста не мешает
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            lab[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "attention_mask": att, "labels": lab}

    return collate


# ---------------------------------------------------------------- модель

def load_base(model_id: str, revision, dtype):
    """Qwen3.5 опубликована как image-text-to-text: грузим полный класс, чтобы merged/ сохранил
    исходную архитектуру Qwen3_5ForConditionalGeneration и имена весов (их понимает convert b13075)."""
    from transformers import AutoModelForImageTextToText

    return AutoModelForImageTextToText.from_pretrained(model_id, revision=revision, dtype=dtype)


def lora_targets(model, r: int) -> list[str]:
    """Все nn.Linear языковой части (без зрения и lm_head) с размерами не меньше r."""
    import torch.nn as nn

    names = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or "language_model" not in name:
            continue
        if min(mod.in_features, mod.out_features) < r:
            continue  # in_proj_a/in_proj_b GatedDeltaNet (выход = число голов) - LoRA там бессмысленна
        names.append(name)
    return names


def snapshot_dir(model_id: str, revision) -> Path:
    if Path(model_id).is_dir():
        return Path(model_id)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id, revision=revision))


def copy_non_weight_files(src: Path, dst: Path):
    """Конфиг, токенизатор, chat template, процессор - из исходного снапшота, как у базовой модели."""
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith((".safetensors", ".bin", ".pt", ".gguf")) \
                and f.name != "model.safetensors.index.json" and not f.name.startswith("."):
            shutil.copy2(f, dst / f.name)


def add_missing_tensors(src: Path, dst: Path) -> list[str]:
    """transformers не грузит MTP-голову (mtp.*), и save_pretrained её теряет. Базовая base.gguf в образе
    содержит её (qwen35.block_count=25, nextn_predict_layers=1), поэтому докладываем исходные тензоры,
    которых нет в merged/, отдельным файлом model-extra.safetensors: GGUF получится той же структуры."""
    import json as _json

    from safetensors import safe_open
    from safetensors.torch import save_file

    def keys_of(folder: Path) -> dict[str, str]:
        idx = folder / "model.safetensors.index.json"
        if idx.exists():
            return _json.loads(idx.read_text())["weight_map"]
        out = {}
        for f in sorted(folder.glob("model*.safetensors")):
            with safe_open(f, "pt") as h:
                out.update({k: f.name for k in h.keys()})
        return out

    have, orig = keys_of(dst), keys_of(src)
    missing = sorted(k for k in orig if k not in have)
    other = [k for k in missing if not k.startswith("mtp.")]
    if other:  # переименование весов при сохранении сломало бы merge: лучше упасть, чем подложить базу
        raise RuntimeError(f"в merged/ нет исходных тензоров (не MTP): {other[:5]}... всего {len(other)}")
    if not missing:
        return []
    tensors = {}
    for fname in sorted({orig[k] for k in missing}):
        with safe_open(src / fname, "pt") as h:
            for k in missing:
                if orig[k] == fname:
                    tensors[k] = h.get_tensor(k).contiguous()
    save_file(tensors, dst / "model-extra.safetensors", metadata={"format": "pt"})
    idx = dst / "model.safetensors.index.json"
    if idx.exists():
        data = _json.loads(idx.read_text())
        data["weight_map"].update({k: "model-extra.safetensors" for k in tensors})
        idx.write_text(_json.dumps(data, indent=2))
    return missing


# ---------------------------------------------------------------- main

def main():
    args = parse_args()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    cuda = torch.cuda.is_available()
    log = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")

    rows, src_stats = load_rows(args.train_csv, args.synth_glob)
    n_over = apply_overrides(rows, args.overrides_glob)
    log(f"overrides applied: {n_over}")
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    if args.limit:
        rows = rows[: args.limit]
    n_val = max(1, round(len(rows) * args.val_frac))
    val_rows, train_rows = rows[:n_val], rows[n_val:]

    def encode(rs):
        items, dropped = [], 0
        for r in rs:
            ex = build_example(tok, r, args.max_len)
            if ex is None:
                dropped += 1
            else:
                items.append(ex)
        return items, dropped

    train_items, drop_t = encode(train_rows)
    val_items, drop_v = encode(val_rows)
    lens = [len(x["input_ids"]) for x in train_items]
    log(f"источники: {json.dumps(src_stats, ensure_ascii=False)}")
    log(f"train={len(train_items)} val={len(val_items)} (выкинуто по длине {drop_t}+{drop_v}); "
        f"токенов в примере: ср {sum(lens) / len(lens):.0f}, макс {max(lens)}")
    ex0 = train_items[0]
    log("---- пример обучения (prompt | answer) ----")
    log(ex0["prompt"] + "|" + tok.decode([t for t in ex0["labels"] if t != -100]))
    log("-------------------------------------------")
    for it in train_items + val_items:
        it.pop("prompt", None)

    # fp32-база + fp16 autocast на GPU (T4 без bf16); на CPU всё в fp32
    model = load_base(args.model, args.revision, torch.float32)
    model.config.use_cache = False
    targets = lora_targets(model, args.lora_r)
    suffixes = sorted({t.rsplit(".", 1)[-1] for t in targets})
    log(f"LoRA r={args.lora_r} alpha={args.lora_alpha}: {len(targets)} слоёв, типы {suffixes}")
    lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      target_modules=targets, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    if args.grad_checkpointing:
        model.enable_input_require_grads()
    if rank == 0:
        model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(train_items) / (args.batch * args.grad_accum * world))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    warmup = int(total_steps * args.warmup_frac)
    log(f"шагов оптимизатора: {total_steps} (за эпоху {steps_per_epoch}, мировой размер {world}), warmup {warmup}")

    targs = TrainingArguments(
        output_dir=str(out / "trainer"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        fp16=cuda,
        bf16=False,
        gradient_checkpointing=args.grad_checkpointing,
        logging_steps=max(1, min(10, total_steps // 20 or 1)),
        eval_strategy="epoch" if args.max_steps <= 0 else "no",
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        ddp_find_unused_parameters=False,
        use_cpu=not cuda,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ListDataset(train_items),
                      eval_dataset=ListDataset(val_items), data_collator=make_collator(pad_id))
    t0 = time.time()
    train_res = trainer.train()
    train_sec = time.time() - t0
    eval_res = trainer.evaluate()
    log(f"обучение {train_sec / 60:.1f} мин; train_loss={train_res.training_loss:.4f}; "
        f"val_loss={eval_res.get('eval_loss')}")

    if not trainer.is_world_process_zero():
        return
    model = trainer.model
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    metrics = {"train_loss": train_res.training_loss, "val_loss": eval_res.get("eval_loss"),
               "train_minutes": round(train_sec / 60, 2), "train_examples": len(train_items),
               "val_examples": len(val_items), "steps": total_steps, "sources": src_stats,
               "args": vars(args)}
    if args.no_merge:
        (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
        return

    # ---- merge LoRA в базу и сохранение полной HF-модели
    merged = model.merge_and_unload()
    merged = merged.to(getattr(torch, args.save_dtype))
    mdir = out / "merged"
    if mdir.exists():
        shutil.rmtree(mdir)
    merged.save_pretrained(mdir, safe_serialization=True, max_shard_size="10GB")
    snap = snapshot_dir(args.model, args.revision)
    copy_non_weight_files(snap, mdir)
    extra = add_missing_tensors(snap, mdir)
    log(f"докладено из исходного чекпойнта (MTP): {len(extra)} тензоров")
    log(f"merged -> {mdir}: {sorted(p.name for p in mdir.iterdir())}")

    # ---- быстрая проверка: генерация на нескольких val-примерах (JSON валиден?)
    if args.sample_gen > 0:
        from app.tutor import parse_answer

        merged.eval().to("cuda" if cuda else "cpu").to(torch.float16 if cuda else torch.float32)
        merged.config.use_cache = True
        ok = 0
        for r in val_rows[: args.sample_gen]:
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message(r)}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(merged.device)
            with torch.no_grad():
                gen = merged.generate(**enc, max_new_tokens=256, do_sample=False)
            text = tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            ok += parse_answer(text) is not None
            log(f"[gen {r['language']}/{r['subject']}] {text[:400]}")
        metrics["sample_json_ok"] = f"{ok}/{min(args.sample_gen, len(val_rows))}"
        log(f"валидный JSON: {metrics['sample_json_ok']}")
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
