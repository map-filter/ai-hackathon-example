#!/usr/bin/env bash
# Запускает llama-server с моделью и HTTP-сервис репетитора на порту 8000.
set -euo pipefail

if [ ! -f "${MODEL_PATH}" ]; then
  if [ -n "${BASE_MODEL_PATH:-}" ] && [ -f "${BASE_MODEL_PATH}" ]; then
    echo "Нет ${MODEL_PATH} — запускаю базовую модель без дообучения (${BASE_MODEL_PATH})" >&2
    MODEL_PATH="${BASE_MODEL_PATH}"
  else
    echo "Нет модели ${MODEL_PATH}: положите GGUF-файл в models/model.gguf (см. README)" >&2
    exit 1
  fi
fi

LLAMA_BIN="${LLAMA_BIN:-/app/llama-server}"
command -v "${LLAMA_BIN}" >/dev/null 2>&1 || LLAMA_BIN="$(command -v llama-server)"

# Флаги подобраны замерами (speed/, 30 и 100 записей check.csv, лимиты Docker из ТЗ).
# Скорость упирается в декодирование (~27 ток/с на 4 ядрах), флаги её почти не меняют (в пределах шума ±2%),
# поэтому берём безопасный минимум, не зависящий от CPU и не меняющий ответы:
#   -c 2048     промпт (до ~200 ток.) + ответ (MAX_NEW_TOKENS=200) с запасом; меньше KV-кэш
#   -t/-tb      потоки генерации и префилла = LLAMA_THREADS (4 ядра по ТЗ)
# Проверено и отброшено: -np 1 (меняет 2 ответа из 100), -b/-ub, --cache-reuse, -fa, -ctk/-ctv q8_0 (меняет ответ),
# --prio, --poll, --cpu-strict (без выигрыша или хуже); --mlock/--no-mmap в read-only контейнере
# не стартуют за 60 с.
"${LLAMA_BIN}" -m "${MODEL_PATH}" --host 127.0.0.1 --port 8081 \
  -t "${LLAMA_THREADS}" -tb "${LLAMA_THREADS}" -c 2048 --log-disable &

# ждём, пока модель загрузится (лимит по ТЗ — 60 секунд)
for _ in $(seq 1 60); do
  curl -sf http://127.0.0.1:8081/health >/dev/null && break
  sleep 1
done

exec python3 -m uvicorn app.server:app --host 0.0.0.0 --port 8000
