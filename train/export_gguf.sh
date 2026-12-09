#!/usr/bin/env bash
# HF-модель после merge -> GGUF для llama.cpp b13075 (та же версия, что в базовом образе).
#
#   bash train/export_gguf.sh <merged_dir> <out_dir>
#
# Шаги: convert_hf_to_gguf.py из тега b13075 -> model-f16.gguf -> llama-quantize -> Q8_0 и Q4_K_M
#       -> <out_dir>/model.gguf (копия кванта QUANT). Промежуточные файлы - в WORK_DIR, не в out_dir.
#
# Переменные (все необязательные):
#   QUANT=Q8_0            какой квант станет model.gguf (Q8_0 | Q4_K_M | F16)
#   QUANTS="Q8_0 Q4_K_M"  какие кванты собрать
#   OUTTYPE=f16           тип промежуточного GGUF из convert
#   CONVERT_ARGS=""       доп. аргументы convert_hf_to_gguf.py
#   LLAMA_TAG=b13075      тег llama.cpp; LLAMA_COMMIT - ожидаемый коммит тега
#   LLAMA_DIR             куда клонировать llama.cpp (по умолчанию $WORK_DIR/llama.cpp-$LLAMA_TAG)
#   QUANTIZE_BIN          готовый llama-quantize (иначе: PATH, /opt/llama/bin-dir, релиз b13075, сборка)
#   PYTHON=python3        интерпретатор для convert (нужны torch, transformers, numpy, sentencepiece)
#   WORK_DIR=/tmp/gguf-work
#   KEEP_QUANTS=0         1 = оставить model-Q8_0.gguf / model-Q4_K_M.gguf рядом с model.gguf
set -euo pipefail

MERGED_DIR="$(realpath "${1:?merged_dir}")"
OUT_DIR="$(realpath -m "${2:?out_dir}")"
QUANT="${QUANT:-Q8_0}"
QUANTS="${QUANTS:-Q8_0 Q4_K_M}"
OUTTYPE="${OUTTYPE:-f16}"
CONVERT_ARGS="${CONVERT_ARGS:-}"
LLAMA_TAG="${LLAMA_TAG:-b13075}"
LLAMA_COMMIT="${LLAMA_COMMIT:-c0bdc415ba4e845d6d26dc952148a2be50bd4201}"
WORK_DIR="${WORK_DIR:-/tmp/gguf-work}"
LLAMA_DIR="${LLAMA_DIR:-$WORK_DIR/llama.cpp-$LLAMA_TAG}"
PYTHON="${PYTHON:-python3}"
KEEP_QUANTS="${KEEP_QUANTS:-0}"
mkdir -p "$WORK_DIR" "$OUT_DIR"

log() { echo "[export_gguf] $*" >&2; }

# ---- 1. llama.cpp той же версии, что в образе
if [ ! -f "$LLAMA_DIR/convert_hf_to_gguf.py" ]; then
  log "clone llama.cpp $LLAMA_TAG -> $LLAMA_DIR"
  git clone -q --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi
got_commit="$(git -C "$LLAMA_DIR" rev-parse HEAD)"
if [ "$got_commit" != "$LLAMA_COMMIT" ]; then
  log "ОШИБКА: $LLAMA_DIR на коммите $got_commit, ожидался $LLAMA_COMMIT ($LLAMA_TAG)"
  exit 1
fi
log "llama.cpp $LLAMA_TAG @ $got_commit"

# ---- 2. HF -> GGUF (f16). gguf-py берётся из того же клона (convert сам кладёт его в sys.path)
F16="$WORK_DIR/model-${OUTTYPE^^}.gguf"
log "convert $MERGED_DIR -> $F16"
# shellcheck disable=SC2086
"$PYTHON" "$LLAMA_DIR/convert_hf_to_gguf.py" "$MERGED_DIR" --outtype "$OUTTYPE" --outfile "$F16" $CONVERT_ARGS

# ---- 3. llama-quantize
find_quantize() {
  local c out
  for c in "${QUANTIZE_BIN:-}" "$(command -v llama-quantize 2>/dev/null || true)" /opt/llama/bin-dir/llama-quantize \
           "$WORK_DIR/llama-bin-$LLAMA_TAG/llama-quantize" "$LLAMA_DIR/build/bin/llama-quantize"; do
    # --help у llama-quantize выходит с кодом 1, поэтому проверяем, что бинарник запустился и напечатал usage
    [ -n "$c" ] && [ -x "$c" ] || continue
    out="$(LD_LIBRARY_PATH="$(dirname "$c"):${LD_LIBRARY_PATH:-}" "$c" --help 2>&1 || true)"
    [[ "$out" == *usage* ]] && { echo "$c"; return 0; }
  done
  return 1
}
if ! QBIN="$(find_quantize)"; then
  # тот же готовый CPU-релиз, что ставится в базовый образ
  log "скачиваю релиз llama.cpp $LLAMA_TAG (ubuntu-x64)"
  tmp="$WORK_DIR/llama-rel-$LLAMA_TAG"; mkdir -p "$tmp"
  if curl -fsSL "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-bin-ubuntu-x64.tar.gz" \
       | tar xz -C "$tmp"; then
    q="$(find "$tmp" -type f -name llama-quantize | head -n1)"
    if [ -n "$q" ]; then
      chmod +x "$(dirname "$q")"/*
      ln -sfn "$(dirname "$q")" "$WORK_DIR/llama-bin-$LLAMA_TAG"
    fi
  fi
fi
if ! QBIN="$(find_quantize)"; then
  log "релиз не запустился, собираю llama-quantize из исходников (CPU)"
  command -v cmake >/dev/null || "$PYTHON" -m pip install -q cmake
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF >/dev/null
  cmake --build "$LLAMA_DIR/build" --target llama-quantize -j "$(nproc)" >/dev/null
  QBIN="$(find_quantize)"
fi
export LD_LIBRARY_PATH="$(dirname "$QBIN"):${LD_LIBRARY_PATH:-}"
log "llama-quantize: $QBIN"

declare -A FILES
FILES[${OUTTYPE^^}]="$F16"
for q in $QUANTS; do
  dst="$WORK_DIR/model-$q.gguf"
  log "quantize $q"
  "$QBIN" "$F16" "$dst" "$q" >"$WORK_DIR/quantize-$q.log" 2>&1 || { tail -20 "$WORK_DIR/quantize-$q.log"; exit 1; }
  FILES[$q]="$dst"
done

# ---- 4. итог
src="${FILES[$QUANT]:-}"
[ -n "$src" ] || { log "ОШИБКА: квант $QUANT не собран (QUANTS=$QUANTS)"; exit 1; }
cp -f "$src" "$OUT_DIR/model.gguf"
if [ "$KEEP_QUANTS" = "1" ]; then
  for q in $QUANTS; do cp -f "${FILES[$q]}" "$OUT_DIR/model-$q.gguf"; done
fi

arch="$("$PYTHON" - "$OUT_DIR/model.gguf" "$LLAMA_DIR/gguf-py" <<'EOF'
import sys
sys.path.insert(0, sys.argv[2])
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
f = r.fields
def s(k):
    x = f.get(k)
    return x.contents() if x is not None else None
print(f"arch={s('general.architecture')} blocks={s('qwen35.block_count')} ftype={s('general.file_type')} "
      f"tensors={len(r.tensors)} chat_template={'yes' if s('tokenizer.chat_template') else 'no'}")
EOF
)"
log "GGUF: $arch"
for f in "${FILES[@]}"; do
  awk -v n="$(basename "$f")" -v s="$(stat -c %s "$f")" 'BEGIN{printf "%-40s %8.1f MiB\n", n, s/1048576}' >&2
done
echo "model.gguf <- $(basename "$src")"
ls -l "$OUT_DIR/model.gguf"
sha256sum "$OUT_DIR/model.gguf"
