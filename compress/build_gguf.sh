#!/bin/bash
# 합친 모델(bf16) → GGUF bf16 · 이미지 인코더 · 중요도 행렬 · Q8_0/Q6_K/Q5_K_M/Q4_K_M (4비트가 하한)
# 사용: LLAMA=<llama.cpp 폴더> PY=<변환용 python> bash build_gguf.sh <합친 모델 폴더> <출력 앞 이름> [보정 글 파일]
set -euo pipefail
src=$1; out=$2; calib=${3:-}; B=$LLAMA/build/bin
[ -f "$out-bf16.gguf" ]        || CUDA_VISIBLE_DEVICES= "$PY" "$LLAMA/convert_hf_to_gguf.py" "$src" --outtype bf16 --outfile "$out-bf16.gguf"
[ -f "$out-mmproj-bf16.gguf" ] || CUDA_VISIBLE_DEVICES= "$PY" "$LLAMA/convert_hf_to_gguf.py" "$src" --mmproj --outtype bf16 --outfile "$out-mmproj-bf16.gguf"
im=()
if [ -n "$calib" ]; then
  [ -f "$out-imatrix.gguf" ] || "$B/llama-imatrix" -m "$out-bf16.gguf" -f "$calib" -o "$out-imatrix.gguf" -ngl 99 -c 2048 -b 2048 --parse-special --no-ppl
  im=(--imatrix "$out-imatrix.gguf")
fi
for q in Q8_0 Q6_K Q5_K_M Q4_K_M; do
  f=$out-$q.gguf
  if [ -n "$calib" ] && [ "$q" != Q8_0 ]; then f=$out-$q-imat.gguf; fi
  [ -f "$f" ] && continue
  if [ "$q" = Q8_0 ]; then "$B/llama-quantize" "$out-bf16.gguf" "$f" "$q"; else "$B/llama-quantize" "${im[@]}" "$out-bf16.gguf" "$f" "$q"; fi
done
ls -l "$out"-*
