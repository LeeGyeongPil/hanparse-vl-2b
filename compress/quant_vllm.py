"""합친 모델(bf16)을 vLLM 이 읽는 형식(compressed-tensors)으로 줄인다 — 4비트가 하한.

  PYTHONPATH=<hanparse-vl>:. python -m compress.quant_vllm --model <합친 모델> --out <폴더> --scheme gptq-w4-mlp \
      --calib <sft 폴더>/train.jsonl --image-root <hanparse-vl> --samples 128

- 보정: 학습 쪽에서 씨앗으로 고른 --samples 장을 [쪽 이미지, 지시문, 정답] 그대로 흘려 본다. 검증·평가 쪽은 쓰지 않는다.
- 이미지 인코더·출력층·임베딩은 어느 방식에서나 bf16 그대로 둔다.
"""
from __future__ import annotations

import argparse, json, os, random, time
from pathlib import Path

KEEP = ["lm_head", "re:.*embed_tokens", "re:.*visual.*", "re:.*mtp.*"]
SMALL_LINEAR = [r"re:.*linear_attn\.(conv1d|in_proj_a|in_proj_b)$"]  # 크기가 작고 상태 갱신에 민감한 층
# 이름 → (방법, 비트 방식, 줄이지 않을 층)
SCHEMES = {
    "fp8": ("rtn", "FP8_BLOCK", KEEP + SMALL_LINEAR),
    "gptq-w8": ("gptq", "W8A16", KEEP + SMALL_LINEAR),
    "gptq-w4-mlp": ("gptq", "W4A16", KEEP + ["re:.*attn.*"]),
    "gptq-w4-all": ("gptq", "W4A16", KEEP + SMALL_LINEAR),
    "awq-w4-mlp": ("awq", "W4A16", KEEP + ["re:.*attn.*"]),
    "awq-w4-all": ("awq", "W4A16", KEEP + SMALL_LINEAR),
    "rtn-w4-all": ("rtn", "W4A16", KEEP + SMALL_LINEAR),
}


def pick(rows: list[dict], n: int, seed: int) -> list[dict]:
    """씨앗으로 섞어 앞에서 n 장. 같은 이미지는 한 번만."""
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    seen, out = set(), []
    for r in rows:
        k = r["images"][0]
        if k in seen:
            continue
        seen.add(k); out.append(r)
        if len(out) == n:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--scheme", required=True, choices=sorted(SCHEMES))
    ap.add_argument("--calib"); ap.add_argument("--image-root", default=".")
    ap.add_argument("--samples", type=int, default=128); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=4096); ap.add_argument("--dampening", type=float, default=0.01)
    a = ap.parse_args()
    method, scheme, ignore = SCHEMES[a.scheme]
    if method != "rtn" and not a.calib:
        raise SystemExit("보정이 필요한 방식이라 --calib 가 있어야 한다")
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import torch
    from llmcompressor import oneshot
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16)
    proc = AutoProcessor.from_pretrained(a.model)
    kw, used = {}, 0
    if method == "rtn":
        from llmcompressor.modifiers.quantization import QuantizationModifier
        recipe = QuantizationModifier(targets="Linear", scheme=scheme, ignore=ignore)
    else:
        if method == "gptq":
            from llmcompressor.modifiers.gptq import GPTQModifier
            recipe = GPTQModifier(targets="Linear", scheme=scheme, ignore=ignore, dampening_frac=a.dampening)
        else:
            from llmcompressor.modifiers.quantization import QuantizationModifier
            from llmcompressor.modifiers.transform.awq import AWQModifier
            recipe = [AWQModifier(), QuantizationModifier(targets="Linear", scheme=scheme, ignore=ignore)]
        from hanparse_vl.torch_train import IM_END, encode
        eos = proc.tokenizer.convert_tokens_to_ids(IM_END)
        rows = [json.loads(ln) for ln in open(a.calib)]
        items = []
        for r in pick(rows, a.samples * 3, a.seed):  # 길이 한도를 넘는 쪽을 건너뛸 여유
            r = {**r, "images": [str(Path(a.image_root) / r["images"][0])]}
            it = encode(proc, r, eos, a.max_len)
            if "skip" not in it:
                items.append(it["batch"])
            if len(items) == a.samples:
                break
        used = len(items)
        kw = dict(dataset=torch.utils.data.DataLoader(items, batch_size=None), num_calibration_samples=used,
                  max_seq_length=a.max_len, pipeline="sequential")
    oneshot(model=model, recipe=recipe, **kw)
    model.save_pretrained(a.out, save_compressed=True); proc.save_pretrained(a.out)
    size = sum(f.stat().st_size for f in Path(a.out).glob("*.safetensors"))
    info = {"scheme": a.scheme, "samples": used, "seed": a.seed, "bytes": size, "sec": round(time.time() - t0),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None}
    (Path(a.out) / "compress_info.json").write_text(json.dumps(info) + "\n")
    print("[quant]", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
