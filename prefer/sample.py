"""쪽마다 답을 여러 개 뽑는다: 탐욕 1개 + 온도를 준 표본 n 개 (D-014, E-012).

  PYTHONPATH=.:../hanparse-vl-2b python -m prefer.sample --model <합친 모델> --out data/dpo1/samples.jsonl \
      --src data/dpo_tsyn/train.jsonl:350 data/ds_mois/train.jsonl:350:table ... --n 4 --temperature 0.7

- hanparse-vl 폴더에서 돌린다. --src 는 `쪽 파일:쪽 수[:조건]` 이고 조건은 table(정답에 표가 있는 쪽만) 이다.
  쪽 파일은 학습 분할(train.jsonl)만 받는다. 평가 쪽이 섞이지 않게 하기 위해서다.
- 되풀이가 시작된 답은 그 자리에서 끊고 끝 표시가 없는 답(ended=false)으로 적는다. 학습할 때도 끝 표시를 붙이지 않는다.
- 이미 뽑은 쪽은 건너뛴다(이어하기).
"""
from __future__ import annotations

import argparse, hashlib, json, time
from pathlib import Path


def pick(rows: list[dict], n: int, cond: str = "", max_chars: int = 5500) -> list[dict]:
    """조건에 맞는 쪽을 id 해시 순으로 n 개."""
    ok = [r for r in rows if r["target_md"].strip() and len(r["target_md"]) <= max_chars
          and (cond != "table" or "<table" in r["target_md"])]
    return sorted(ok, key=lambda r: hashlib.sha1(("dpo:" + r["id"]).encode()).hexdigest())[:n]


def parse_src(spec: str) -> tuple[Path, int, str]:
    parts = spec.split(":")
    p = Path(parts[0])
    if p.name != "train.jsonl":
        raise SystemExit(f"학습 분할만 쓴다: {p}")
    return p, int(parts[1]), parts[2] if len(parts) > 2 else ""


def cut_at_loop(tok, ids: list[int], every: int = 64) -> tuple[list[int], bool]:
    """vllm_run.loop_cut 과 같은 지점에서 되풀이를 찾아, 그 지점까지의 토큰을 준다."""
    from hanparse_vl.loop import tail_char_loop, tail_loop
    for k in range(every, len(ids) + 1, every):
        t = tok.decode(ids[:k], skip_special_tokens=True)
        if tail_loop(t) or tail_char_loop(t):
            return ids[:k], True
    return ids, False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=5000)
    ap.add_argument("--limit", type=int, default=0, help="시험용: 앞에서 이만큼만")
    ap.add_argument("--kv-gib", type=float, default=2.5)
    ap.add_argument("--max-num-seqs", type=int, default=10)
    a = ap.parse_args()
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from hanparse_vl.bench import PROMPTS
    from hanparse_vl.torch_train import prompt_text

    pages = []
    for spec in a.src:
        p, n, cond = parse_src(spec)
        got = pick([json.loads(l) for l in open(p)], n, cond)
        print(f"[sample] {spec}: {len(got)}쪽", flush=True)
        for r in got:
            img = Path(r["image"]); img = img if img.is_absolute() else (p.parent / img if (p.parent / img).exists() else img)
            pages.append({"id": r["id"], "src": p.parent.name, "image": str(img.resolve()), "gt": r["target_md"]})
    pages.sort(key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())  # 앞부분만 봐도 구성이 고르게
    pages = pages[: a.limit or None]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    todo = [r for r in pages if r["id"] not in done]
    print(f"[sample] 모두 {len(pages)}쪽, 남은 {len(todo)}쪽", flush=True)
    if not todo:
        return
    llm = LLM(model=a.model, quantization="fp8", max_model_len=9728, max_num_seqs=a.max_num_seqs, enforce_eager=True,
              gpu_memory_utilization=0.85, kv_cache_memory_bytes=int(a.kv_gib * 2**30), max_num_batched_tokens=4096,
              limit_mm_per_prompt={"image": 1}, mm_processor_kwargs={"max_pixels": 4000000}, seed=0)
    tok = llm.get_tokenizer()
    prompt = prompt_text(AutoProcessor.from_pretrained(a.model), PROMPTS["v4"])
    greedy = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    t0 = time.time()
    for i in range(0, len(todo), 8):
        part = todo[i:i + 8]
        reqs, sps = [], []
        for k, r in enumerate(part):
            with Image.open(r["image"]) as im:
                req = {"prompt": prompt, "multi_modal_data": {"image": im.convert("RGB")}}
            reqs += [req, req]
            sps += [greedy, SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens, seed=i + k)]
        res = llm.generate(reqs, sps, use_tqdm=False)
        with open(out, "a") as fh:
            for k, r in enumerate(part):
                outs = []
                for kind, o in [("greedy", res[2 * k].outputs[0])] + [("sample", o) for o in res[2 * k + 1].outputs]:
                    ids, looped = cut_at_loop(tok, [t for t in o.token_ids if t != tok.eos_token_id])
                    outs.append({"kind": kind, "ids": ids, "loop": looped, "ended": o.finish_reason == "stop" and not looped,
                                 "text": tok.decode(ids, skip_special_tokens=True)})
                fh.write(json.dumps({**r, "outs": outs}, ensure_ascii=False) + "\n")
        print(f"[sample] {i + len(part)}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print("[sample] done", flush=True)


if __name__ == "__main__":
    main()
