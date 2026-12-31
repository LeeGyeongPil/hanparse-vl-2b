"""(나은 답, 못한 답) 짝으로 LoRA 를 DPO 학습한다. 8GB GPU 용 (D-014, E-012).

  PYTHONPATH=.:../hanparse-vl-2b python -m prefer.dpo_train --model <4비트로 올릴 바탕> --init-adapter <시작 어댑터> \
      --pairs data/dpo1/pairs.jsonl --out runs/b2_e12 --iters 500 --grad-accum 4 --learning-rate 1e-5

- 손실 = −log σ(β·[(logπ(나은) − logπ₀(나은)) − (logπ(못한) − logπ₀(못한))]) + --sft·(나은 답의 평균 교차 엔트로피).
  π₀ 는 시작 어댑터이고, 학습 전에 한 번 계산해 <out>/ref.jsonl 에 둔다.
- 두 답을 한꺼번에 올리지 않는다. 못한 답은 기울기 없이 먼저 재고, 나은 답과 못한 답을 차례로 역전파한다.
  기울기의 계수 β·σ(−z) 는 두 값으로 정해지므로 한꺼번에 계산한 것과 결과가 같다.
- 끝 표시는 스스로 끝낸 답(ended)에만 붙인다. 되풀이로 끊은 답에 붙이면 '여기서 끝내기'까지 벌하게 된다.
- 저장·이어하기는 torch_train 과 같은 모양(step_NNNNNNN/, state.pt)이다.
"""
from __future__ import annotations

import argparse, json, math, os, random, time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def dpo_weight(beta: float, lc: float, lr: float, rc: float, rr: float) -> tuple[float, float]:
    """(손실, 기울기 계수 β·σ(−z)). lc·lr = 지금 모델의 로그 확률 합, rc·rr = 시작 모델의 것."""
    z = beta * ((lc - rc) - (lr - rr))
    loss = math.log1p(math.exp(-z)) if z > -30 else -z
    return loss, beta / (1 + math.exp(min(z, 700)))


def encode_ids(proc, image: str, instruction: str, ans: list[int], max_pixels: int) -> dict:
    """torch_train.encode 와 같은 모양이되 답을 토큰 번호로 받는다."""
    import torch
    from PIL import Image
    from hanparse_vl.torch_train import prompt_text
    with Image.open(image) as im:
        img = im.convert("RGB")
    enc = proc(text=[prompt_text(proc, instruction)], images=[img], return_tensors="pt", max_pixels=max_pixels)
    n_prompt = enc["input_ids"].shape[1]
    a = torch.tensor([ans], dtype=enc["input_ids"].dtype)
    batch = {}
    for key, v in enc.items():
        if key in ("input_ids", "attention_mask"):
            continue
        if torch.is_tensor(v) and v.dim() == 2 and v.shape[1] == n_prompt:
            v = torch.cat([v, torch.zeros((1, len(ans)), dtype=v.dtype)], 1)
        batch[key] = v
    ids = torch.cat([enc["input_ids"], a], 1)
    batch.update(input_ids=ids, attention_mask=torch.ones_like(ids))
    return {"batch": batch, "n_prompt": n_prompt, "n": ids.shape[1]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--init-adapter", help="없으면 새 LoRA 로 시작(바탕 모델이 곧 시작 모델)")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, required=True)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--sft", type=float, default=1.0)
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=128)
    ap.add_argument("--max-pixels", type=int, default=4000000)
    ap.add_argument("--max-seq-length", type=int, default=7000)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=27)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    import torch
    from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    from hanparse_vl.bench import PROMPTS
    from hanparse_vl.torch_train import IM_END, TARGETS, lr_lambda, order

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "a")
    def emit(rec: dict) -> None:
        print(json.dumps(rec, ensure_ascii=False), flush=True); log.write(json.dumps(rec, ensure_ascii=False) + "\n"); log.flush()

    torch.manual_seed(a.seed); random.seed(a.seed)
    proc = AutoProcessor.from_pretrained(a.model)
    eos = proc.tokenizer.convert_tokens_to_ids(IM_END)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(a.model, quantization_config=bnb, dtype=torch.bfloat16,
                                                        device_map={"": 0}, attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.lora_rank, lora_alpha=a.lora_alpha, task_type="CAUSAL_LM", target_modules=TARGETS))
    def load(d: Path) -> None:
        res = set_peft_model_state_dict(model, load_file(str(d / "adapter_model.safetensors")))
        if getattr(res, "unexpected_keys", None) or any("lora_B" in n and not p.detach().any() for n, p in model.named_parameters()):
            raise SystemExit(f"어댑터가 맞지 않음: {d}")
    if a.init_adapter:
        load(Path(a.init_adapter))
    core, lossf = model.base_model.model, LigerFusedLinearCrossEntropyLoss(reduction="sum")

    def nll(image: str, ans: list[int]):
        """답 토큰의 음의 로그 확률 합."""
        it = encode_ids(proc, image, PROMPTS["v4"], ans, a.max_pixels)
        b = {k: v.to(0) for k, v in it["batch"].items()}; n = it["n_prompt"]
        h = core.model(**b).last_hidden_state[:, n - 1:-1, :]
        return lossf(core.lm_head.weight, h.reshape(-1, h.size(-1)), b["input_ids"][:, n:].reshape(-1))

    rows = []
    for l in open(a.pairs):
        r = json.loads(l)
        c = r["chosen"] or {"ids": proc.tokenizer(r["gt"], add_special_tokens=False)["input_ids"], "ended": True}
        full = lambda o: o["ids"] + ([eos] if o["ended"] else [])
        rows.append({"id": r["id"], "src": r["src"], "image": r["image"], "c": full(c), "r": full(r["rejected"])})

    model.train()
    ref_f = out / "ref.jsonl"
    ref = {x["id"]: x for x in map(json.loads, open(ref_f))} if ref_f.exists() else {}
    t0 = time.time()
    with open(ref_f, "a") as fh, torch.no_grad():
        for k, r in enumerate(rows):
            if r["id"] in ref:
                continue
            try:
                n = encode_ids(proc, r["image"], PROMPTS["v4"], [], a.max_pixels)["n"] + max(len(r["c"]), len(r["r"]))
                x = {"id": r["id"], "skip": n} if n > a.max_seq_length else \
                    {"id": r["id"], "c": -float(nll(r["image"], r["c"])), "r": -float(nll(r["image"], r["r"]))}
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); x = {"id": r["id"], "skip": -1}
            ref[r["id"]] = x; fh.write(json.dumps(x) + "\n"); fh.flush()
            if k % 100 == 0:
                emit({"event": "ref", "done": k + 1, "of": len(rows), "sec": round(time.time() - t0)})
    rows = [r for r in rows if "skip" not in ref[r["id"]]]
    if not rows:
        raise SystemExit("쓸 짝이 없음")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.learning_rate, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.warmup, a.iters, a.min_lr / a.learning_rate))
    step = pos = oom = 0
    if a.resume and (out / "state.pt").exists():
        st = torch.load(out / "state.pt", map_location="cpu", weights_only=False)
        load(out / f"step_{st['step']:07d}"); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step, pos, oom = st["step"], st["pos"], st["oom"]
    emit({"event": "start", "step": step, "pairs": len(rows), "skipped": len(ref) - len(rows), "args": vars(a)})
    torch.cuda.reset_peak_memory_stats()
    acc, t = [], time.time()
    while step < a.iters:
        r = rows[order(len(rows), a.seed, pos)]; pos += 1; rf = ref[r["id"]]
        try:
            with torch.no_grad():
                lr = -float(nll(r["image"], r["r"]))
            x = nll(r["image"], r["c"]); lc = -float(x)
            loss, w = dpo_weight(a.beta, lc, lr, rf["c"], rf["r"])
            ((w + a.sft / len(r["c"])) * x / a.grad_accum).backward()
            if w > 1e-6:
                (-w * nll(r["image"], r["r"]) / a.grad_accum).backward()
        except torch.cuda.OutOfMemoryError:
            oom += 1; acc = []; opt.zero_grad(set_to_none=True); x = None; torch.cuda.empty_cache()
            emit({"event": "oom", "pos": pos, "step": step}); continue
        acc.append((loss, (lc - rf["c"]) - (lr - rf["r"]), lc - rf["c"], lr - rf["r"], -lc / len(r["c"])))
        if len(acc) < a.grad_accum:
            continue
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        m = [sum(v) / len(acc) for v in zip(*acc)]; acc = []
        emit({"step": step, "dpo": round(m[0], 4), "margin": round(m[1], 2), "d_chosen": round(m[2], 2), "d_rejected": round(m[3], 2),
              "nll_chosen": round(m[4], 4), "lr": sched.get_last_lr()[0], "grad_norm": round(gn, 2), "sec": round(time.time() - t, 1),
              "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "pos": pos, "oom": oom}); t = time.time()
        if step % a.save_every == 0 or step == a.iters:
            d = out / f"step_{step:07d}"; model.save_pretrained(d)
            torch.save({"step": step, "pos": pos, "oom": oom, "opt": opt.state_dict(), "sched": sched.state_dict()}, out / "state.tmp")
            os.replace(out / "state.tmp", out / "state.pt"); emit({"event": "save", "step": step})
    emit({"event": "end", "step": step, "pos": pos, "oom": oom})


if __name__ == "__main__":
    main()
