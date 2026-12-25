"""차례로 합치며 이어 학습한 LoRA 어댑터 여러 개를, 처음 원본에 바로 붙는 어댑터 하나로 이어 붙인다.

  python -m compress.combine_lora --adapters runs/b2_e05/step_0005027 runs/b2_e10/step_0005000 --base Qwen/Qwen3.5-2B --out <폴더>
  python -m compress.combine_lora --check <폴더> --model <원본 폴더> --merged <차례로 합친 모델 폴더>

W + s1·B1·A1 + s2·B2·A2 = W + s·[B1·s1/s | B2·s2/s]·[A1 ; A2] 이므로 순위를 더한 어댑터 하나와 같다(s = 마지막 어댑터의 배율).
차례로 합칠 때 중간 결과를 bf16 으로 반올림한 만큼만 다르며, --check 가 그 차이를 잰다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def combine(adapters: list[Path], base: str, out: Path) -> dict:
    import torch
    from safetensors.torch import load_file, save_file
    cfgs = [json.loads((a / "adapter_config.json").read_text()) for a in adapters]
    for c in cfgs:
        if c.get("use_rslora") or c.get("use_dora") or c.get("rank_pattern") or c.get("alpha_pattern") or c.get("bias", "none") != "none" or c.get("modules_to_save"):
            raise SystemExit("보통 LoRA(순위·배율이 하나인 것)만 이어 붙일 수 있습니다")
    if len({tuple(sorted(c["target_modules"])) for c in cfgs}) != 1:
        raise SystemExit("어댑터마다 대상 층이 다릅니다")
    scale = [c["lora_alpha"] / c["r"] for c in cfgs]; s = scale[-1]
    ts = [load_file(a / "adapter_model.safetensors") for a in adapters]
    if any(t.keys() != ts[0].keys() for t in ts):
        raise SystemExit("어댑터마다 텐서 이름이 다릅니다")
    res = {}
    for k in ts[0]:
        if ".lora_A." in k:
            res[k] = torch.cat([t[k].float() for t in ts], 0)
        elif ".lora_B." in k:
            res[k] = torch.cat([t[k].float() * (x / s) for t, x in zip(ts, scale)], 1)
        else:
            raise SystemExit(f"모르는 텐서: {k}")
    r = sum(c["r"] for c in cfgs)
    cfg = {**cfgs[-1], "r": r, "lora_alpha": s * r, "base_model_name_or_path": base, "inference_mode": True}
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in res.items()}, out / "adapter_model.safetensors", metadata={"format": "pt"})
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    return {"r": r, "lora_alpha": s * r, "tensors": len(res)}


def check(adapter: Path, model: Path, merged: Path) -> dict:
    """원본에 이 어댑터를 합친 가중치를, 차례로 합친 모델의 가중치와 층마다 견준다."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText
    kw = dict(dtype=torch.bfloat16, device_map={"": "cpu"})
    ref = AutoModelForImageTextToText.from_pretrained(merged, **kw).state_dict()
    raw = AutoModelForImageTextToText.from_pretrained(model, **kw)
    start = {k: v.clone() for k, v in raw.state_dict().items()}
    new = PeftModel.from_pretrained(raw, adapter).merge_and_unload().state_dict()
    assert new.keys() == ref.keys()
    same = tot = changed = 0; worst = (0.0, "")
    for k in ref:
        a, b, w = new[k], ref[k], start[k]
        same += int((a == b).sum()); tot += a.numel()
        move = float((b.float() - w.float()).norm())
        if move:
            changed += 1
            worst = max(worst, (float((a.float() - b.float()).norm()) / move, k))
        elif not torch.equal(a, b):
            raise SystemExit(f"학습하지 않은 층이 다릅니다: {k}")
    return {"same_values": round(same / tot, 5), "changed_tensors": changed, "worst_diff_over_learned_change": round(worst[0], 5), "worst_tensor": worst[1]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", nargs="+", type=Path)
    ap.add_argument("--base", default=""); ap.add_argument("--out", type=Path)
    ap.add_argument("--check", type=Path); ap.add_argument("--model", type=Path); ap.add_argument("--merged", type=Path)
    a = ap.parse_args()
    print(json.dumps(check(a.check, a.model, a.merged) if a.check else combine(a.adapters, a.base, a.out), ensure_ascii=False))


if __name__ == "__main__":
    main()
