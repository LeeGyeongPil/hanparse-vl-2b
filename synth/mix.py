"""새로 그린 쪽을 모두 넣고 나머지를 앞선 학습 자료에서 채워 학습 파일을 만든다 (D-017).

  PYTHONPATH=.:../hanparse-vl-2b python -m synth.mix --pages data/dpo_hard data/hard_b --base data/sft_d1 --out data/sft_h1 --total 5000
"""
from __future__ import annotations

import argparse, json, random
from pathlib import Path


def mix(new: list[dict], base: list[dict], total: int, seed: int) -> list[dict]:
    if len(new) > total or total - len(new) > len(base):
        raise SystemExit(f"수가 맞지 않음: 새 쪽 {len(new)}, 앞선 자료 {len(base)}, 전체 {total}")
    rng = random.Random(seed); rows = new + rng.sample(base, total - len(new)); rng.shuffle(rows)
    return rows


def main() -> None:
    from hanparse_vl.bench import PROMPTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", nargs="+", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--total", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=28)
    a = ap.parse_args()
    new = [{"messages": [{"role": "user", "content": PROMPTS["v4"]}, {"role": "assistant", "content": r["target_md"]}],
            "images": [str((Path(d) / r["image"]).resolve())]} for d in a.pages for r in map(json.loads, open(Path(d) / "train.jsonl"))]
    base = [json.loads(l) for l in open(Path(a.base) / "train.jsonl")]
    rows = mix(new, base, a.total, a.seed); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "valid.jsonl").write_text((Path(a.base) / "valid.jsonl").read_text())
    print(f"새 쪽 {len(new)} + 앞선 자료 {len(rows) - len(new)} = {len(rows)}줄 -> {out}")


if __name__ == "__main__":
    main()
