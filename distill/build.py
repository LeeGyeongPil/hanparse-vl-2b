"""선생(4B)이 만든 답을 PDF 글자층과 견주어 거르고, 정답 자료와 섞어 학습 파일을 만든다 (D-006).

  PYTHONPATH=.:../hanparse-vl-2b python -m distill.build --name teach1 --pred data/bench/pred/vllm__e027_teach1 \
      --base data/sft_v10k --out data/sft_d1 --repeat 2 --total 5000

- 버리는 쪽: 되풀이로 멈춤, 길이 한도, 글자층과 글자가 맞지 않음(recall·precision < --min-match), 평가 세트 글과 겹침.
- 글자 비교는 순서를 보지 않는다(글자 개수). 다단·표에서 글자층의 순서가 읽는 순서와 다르기 때문이다.
"""
from __future__ import annotations

import argparse, collections, json, random, re, unicodedata
from pathlib import Path


def letters(s: str) -> collections.Counter:
    """글자·숫자만 센다. 문장부호와 글머리표는 글꼴 전용 기호가 섞여 견줄 수 없다."""
    return collections.Counter(c for c in unicodedata.normalize("NFKC", s) if c.isalnum())


def plain(md: str, figures: bool) -> str:
    """답에서 태그를 뺀 글. figures 가 아니면 그림 속 글자도 뺀다. 설명 문장은 늘 뺀다."""
    md = re.sub(r"<desc>.*?</desc>", " ", md, flags=re.S)
    if not figures:
        md = re.sub(r"<figure>.*?</figure>", " ", md, flags=re.S)
    return re.sub(r"<[^>]+>", " ", md)


def match(md: str, layer: str) -> tuple[float, float]:
    """(빠뜨리지 않은 비율, 더 쓰지 않은 비율). 그림 속 글자는 글자층에 있을 수도 없을 수도 있어 유리한 쪽으로 본다."""
    ref, full, body = letters(layer), letters(plain(md, True)), letters(plain(md, False))
    recall = sum((ref & full).values()) / max(1, sum(ref.values()))
    precision = sum((ref & body).values()) / max(1, sum(body.values()))
    return recall, precision


def squash(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", s) if c.isalnum())


def overlap(text: str, corpus: str, n: int = 40) -> float:
    """글을 n 글자씩 끊은 조각 가운데 평가 글에 그대로 있는 비율."""
    t = squash(text)
    parts = [t[i:i + n] for i in range(0, len(t) - n + 1, n)] or ([t] if t else [])
    return sum(p in corpus for p in parts) / max(1, len(parts))


def eval_text(sets: list[str], truth: Path) -> str:
    """평가 세트의 정답 글을 모두 이은 문자열. KoOCR 정답은 목록이 아니라 truth 폴더에 있다."""
    from hanparse_vl.bench import gt_file
    texts = []
    for s in sets:
        for pg in json.load(open(gt_file(s))):
            texts.append(json.dumps(pg.get("elements", []), ensure_ascii=False))
    files = [p for p in truth.rglob("*") if p.is_file()]
    if not files:
        raise SystemExit(f"KoOCR 정답 글이 없음: {truth}")
    texts += [p.read_text(encoding="utf-8", errors="ignore") for p in files]
    for l in open(truth.parent / "manifest.jsonl"):  # 표 분야의 정답은 목록 안의 칸 구조에 있다
        t = json.loads(l).get("truth")
        if isinstance(t, dict) and "rows" in t:
            texts.append(" ".join(c.get("text", "") for row in t["rows"] for c in row))
    return "\n".join(squash(re.sub(r"<[^>]+>", " ", t)) for t in texts)


def main() -> None:
    from hanparse_vl.bench import PROMPTS, gt_file
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--total", type=int, default=5000)
    ap.add_argument("--min-match", type=float, default=0.95)
    ap.add_argument("--sets", nargs="+", default=["asm", "test_mois", "dev_mois"])
    ap.add_argument("--seed", type=int, default=10)
    a = ap.parse_args()
    pred = Path(a.pred)
    stats = {}
    for l in open(pred / "_stats.jsonl"):
        r = json.loads(l); stats[r["id"]] = r
    evals = eval_text(a.sets, Path("data/koocr/truth"))
    why, keep = collections.Counter(), []
    log = open(pred / "_filter.jsonl", "w")
    for pg in json.load(open(gt_file(a.name))):
        f = pred / f"{pg['id']}.md"
        if not f.exists() or pg["id"] not in stats:
            why["답 없음"] += 1; continue
        md, st = f.read_text().strip(), stats[pg["id"]]
        rec, pre = match(md, pg["text"])
        hit = overlap(plain(md, True), evals)
        reason = ("되풀이" if st["loop_stop"] else "길이 한도" if st["hit_max"] else "빠뜨림" if rec < a.min_match
                  else "더 씀" if pre < a.min_match else "평가 글과 겹침" if hit >= 0.2 else "")
        log.write(json.dumps({"id": pg["id"], "ds": pg["ds"], "recall": round(rec, 4), "precision": round(pre, 4),
                              "eval_hit": round(hit, 3), "drop": reason}, ensure_ascii=False) + "\n")
        why[reason or f"남김 {pg['ds']}"] += 1
        if not reason:
            keep.append({"messages": [{"role": "user", "content": PROMPTS["v4"]}, {"role": "assistant", "content": md}],
                         "images": [pg["image"]]})
    rng = random.Random(a.seed)
    base = [json.loads(l) for l in open(Path(a.base) / "train.jsonl")]
    n_base = max(0, a.total - len(keep) * a.repeat)
    rows = keep * a.repeat + rng.sample(base, min(n_base, len(base)))
    rng.shuffle(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "valid.jsonl").write_text((Path(a.base) / "valid.jsonl").read_text())
    print(dict(why)); print(f"선생 쪽 {len(keep)} × {a.repeat} + 정답 쪽 {len(rows) - len(keep) * a.repeat} = {len(rows)}줄 -> {out}")


if __name__ == "__main__":
    main()
