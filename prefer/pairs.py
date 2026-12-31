"""뽑은 답을 정답과 채점해 (나은 답, 못한 답) 짝을 만든다 (D-014, E-012).

  PYTHONPATH=.:../hanparse-vl-2b python -m prefer.pairs --samples data/dpo1/samples.jsonl --out data/dpo1/pairs.jsonl

- 점수: 글자(그림 속 글자 포함, 설명 문장 제외) 일치율. 정답에 표가 있으면 글자와 표 TEDS 의 평균.
  정답에 수식($…$)이 있으면 거기에 수식 일치율을 평균에 더한다. $ 로 감싸지 않은 수식은 없는 것으로 본다(D-016).
- 못한 답: 가장 낮은 답. 나은 답: 가장 높은 답이 --good 이상이면 그 답, 아니면 정답 글.
- 두 점수의 차이가 --gap 보다 작은 쪽은 배울 것이 없으므로 뺀다.
"""
from __future__ import annotations

import argparse, collections, json, os, re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def read(md: str) -> tuple[str, list]:
    """(채점할 글자, 표들)."""
    from hanparse_vl import bench as b
    md = re.sub(r"\$\s*(-?[\d.,]+)\s*\$", r"\1", b.md_tables_to_html(b.DESC.sub("", md)))  # 숫자뿐인 $4$ 는 4 와 같게
    text = b.plain(b.FIG_INNER.sub(lambda m: "\n" + m.group(1) + "\n", md))
    tp = b.TableParser(); tp.feed(b.FIG.sub("", md))
    return text, [t for t in tp.tables if t]


def formulas(md: str) -> str:
    """$…$ 안의 글만 이은 것. 띄어쓰기는 보지 않고, 숫자뿐인 것은 $ 가 있으나 없으나 같게 본다."""
    ms = (re.sub(r"\s+", "", m) for m in re.findall(r"\$+([^$]+)\$+", md))
    return "|".join(m for m in ms if not re.fullmatch(r"-?[\d.,]+", m))


def reward(md: str, gt: str) -> float:
    from rapidfuzz import fuzz
    from rapidfuzz.distance import Levenshtein
    from hanparse_vl.bench import teds
    (pt, pred), (gtt, want) = read(md), read(gt)
    text = max(0.0, 1 - Levenshtein.distance(pt, gtt) / max(len(gtt), 1))
    got = [text]
    if formulas(gt):
        got.append(Levenshtein.normalized_similarity(formulas(md), formulas(gt)))
    if not want:
        return sum(got) / len(got)
    flat = lambda t: "".join(c[0] for row in t for c in row)
    scores, used = [], set()
    for g in want:
        cand = [(fuzz.ratio(flat(g), flat(p)), i) for i, p in enumerate(pred) if i not in used]
        if cand and max(cand)[0] > 30:
            i = max(cand)[1]; used.add(i); scores.append(teds(pred[i], g))
        else:
            scores.append(0.0)
    got.append(sum(scores) / len(scores))
    return sum(got) / len(got)


def choose(outs: list[dict], good: float, gap: float) -> dict | None:
    """outs 에는 score 가 있다. 짝을 만들 수 없으면 None."""
    best, worst = max(outs, key=lambda o: o["score"]), min(outs, key=lambda o: o["score"])
    use_gt = best["score"] < good or not best["ended"]
    top = 1.0 if use_gt else best["score"]
    if top - worst["score"] < gap:
        return None
    return {"chosen": None if use_gt else best, "rejected": worst, "gap": round(top - worst["score"], 4)}


def grade(line: str) -> dict:
    r = json.loads(line); memo = {}
    r["gt"] = r["gt"].replace("^'", "'")  # 처음 만든 쪽의 도함수 표기 g^'(x) 를 g'(x) 로 바로잡는다(D-016)
    for o in r["outs"]:
        if o["text"] not in memo:
            memo[o["text"]] = round(reward(o["text"], r["gt"]), 4)
        o["score"] = memo[o["text"]]
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--good", type=float, default=0.97)
    ap.add_argument("--gap", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(grade, open(a.samples), chunksize=2))
    st = collections.defaultdict(lambda: collections.Counter())
    with open(a.out, "w") as fh:
        for r in rows:
            s = st[r["src"]]; sc = [o["score"] for o in r["outs"]]
            s["pages"] += 1; s["greedy"] += sc[0]; s["best"] += max(sc); s["worst"] += min(sc); s["loop"] += any(o["loop"] for o in r["outs"])
            p = choose(r["outs"], a.good, a.gap)
            if not p:
                continue
            s["pairs"] += 1; s["gt_chosen"] += p["chosen"] is None
            keep = lambda o: {"ids": o["ids"], "ended": o["ended"], "score": o["score"]}
            fh.write(json.dumps({"id": r["id"], "src": r["src"], "image": r["image"], "gap": p["gap"], "gt": r["gt"],
                                 "chosen": keep(p["chosen"]) if p["chosen"] else None, "rejected": keep(p["rejected"])},
                                ensure_ascii=False) + "\n")
    for k, s in sorted(st.items()):
        n = s["pages"]
        print(f"{k}: {n}쪽 짝 {s['pairs']}(정답을 쓴 것 {s['gt_chosen']}) 탐욕 {s['greedy'] / n:.3f} 최고 {s['best'] / n:.3f} "
              f"최저 {s['worst'] / n:.3f} 되풀이 {s['loop']}쪽")
    print("짝 모두", sum(s["pairs"] for s in st.values()))


if __name__ == "__main__":
    main()
