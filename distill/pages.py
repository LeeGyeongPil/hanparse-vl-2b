"""증류에 쓸 쪽 고르기: 받아 둔 원본 PDF 에서 학습·검증·시험에 쓰지 않은 쪽을 골라 이미지로 만든다 (D-006).

  PYTHONPATH=.:../hanparse-vl-2b python -m distill.pages --out data/ds_teach1 --name teach1 --asm 1000

- hanparse-vl 폴더에서 돌린다(data/raw_*, data/ds_* 를 읽는다). 결과는 <out>/img/*.png 와 data/bench/gt_<name>.json
  (vllm_run --set <name> 이 읽는 목록, 쪽마다 PDF 글자층을 함께 둔다).
- 문서 단위로 뺀다: 검증·시험 문서, 공개 벤치마크와 겹치는 문서. 데이터셋에 없는 문서는 같은 해시 규칙(split_of)으로 나눈다.
- 보도자료는 남은 쪽을 모두 쓰고, 국회 자료는 표 세로선이 많은 쪽부터 문서마다 --per-doc 쪽까지만 쓴다.
- 글자층이 거의 없거나(빈 쪽·스캔) 너무 긴 쪽은 뺀다: 선생 답을 글자층과 견주어 거르기 때문이다.
"""
from __future__ import annotations

import argparse, glob, json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SOURCES = {"ds_mois": ["raw_mois"], "ds_asm": ["raw_asm", "raw_asm_ext"]}
MIN_CHARS, MAX_CHARS = 60, 4500


def n_chars(s: str) -> int:
    return sum(not c.isspace() for c in s)


def usable(chars: int) -> bool:
    return MIN_CHARS <= chars <= MAX_CHARS


def is_vrule(left: float, bottom: float, right: float, top: float) -> bool:
    """표의 세로선인가: 가늘고 한 줄 높이(8pt)보다 길다. 따옴표·점선·머리글 가로선은 세지 않는다."""
    return right - left < 2 and top - bottom > 8


def pick(rows: list[dict], limit: int, per_doc: int) -> list[dict]:
    """세로선이 많은 쪽부터(4개 이상), 문서마다 per_doc 쪽까지, 모두 limit 쪽."""
    out, used = [], {}
    for r in sorted(rows, key=lambda r: (-r["lines"], r["id"])):
        if len(out) >= limit:
            break
        if r["lines"] >= 4 and used.get(r["doc"], 0) < per_doc:
            used[r["doc"]] = used.get(r["doc"], 0) + 1
            out.append(r)
    return out


def scan(job: tuple) -> list[dict]:
    """문서 하나에서 아직 안 쓴 쪽마다 글자층과 선 개수."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw
    ds, doc, path, have = job
    out = []
    try:
        pdf = pdfium.PdfDocument(path)
    except pdfium.PdfiumError:
        return out
    for i in range(len(pdf)):
        if i + 1 in have:
            continue
        page = pdf[i]
        text = page.get_textpage().get_text_bounded()
        if usable(n_chars(text)):
            lines = sum(is_vrule(*o.get_bounds()) for o in page.get_objects(max_depth=2) if o.type == raw.FPDF_PAGEOBJ_PATH)
            out.append({"id": f"{doc}_p{i + 1}", "ds": ds, "doc": doc, "page": i + 1, "pdf": path, "lines": lines, "text": text})
    return out


def render(job: tuple) -> None:
    import pypdfium2 as pdfium
    path, pages = job
    pdf = pdfium.PdfDocument(path)
    for no, out in pages:
        if not os.path.exists(out):
            pdf[no - 1].render(scale=2).to_pil().convert("RGB").save(out)


def main() -> None:
    from hanparse_vl.dataset import split_of
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--asm", type=int, default=1000, help="국회 자료에서 고를 쪽 수")
    ap.add_argument("--per-doc", type=int, default=15)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    overlap = {os.path.basename(l.split("\t")[1]) for l in open("data/raw_mois_koocr_overlap.tsv") if "\t" in l}
    jobs, seen = [], set()
    for ds, raws in SOURCES.items():
        split, have = {}, {}
        for s in ("train", "val", "test"):
            for l in open(f"data/{ds}/{s}.jsonl"):
                r = json.loads(l)
                split[str(r["doc"])] = s
                have.setdefault(str(r["doc"]), set()).add(r["page"])
        for r in raws:
            for f in sorted(glob.glob(f"data/{r}/*/doc.pdf")):
                doc = os.path.basename(os.path.dirname(f))
                if (ds, doc) not in seen and doc not in overlap and split.get(doc, split_of(doc)) == "train":
                    seen.add((ds, doc))  # 같은 문서가 두 폴더에 있다
                    jobs.append((ds, doc, f, have.get(doc, set())))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for part in ex.map(scan, jobs, chunksize=4) for r in part]
        mois, asm = ([r for r in rows if r["ds"] == d] for d in SOURCES)
        chosen = mois + pick(asm, a.asm, a.per_doc)
        img = Path(a.out, "img").resolve(); img.mkdir(parents=True, exist_ok=True)
        by_pdf: dict[str, list] = {}
        for r in chosen:
            r["image"] = str(img / f"{r['id']}.png")
            by_pdf.setdefault(r["pdf"], []).append((r["page"], r["image"]))
        list(ex.map(render, by_pdf.items(), chunksize=4))
    Path(f"data/bench/gt_{a.name}.json").write_text(json.dumps(chosen, ensure_ascii=False))
    ln = sorted(r["lines"] for r in chosen if r["ds"] == "ds_asm")
    print(f"docs {len(jobs)} | 후보 mois {len(mois)} asm {len(asm)} | 고름 {len(chosen)} (asm {len(ln)}, 문서 "
          f"{len({r['doc'] for r in chosen if r['ds'] == 'ds_asm'})}, 선 최소 {ln[0] if ln else 0} 중앙 {ln[len(ln) // 2] if ln else 0})")


if __name__ == "__main__":
    main()
