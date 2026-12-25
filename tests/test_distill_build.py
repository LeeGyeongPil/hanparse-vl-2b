from distill.build import match, overlap, squash


def test_match_reads_tables_and_ignores_desc_and_figures():
    layer = "인구 현황 구분 2024 2025 서울 10 20"
    md = ("# 인구 현황\n<table><tr><td>구분</td><td>2024</td><td>2025</td></tr><tr><td>서울</td><td>10</td><td>20</td></tr></table>"
          "<desc>서울이 가장 큽니다</desc><figure>로고 글자</figure>")
    assert match(md, layer) == (1.0, 1.0)


def test_match_catches_missing_and_extra_text():
    rec, pre = match("가나다라마", "가나다라마바사아자차")
    assert rec == 0.5 and pre == 1.0
    rec, pre = match("가나다라마바사아자차", "가나다라마")
    assert rec == 1.0 and pre == 0.5


def test_overlap_finds_same_text_despite_spacing():
    text = "".join(chr(0xAC00 + i) for i in range(200))
    assert overlap(" ".join(text), squash("앞글 " + text + " 뒷글")) == 1.0
    assert overlap(text, squash("전혀 다른 글")) == 0.0


def test_main_filters_and_mixes(tmp_path, monkeypatch):
    import json, sys
    from hanparse_vl import bench
    from distill import build
    dump = lambda p, rows: p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    monkeypatch.setattr(bench, "BL", tmp_path / "bench"); (tmp_path / "bench").mkdir()
    pages = [{"id": i, "ds": "ds_mois", "image": f"/{i}.png", "text": "가나다라마바사 2024"} for i in ("ok", "loop", "short")]
    (tmp_path / "bench/gt_t.json").write_text(json.dumps(pages))
    (tmp_path / "bench/gt_ev.json").write_text(json.dumps([{"id": "e", "elements": [{"type": "para", "text": "평가 글"}]}]))
    truth = tmp_path / "data/koocr/truth"; truth.mkdir(parents=True); (truth / "a.txt").write_text("정답 글")
    dump(truth.parent / "manifest.jsonl", [{"truth": {"type": "table_grid", "rows": [[{"text": "칸"}]]}}])
    pred = tmp_path / "pred"; pred.mkdir()
    for i, t in (("ok", "가나다라마바사 2024"), ("loop", "가나다라마바사 2024"), ("short", "가나")):
        (pred / f"{i}.md").write_text(t)
    dump(pred / "_stats.jsonl", [{"id": i, "loop_stop": i == "loop", "hit_max": False} for i in ("ok", "loop", "short")])
    base = tmp_path / "base"; base.mkdir()
    dump(base / "train.jsonl", [{"messages": [], "images": [f"b{k}"]} for k in range(9)]); dump(base / "valid.jsonl", [{"v": 1}])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["build", "--name", "t", "--pred", str(pred), "--base", str(base), "--out", "out",
                                      "--total", "6", "--sets", "ev"])
    build.main()
    rows = [json.loads(l) for l in open("out/train.jsonl")]
    assert len(rows) == 6 and sum(r["images"] == ["/ok.png"] for r in rows) == 2
    assert {json.loads(l)["id"]: json.loads(l)["drop"] for l in open(pred / "_filter.jsonl")} == {"ok": "", "loop": "되풀이", "short": "빠뜨림"}
