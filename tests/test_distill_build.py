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
