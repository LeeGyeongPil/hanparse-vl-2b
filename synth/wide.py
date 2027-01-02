"""synth.hard 에 없던 표 모양의 쪽을 그린다 (D-018): 빈칸·"-" 가 많은 넓은 표, 90도 돌아간 표, 내용이 빈 서식, 해마다 금액이
이어지는 가로 쪽, 나란한 현행·개정안 표, 세로로 길게 병합된 명단.

  PYTHONPATH=.:../hanparse-vl-2b python -m synth.wide html --out data/wide_a --n 1200 --prefix widea
  <Chromium 계열 브라우저> --headless --no-pdf-header-footer --print-to-pdf=pages.pdf pages.html
  PYTHONPATH=.:../hanparse-vl-2b python -m synth.wide render --out data/wide_a

- 규칙은 synth.hard 와 같다: 벤치마크의 글·숫자를 쓰지 않고, 표의 정답은 보이는 테두리를 따르며, 쪽 번호로 씨앗을 정한다.
- 가로 쪽의 절반쯤은 그림을 왼쪽으로 90도 돌려 낸다(글을 옆으로 눕혀 묶은 통계표).
"""
from __future__ import annotations

import random

from synth import hard
from synth.hard import DO, FONTS, GIVEN, ORG, SI, SURN, TOPIC, UNIT, cell, esc, grid_ok, num, parts, table_html, table_md

KINDS = (("dense", 28), ("turned", 22), ("form", 14), ("budget", 14), ("compare", 10), ("tall", 10))
LAND = {"turned", "budget", "form"}
ITEM = ["도로", "광장", "공원", "녹지", "하천", "주차장", "학교", "체육시설", "유수지", "공공청사", "주유소", "보육시설", "종교시설", "방송통신시설", "전기공급설비", "수도공급설비", "문화시설", "창고시설"]
ZONE = ["주거용지", "상업용지", "공원·녹지", "기반시설용지", "업무용지", "산업용지"]


def dash(r, p, f):
    return "-" if r.random() < p else f()


def dense(r):
    """왼쪽에 묶음 머리가 2~3단, 오른쪽은 좁은 숫자 칸이 잇달고 빈칸과 '-' 가 많다."""
    sub = r.randint(3, 5); steps = ["계"] + [f"{i}단계" for i in range(1, sub)]
    blocks = r.choice([["기정", "변경"], ["당초", "변경"], ["전년", "금년"]])
    ratio, n = r.random() < .6, r.randint(12, 22)
    w = len(steps)
    head1 = [cell("구분", 2, 2, True)] + [cell(f"{b} 면적(㎡)", 1, w, True) for b in blocks] + [cell("증감", 2, 1, True)]
    head2 = [cell(s, h=True) for _ in blocks for s in steps]
    if ratio:
        head1.append(cell("구성비(%)", 1, 2, True)); head2 += [cell(b, h=True) for b in blocks]
    head1.append(cell("비고", 2, 1, True))
    rows, pz, pe = [head1, head2], r.uniform(.2, .6), r.uniform(.3, .8)
    for g in parts(r, n, 2, 7):
        for k in range(g):
            row = [cell(r.choice(ZONE), g)] if k == 0 else []
            row.append(cell("소계" if k == 0 and g > 1 else r.choice(ITEM)))
            vals = [dash(r, 0 if i == 0 else pz, lambda: f"{r.uniform(40, 99999):,.1f}") for i in range(w)]
            for _ in blocks:
                row += [cell(v) for v in vals]
                if r.random() < .5:
                    vals = [v if v == "-" else f"{r.uniform(40, 99999):,.1f}" for v in vals]
            row.append(cell("" if r.random() < pe else f"{r.choice(['감)', '증)'])} {r.uniform(0, 900):.1f}"))
            if ratio:
                row += [cell(f"{r.uniform(0, 30):.1f}") for _ in blocks]
            row.append(cell("" if r.random() < pe else f"{r.randint(1, 20)}개소"))
            rows.append(row)
    return rows


def turned(r):
    """옆으로 눕힌 통계표: 머리 한 줄에 구간이 길게 이어지고 해마다 한 줄."""
    n, m = r.randint(10, 20), r.randint(6, 14)
    st = r.choice([1, 5, 10, 30, 50]); unit = r.choice(["", "세", "일", "개월"])
    y0 = r.randint(2000, 2016); cut = r.random() < .5
    rows = [[cell(r.choice(["연도", "구분"]), 2, 1, True), cell(r.choice(["경과 기간", "규모", "연령", "경과 후"]), 1, n, True)],
            [cell(f"{'+' if not unit else ''}{(i + 1) * st}{unit}", h=True) for i in range(n)]]
    base = r.uniform(5, 70)
    for y in range(m):
        k = n - (max(0, y - m + 4) * r.randint(2, 4) if cut else 0)
        rows.append([cell(f"{y0 + y}년")] + [cell(f"{base + r.uniform(-4, 4):.1f}" if i < k else "-") for i in range(n)])
    return rows


def form(r):
    """머리만 있고 내용 줄은 비어 있는 서식."""
    gs = parts(r, r.randint(8, 14), 1, 4)
    words = ["일련번호", "명칭", "코드", "용량", "단위", "비중(%)", "기준연도", "배출량", "증빙자료 번호", "개시일", "담당자", "주소", "연락처", "수량", "단가", "금액", "비고", "확인", "활동 구분", "월평균"]
    top = ["기본 정보", "시설 정보", "변동 내역", "용량 정보", "배출 정보", "신청 내용", "확인 사항", "산정 결과"]; r.shuffle(top)
    rows, no = [], 1
    if r.random() < .6:
        rows.append([cell(f"({no + i})", 1, g, True) for i, g in enumerate(gs)])
    rows.append([cell(top[i % 8], 1, g, True) if g > 1 else cell(r.choice(words), 2, 1, True) for i, g in enumerate(gs)])
    rows.append([cell(r.choice(words), h=True) for g in gs if g > 1 for _ in range(g)])
    if not rows[-1]:
        rows.pop(); rows[-1] = [dict(c, rs=1) for c in rows[-1]]
    for _ in range(r.randint(2, 7)):
        rows.append([cell(dash(r, .5, lambda: "")) if r.random() < .08 else cell() for _ in range(sum(gs))])
    return rows


def budget(r):
    """사업마다 두 해치 줄, 해마다의 금액. 지난 해와 먼 해는 '-'."""
    m, y0, n = r.randint(7, 11), r.randint(2008, 2020), r.randint(3, 7)
    rows = [[cell("회계 및 소관", 2, 1, True), cell("사업별", 2, 1, True), cell("계속비 총액", 2, 1, True), cell(r.choice(["계속비 연부액", "연도별 투자 계획"]), 1, m, True)],
            [cell(str(y0 + i), h=True) for i in range(m)]]
    acc = r.choice(["일반회계", "교통시설<br>특별회계", "환경개선<br>특별회계"])
    for k in range(n):
        a, b = sorted(r.sample(range(m + 1), 2)); first = [cell(acc, n * 3)] if k == 0 else []
        rows.append(first + [cell(f"{k + 1}. {r.choice(SI)[:-1]}~{r.choice(SI)[:-1]} {r.choice(['철도 건설', '도로 확장', '하수관 정비', '단지 조성'])}", css="text-align:left")] + [cell() for _ in range(m + 1)])
        v = [f"{r.randint(3, 900) * 1000:,}" if a <= i < b else "-" for i in range(m)]
        for d in (0, 1):
            rows.append([cell(f"{y0 + m - 3 + d} 예산"), cell(f"{r.randint(100, 9000) * 1000:,}")] + [cell(x) for x in v])
    return rows


def tall(r):
    """세로로 길게(최대 40줄) 병합된 묶음이 좌우로 나란한 명단."""
    n, no = r.randint(24, 40), r.randint(1, 500)
    cols = []
    for b in range(2):
        col = [[cell(str(no + b * n + y))] for y in range(n)]
        cut = [n] if r.random() < .6 else (lambda k: [k, n - k])(r.randint(5, n - 5))
        y = 0
        for g in cut:
            col[y].append(cell(r.choice(DO).replace("권", "<br>권"), g)); y += g
        y = 0
        for g in parts(r, n, 1, 5):
            col[y].append(cell(r.choice(SI), g)); y += g
        for y in range(n):
            col[y].append(cell(r.choice(SI)[:-1] + r.choice(ORG)))
        cols.append(col)
    return [[cell(h, h=True) for _ in range(2) for h in ("구분", "시·도", "시·군·구", "기관명")]] + [cols[0][y] + cols[1][y] for y in range(n)]


def compare(r, pool):
    """현행 | 개정안을 나란히. 한쪽에만 있는 항목은 <신 설>·<삭 제> 로 두 칸을 묶는다."""
    from hanparse_vl.examsynth import clause
    rows = [[cell("현행", 1, 2, True), cell("개정안", 1, 2, True)], [cell(h, h=True) for _ in range(2) for h in ("기관", "대상 정보")]]
    docs = ["가입 증명서", "자격 확인서", "이력 내역서", "납부 확인서", "진료 기록", "합격 증명서", "성적 증명서"]
    for _ in range(r.randint(6, 13)):
        o = r.choice(SI)[:-1] + r.choice(ORG) + f"({r.randint(1, 6)})"; a = r.choice(docs); u = r.random()
        b = "<br>".join(r.sample(docs, r.randint(1, 4)))
        if u < .35:
            rows.append([cell("<신 설>".replace("<", "〈").replace(">", "〉"), 1, 2), cell(o), cell(b)])
        elif u < .45:
            rows.append([cell(o), cell(a), cell("〈삭 제〉", 1, 2)])
        else:
            rows.append([cell(o), cell(a), cell(o), cell(a if u < .7 else b)])
    return rows


def page(kind, r, pool):
    from hanparse_vl.examsynth import clause
    h, md = [], []
    p = lambda t, css="": (h.append(f'<p style="{css}">{esc(t)}</p>'), md.append(t))
    say = lambda: p(r.choice(["○ ", "□ ", "- "]) + r.choice([t for t in pool if 30 < len(t) < 130]))
    rows = compare(r, pool) if kind == "compare" else {"dense": dense, "turned": turned, "form": form, "budget": budget, "tall": tall}[kind](r)
    assert grid_ok(rows), kind
    if r.random() < .75:
        p(r.choice([f"{r.randint(1, 9)}. {r.choice(TOPIC)}", f"{r.randint(1, 9)}-{r.randint(1, 9)}. {r.choice(TOPIC)}", f"{r.choice(SI)} {r.choice(TOPIC)}({r.randint(1, 3)})"]), "font-weight:bold;font-size:1.3em")
    if kind == "compare":
        say()
    if kind not in ("compare", "form") and r.random() < .7:
        p(f"(단위: {r.choice(UNIT)})", "text-align:right")
    head = r.choice(["#dde6f3", "#e8e8e8", "#fff", "#fff"])
    h.append(f'<div class="lines" style="--head:{head};--hc:#111">{table_html(rows)}</div>'); md.append(table_md(rows))
    if kind in ("compare", "dense") and r.random() < .6:
        for _ in range(r.randint(1, 3)):
            say()
    if r.random() < .4:
        p("* " + (clause(r, pool, 15, 60) or "잠정치"))
    land = " land" if kind in LAND else ""
    return (f'<div class="page{land}" style="font-family:{r.choice(FONTS)};font-size:{r.randint(12, 16)}px"><div class="fit">{"".join(h)}</div>'
            f'<div class="no">- {r.randint(1, 400)} -</div></div>'), "\n\n".join(md)


CSS = """@page land{size:1123px 794px;margin:0}.page.land{page:land;width:1123px;height:794px}.land .fit{height:670px}
"""


def turn(pid: str, kind: str) -> bool:
    """가로 쪽을 옆으로 눕혀 낼까. 돌려도 정답 글은 같다."""
    return kind == "turned" or kind == "budget" and random.Random("turn" + pid).random() < .3


if __name__ == "__main__":
    hard.KINDS, hard.CSS, hard.turn = KINDS, hard.CSS + CSS, turn
    hard.PAGE.update({k: (lambda r, pool, k=k: page(k, r, pool)) for k, _ in KINDS})
    hard.main()
