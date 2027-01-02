"""2B 가 실제로 크게 틀리는 모양의 쪽을 그린다 (D-016): 계단 모양 머리의 통계표, 좌우로 나란한 명단 표, 여러 열이 따로
병합된 표, 칸마다 두 줄인 넓은 표, 지문 상자 안에 그림이 낀 2단 문제지, 수식이 있는 수학 문제지.

  PYTHONPATH=.:../hanparse-vl-2b python -m synth.hard html --out data/dpo_hard --n 900      # pages.html + pages.jsonl
  <Chromium 계열 브라우저> --headless --no-pdf-header-footer --print-to-pdf=pages.pdf pages.html
  PYTHONPATH=.:../hanparse-vl-2b python -m synth.hard render --out data/dpo_hard           # img/*.png + train.jsonl

- 벤치마크의 글·숫자는 쓰지 않는다. 배치와 표기만 흉내 내고, 글은 학습 분할의 보도자료·회의록 문단, 이름과 숫자는 무작위다.
- 글자가 쪽을 넘치면 브라우저 안에서 글자 크기를 줄이고, 그래도 넘치면 그 쪽은 버린다(BADPAGE).
- 표의 정답은 보이는 테두리를 따른다. 수식은 $…$ 안의 LaTeX 로 쓴다. 문제지 머리글과 쪽 번호는 정답에 넣지 않는다(examsynth 와 같음).
- 쪽 번호로 씨앗을 정하므로 다시 만들어도 같다.
"""
from __future__ import annotations

import argparse, hashlib, html, json, random, re
from pathlib import Path

KINDS = (("stair", 16), ("halves", 14), ("spans", 15), ("twoline", 10), ("lang", 25), ("math", 20))
SURN, GIVEN = "김이박최정강조윤장임한오서신권황안송류홍", "민서준하윤지우현도연수진영호성태경은재혜"
SI = ["가람시", "나래시", "다온군", "라온시", "마루군", "바름시", "새별군", "아람시", "자운군", "한빛시", "해솔군", "온새시", "미리내군", "솔빛시"]
DO = ["동해권", "서해권", "남부권", "북부권", "중부권", "내륙권"]
ORG = ["보건소", "의료원", "도서관", "복지관", "문화원", "체육관", "연구소", "상담소", "지원센터", "교육원"]
GROUPS = [["전체", "제조업", "도소매업", "기타 산업"], ["전체", "남자", "여자"], ["합계", "수도권", "충청권", "호남권", "영남권"], ["전체", "청년", "중장년", "고령"],
          ["총계", "농가", "어가", "임가"]]
SUBS = [["대", "중견", "중소"], ["상용", "임시", "일용"], ["신규", "폐업"], ["수출", "수입", "수지"], ["정규", "비정규"]]
TOPIC = ["사업체 수", "종사자 수", "매출액", "이용 건수", "신청 현황", "지원 실적", "생산량", "거래액", "교육 인원", "점검 결과"]
UNIT = ["개", "명", "억 원", "건", "천 톤", "%", "천 명"]
SKY = ["맑음", "비", "흐림", "구름많음", "눈"]
FONTS = ["NanumGothic", "NanumBarunGothic", "NanumMyeongjo", "NanumSquareR"]
esc = html.escape


# ---------- 표 ----------
def cell(t="", rs=1, cs=1, h=False, css="") -> dict:
    return {"t": t, "rs": rs, "cs": cs, "h": h, "css": css}


def table_md(rows) -> str:
    def one(c):
        tag = "th" if c["h"] else "td"
        at = (f' rowspan="{c["rs"]}"' if c["rs"] > 1 else "") + (f' colspan="{c["cs"]}"' if c["cs"] > 1 else "")
        return f"<{tag}{at}>{c['t']}</{tag}>"
    return "<table>\n" + "\n".join("<tr>" + "".join(map(one, r)) + "</tr>" for r in rows) + "\n</table>"


def table_html(rows, css="") -> str:
    def one(c):
        return (f'<td rowspan={c["rs"]} colspan={c["cs"]} class="{"h" if c["h"] else ""}" style="{c["css"]}">'
                + "<br>".join(esc(x) for x in c["t"].split("<br>")) + "</td>")
    return f'<table style="{css}">' + "".join("<tr>" + "".join(map(one, r)) + "</tr>" for r in rows) + "</table>"


def grid_ok(rows) -> bool:
    """병합을 펼쳤을 때 빈틈이나 겹침이 없는가."""
    seen, n = {}, len(rows)
    for y, r in enumerate(rows):
        x = 0
        for c in r:
            while (y, x) in seen:
                x += 1
            for dy in range(c["rs"]):
                for dx in range(c["cs"]):
                    if (y + dy, x + dx) in seen or y + dy >= n:
                        return False
                    seen[y + dy, x + dx] = 1
            x += c["cs"]
    w = max(x for _, x in seen) + 1
    return len(seen) == n * w


def num(r, lo=0, hi=9999) -> str:
    return f"{r.randint(lo, hi):,}"


def parts(r, n, lo, hi) -> list[int]:
    """n 을 lo~hi 크기의 묶음으로 나눈다."""
    out = []
    while n:
        k = min(n, r.randint(lo, hi)); out.append(k); n -= k
    return out


def stair(r):
    gs, sub = r.choice(GROUPS), r.choice(SUBS)
    neg = r.random() < .4
    val = (lambda: f"{r.uniform(-30, 40):.1f}") if neg else (lambda: num(r, 5, 9000))
    flat = "border-top:0;"
    rows = [[cell("", 2, 1, True)] + [cell(g, 1, len(sub) + 1, True, "text-align:left;border-bottom:0") for g in gs],
            [x for _ in gs for x in [cell("", 1, 1, True, flat)] + [cell(s, 1, 1, True, "border-top:1px solid #333") for s in sub]]]
    n = len(gs) * (len(sub) + 1)
    if r.random() < .6:
        rows.append([cell(r.choice(TOPIC))] + [cell() for _ in range(n)])
    y0 = r.randint(2010, 2021)
    labels = [f"{y}" for y in range(y0, y0 + r.randint(3, 6))]
    for y in range(y0 + 2, y0 + 2 + r.randint(1, 5 if n < 13 else 3)):
        labels += [f"{y}.1/4", "2/4", "3/4", "4/4"]
    rows += [[cell(l, css="text-align:right")] + [cell(val(), css="text-align:right") for _ in range(n)] for l in labels]
    return rows, "lines-v"


def halves(r):
    k, n = r.choice([2, 2, 3]), r.randint(14, 34)
    deep = k == 2 and r.random() < .7
    heads = ["구분", "권역", "시·군", "기관명"] if deep else ["번호", "지역", "비율(%)"] if r.random() < .5 else ["순위", "기관명", "실적"]
    cols, start = [], r.randint(1, 400)
    for b in range(k):
        m = n - (r.randint(1, 4) if b == k - 1 and r.random() < .6 else 0)
        col = [[] for _ in range(n)]
        for y in range(m):
            col[y].append(cell(str(start + b * n + y)))
        if deep:
            y = 0
            for g in parts(r, m, max(4, m // 3), m):
                col[y].append(cell(r.choice(DO).replace("권", "<br>권") if g > 4 and r.random() < .5 else r.choice(DO), g)); y += g
            y = 0
            for g in parts(r, m, 1, 4):
                col[y].append(cell(r.choice(SI), g)); y += g
        for y in range(m):
            if deep:
                col[y].append(cell(("재단법인" + r.choice(SI)[:-1] + "<br>" if r.random() < .15 else "") + r.choice(SI)[:-1] + r.choice(ORG)))
            else:
                col[y] += [cell(r.choice(SI) if heads[1] == "지역" else r.choice(SI)[:-1] + r.choice(ORG)), cell(f"{r.uniform(0, 80):.1f}" if "%" in heads[2] else num(r))]
        if m < n:
            col[m].append(cell("", n - m, len(heads)))
        cols.append(col)
    return [[cell(h, h=True) for _ in range(k) for h in heads]] + [[c for col in cols for c in col[y]] for y in range(n)], "lines"


def spans(r):
    """왼쪽부터 묶음이 잘게 나뉘고, 뒤쪽 열은 앞 묶음과 다르게 병합된다."""
    n = r.randint(8, 20)
    major = parts(r, n, 3, 8)
    minor = [parts(r, g, 1, 3) for g in major]
    rows = [[] for _ in range(n)]
    lab = ["사진<br>부문", "영상<br>부문", "글<br>부문", "디자인<br>부문", "연구<br>부문", "현장<br>부문"]; r.shuffle(lab)
    prize = ["대상", "금상", "은상", "동상", "특별상", "장려상", "입선", "인기상"]
    y = 0
    for i, (g, ms) in enumerate(zip(major, minor)):
        rows[y].append(cell(lab[i % 6], g)); z = y
        for j, m in enumerate(ms):
            rows[z] += [cell(prize[j % 8], m), cell(f"{m}점", m)]; z += m
        z = y
        for s in parts(r, g, 1, max(2, g)):
            rows[z].append(cell(r.choice(["기관장상", "장관상", "협회장상", "-", "위원장상"]), s)); z += s
        z = y
        for m in ms:
            rows[z].append(cell(("각 " if m > 1 else "") + f"{r.choice([10, 20, 30, 50, 100, 200, 500])}만 원", m)); z += m
        y += g
    words = ["구름", "바람", "골목", "새벽", "바다", "기억", "정원", "계단", "호수", "등대", "들판", "노을"]
    for y in range(n):
        rows[y] += [cell("".join([r.choice(SURN), r.choice(GIVEN), r.choice(GIVEN)])),
                    cell(f"{r.choice(words)} {r.choice(['그리고', '너머', '속', '옆', '없는'])} {r.choice(words)}", css="text-align:left")]
    head = [[cell("구분", 1, 2, True)] + [cell(h, h=True) for h in ("수량", "상훈", "상금", "성명", "작품명")]]
    return head + rows + [[cell("계", 1, 2), cell(f"총 {n}점", 1, 5)]], "lines"


def twoline(r):
    n, y0 = r.randint(7, 11), r.randint(2005, 2015)
    sky = r.random() < .6
    v = (lambda: f"{r.choice(SKY)}<br>{r.uniform(-6, 14):.1f}/{r.uniform(8, 28):.1f}") if sky else (lambda: f"{num(r, 1, 999)}<br>({r.uniform(0, 60):.1f})")
    rows = [[cell("지역", 2, 1, True)] + [cell(f"{y0 + i}년", h=True) for i in range(n)] + [cell(f"평균<br>({n}년)", h=True)],
            [cell("날씨<br>최저/최고" if sky else "건수<br>(비율)", h=True) for _ in range(n)] + [cell("최저/최고" if sky else "건수", h=True)]]
    for s in r.sample(SI, r.randint(6, 13)):
        rows.append([cell(s)] + [cell(v()) for _ in range(n)] + [cell(f"{r.uniform(0, 9):.1f}/{r.uniform(12, 20):.1f}" if sky else num(r, 1, 999))])
    return rows, "lines"


def svg(r, w, h, labels=()) -> str:
    s = "".join(f'<ellipse cx={r.randint(0, w)} cy={r.randint(0, h)} rx={r.randint(w // 10, w // 3)} ry={r.randint(h // 10, h // 3)} fill="hsl({r.randint(0, 360)},{r.choice([0, 0, 50])}%,{r.randint(55, 85)}%)" stroke="#444"/>'
                for _ in range(r.randint(3, 6)))
    s += "".join(f'<text x={int(w * .08)} y={int(h * (.25 + .3 * i))} font-size=13>{esc(t)}</text>' for i, t in enumerate(labels))
    return f'<svg width={w} height={h} style="background:#f4f4f4">{s}</svg>'


def table_page(kind, r, pool):
    from hanparse_vl.examsynth import clause
    rows, lines = {"stair": stair, "halves": halves, "spans": spans, "twoline": twoline}[kind](r)
    assert grid_ok(rows), kind
    h, md = [], []
    p = lambda t, css="": (h.append(f'<p style="{css}">{esc(t)}</p>'), md.append(t))
    if r.random() < .8:
        p(r.choice([f"{r.randint(1, 9)}. {r.choice(TOPIC)}", f"붙임{r.randint(1, 5)} {r.choice(TOPIC)}", f"□ {r.choice(TOPIC)}"]), "font-weight:bold;font-size:1.3em")
    for _ in range(r.choice([0, 0, 1, 2])):
        p("○ " + r.choice([t for t in pool if len(t) < 120]))
    if len(rows) < 18 and r.random() < .3:
        h.append(f'<div style="text-align:center">{svg(r, 420, 170)}</div>'); md.append("<figure></figure>")
    if r.random() < .5:
        p(f"< {r.choice(TOPIC)} >", "text-align:center;font-weight:bold")
    if r.random() < .7:
        p(f"(단위: {r.choice(UNIT)})", "text-align:right")
    head = r.choice(["#dde6f3", "#e8e8e8", "#fff", "#3f6fb0;color:#fff"])
    h.append(f'<div class="{lines}" style="--head:{head.split(";")[0]};--hc:{"#fff" if "color" in head else "#111"}">{table_html(rows)}</div>'); md.append(table_md(rows))
    if r.random() < .5:
        p("* " + (clause(r, pool, 15, 60) or "잠정치"))
    fs = r.randint(12, 16)
    return f'<div class="page" style="font-family:{r.choice(FONTS)};font-size:{fs}px"><div class="fit">{"".join(h)}</div><div class="no">- {r.randint(1, 80)} -</div></div>', "\n\n".join(md)


# ---------- 수식: (MathML, LaTeX) ----------
def mn(x): return f"<mn>{x}</mn>", str(x)
def mi(x): return f"<mi>{x}</mi>", {"π": "\\pi", "θ": "\\theta", "α": "\\alpha", "β": "\\beta"}.get(x, x)
def op(x): return f"<mo>{esc(x)}</mo>", {"×": "\\times ", "≤": "\\le ", "≥": "\\ge ", "→": "\\to ", "∞": "\\infty", "≠": "\\ne ", "·": "\\cdot "}.get(x, x)
def seq(*a): return "<mrow>" + "".join(x[0] for x in a) + "</mrow>", "".join(x[1] for x in a)
def sup(a, b): return f"<msup>{a[0]}{b[0]}</msup>", f"{a[1]}^{b[1] if len(b[1]) == 1 else '{' + b[1] + '}'}"
def sub(a, b): return f"<msub>{a[0]}{b[0]}</msub>", f"{a[1]}_{b[1] if len(b[1]) == 1 else '{' + b[1] + '}'}"
def frac(a, b): return f"<mfrac>{a[0]}{b[0]}</mfrac>", f"\\frac{{{a[1]}}}{{{b[1]}}}"
def sqrt(a): return f"<msqrt>{a[0]}</msqrt>", f"\\sqrt{{{a[1]}}}"
def logb(a): return f"<msub><mi>log</mi><mn>{a}</mn></msub>", f"\\log_{{{a}}}"
def prime(f): return f"<msup><mi>{f}</mi><mo>′</mo></msup>", f + "'"
def par(a): return seq(op("("), a, op(")"))
def brace(a): return f"<mrow><mo>{{</mo>{a[0]}<mo>}}</mo></mrow>", f"\\{{{a[1]}\\}}"
def lim(v, to, body): return f"<mrow><munder><mi>lim</mi><mrow>{v[0]}<mo>→</mo>{to[0]}</mrow></munder>{body[0]}</mrow>", f"\\lim_{{{v[1]}\\to {to[1]}}}{body[1]}"
def big(sym, tex, lo, hi, body): return f"<mrow><munderover><mo>{sym}</mo>{lo[0]}{hi[0]}</munderover>{body[0]}</mrow>", f"{tex}_{{{lo[1]}}}^{{{hi[1]}}}{body[1]}"
def integ(lo, hi, body, v): return f"<mrow><msubsup><mo>∫</mo>{lo[0]}{hi[0]}</msubsup>{body[0]}<mi>d{v}</mi></mrow>", f"\\int_{{{lo[1]}}}^{{{hi[1]}}}{body[1]}d{v}"
def fn(name, a): return seq((f"<mi>{name}</mi>", ("\\" + name + " ") if len(name) > 1 else name), a)
def cases(rows):
    m = "".join(f"<mtr><mtd>{a[0]}</mtd><mtd><mrow><mo>(</mo>{b[0]}<mo>)</mo></mrow></mtd></mtr>" for a, b in rows)
    return f"<mrow><mo>{{</mo><mtable columnalign='left'>{m}</mtable></mrow>", "\\begin{cases}" + " \\\\ ".join(f"{a[1]} & ({b[1]})" for a, b in rows) + "\\end{cases}"


def poly(r, v="x", deg=None):
    deg = deg or r.randint(1, 3); out = []
    for d in range(deg, -1, -1):
        c = r.randint(-6, 9) if d < deg else r.randint(1, 4)
        if not c:
            continue
        if out or c < 0:
            out.append(op("+" if c > 0 else "-"))
        if d == 0 or abs(c) != 1:
            out.append(mn(abs(c)))
        if d:
            out.append(sup(mi(v), mn(d)) if d > 1 else mi(v))
    return seq(*out)


def small(r):
    a, b = r.randint(2, 9), r.randint(2, 9)
    return r.choice([mn(a), mn(r.randint(1, 60)), sqrt(mn(r.choice([2, 3, 5, 6, 7, 10]))), seq(mn(a), sqrt(mn(r.choice([2, 3, 5])))), frac(mn(a), mn(b)),
                     seq(op("-"), mn(a)), frac(sqrt(mn(3)), mn(b)), seq(mn(a), mi("π"))])


def question(r):
    """[(글 | 수식)...] 줄들. 수식은 튜플, 글은 문자열, 따로 한 줄을 쓰는 수식은 ('block', 수식)."""
    f, fx = r.choice("fgh"), None
    fx = fn(f, par(mi("x"))); an = lambda i: sub(mi("a"), i); n, k, x = mi("n"), mi("k"), mi("x")
    a, b, m = r.randint(2, 9), r.randint(1, 9), r.randint(3, 10)
    T = [
        lambda: [seq(sup(mn(a), frac(mn(1), mn(m))), op("×"), sup(mn(b + 1), seq(op("-"), frac(mn(1), mn(2))))), "의 값은?"],
        lambda: ["함수 ", seq(fx, op("="), poly(r)), "에 대하여 ", lim(mi("h"), mn(0), frac(seq(fn(f, par(seq(mn(b), op("+"), mi("h")))), op("-"), fn(f, par(mn(b)))), mi("h"))), "의 값은?"],
        lambda: ["수열 ", brace(an(n)), "에 대하여 ", seq(big("∑", "\\sum", seq(k, op("="), mn(1)), mn(m), par(seq(mn(a), an(k), op("-"), mi("k")))), op("="), mn(b)), "일 때, ", big("∑", "\\sum", seq(k, op("="), mn(1)), mn(m), an(k)), "의 값은?"],
        lambda: ["함수", ("block", seq(fx, op("="), cases([(poly(r, deg=1), seq(x, op("<"), mn(b))), (seq(poly(r, deg=2), op("+"), mi("a")), seq(x, op("≥"), mn(b)))]))), "이 실수 전체의 집합에서 연속일 때, 상수 ", mi("a"), "의 값은?"],
        lambda: [integ(mn(0), mn(a), par(poly(r, deg=2)), "x"), "의 값은?"],
        lambda: [seq(frac(mi("π"), mn(2)), op("<"), mi("θ"), op("<"), mi("π")), "인 ", mi("θ"), "에 대하여 ", seq(fn("sin", mi("θ")), op("="), frac(mn(a), mn(a + b))), "일 때, ", fn("cos", mi("θ")), "의 값은?"],
        lambda: [seq(logb(a), mn(a * b), op("+"), logb(a), frac(mn(a), mn(b + 1))), "의 값은?"],
        lambda: ["등비수열 ", brace(an(n)), "이 ", seq(an(mn(2)), op("="), mn(a)), ", ", seq(an(mn(4)), op("="), mn(a * b)), "를 만족시킬 때, ", an(mn(m)), "의 값은?"],
        lambda: ["곡선 ", seq(mi("y"), op("="), poly(r, deg=3)), " 위의 점 ", par(seq(mn(b), op(","), mn(a))), "에서의 접선의 기울기는?"],
        lambda: [lim(n, op("∞"), frac(seq(mn(a), sup(n, mn(2)), op("+"), n), sqrt(seq(sup(n, mn(4)), op("+"), mn(b))))), "의 값은?"],
        lambda: ["다항함수 ", fx, "가 모든 실수 ", x, "에 대하여 ", seq(prime(f), par(x), op("="), poly(r, deg=2)), "이고 ", seq(fn(f, par(mn(0))), op("="), mn(b)), "일 때, ", fn(f, par(mn(a))), "의 값을 구하시오."],
        lambda: ["두 사건 ", mi("A"), ", ", mi("B"), "가 서로 독립이고 ", seq(fn("P", par(mi("A"))), op("="), frac(mn(1), mn(a))), "일 때, ", fn("P", par(seq(mi("A"), ("<mo>∩</mo>", "\\cap "), mi("B")))), "의 값은?"],
        lambda: ["좌표평면 위의 두 점 A", par(seq(mn(a), op(","), mn(b))), ", B", par(seq(mn(b), op(","), sqrt(mn(a)))), "에 대하여 선분 AB의 길이는?"],
    ]
    q = r.choice(T)()
    return q, not (isinstance(q[-1], str) and "구하시오" in q[-1])


def dollar(m) -> str:
    return f"${m[1].strip()}$"


def math_q(r, no):
    q, choice = question(r)
    h, md = [f"<b>{no}.</b> "], [f"{no}. "]
    for s in q:
        if isinstance(s, str):
            h.append(esc(s)); md.append(s)
        elif s[0] == "block":
            h.append(f'<div style="margin:8px 0 8px 24px"><math display="block" style="text-align:left">{s[1][0]}</math></div>'); md.append("\n\n" + dollar(s[1]) + "\n\n")
        else:
            h.append(f'<math displaystyle="{"true" if r.random() < .5 else "false"}">{s[0]}</math>'); md.append(dollar(s))
    pt = f" [{r.choice([2, 3, 3, 4])}점]"; h.append(pt); md.append(pt)
    out_h, out_md = f'<div class="q">{"".join(h)}', "".join(md)
    if choice:
        cs = [small(r) for _ in range(5)]
        per = r.choice([5, 5, 3, 1])
        plain_n = lambda c: c[1] if re.fullmatch(r"-?\d+", c[1]) else dollar(c)
        out_h += f'<div style="display:grid;grid-template-columns:repeat({per},auto);gap:4px 10px;margin-top:10px">' + "".join(f"<span>{'①②③④⑤'[i]} <math>{c[0]}</math></span>" for i, c in enumerate(cs)) + "</div>"
        out_md += "\n\n" + "\n".join(f"{'①②③④⑤'[i]} {plain_n(c)}" for i, c in enumerate(cs))
    return out_h + "</div>", out_md


def exam_shell(r, cols, title, serif=True) -> str:
    fs = r.randint(14, 17)
    return (f'<div class="page exam" style="font-family:{"NanumMyeongjo" if serif else r.choice(FONTS)};font-size:{fs}px;line-height:{r.uniform(1.45, 1.75):.2f}">'
            f'<div class="eh"><span>{r.randint(1, 20)}</span><b>{title}</b><span class="tag">{r.choice(["가형", "나형", "A형", "B형"])}</span></div>'
            f'<div class="fit two"><div class="col">{cols[0]}</div><div class="col">{cols[1]}</div></div></div>')


def math_page(r, pool):
    cols, md, no = ["", ""], [], r.randint(1, 26)
    if r.random() < .5:
        t = r.choice(["선다형", "단답형", "5지선다형"]); cols[0] += f'<p><span class="box">{t}</span></p>'; md.append(t)
    gap = r.choice([30, 80, 220])
    for c in range(2):
        for _ in range(r.randint(1, 4) if gap < 200 else 2):
            h, m = math_q(r, no); no += 1
            cols[c] += h.replace('class="q"', f'class="q" style="margin-bottom:{gap}px"'); md.append(m)
    return exam_shell(r, cols, r.choice(["수학 연습", "수리 평가 문제지", "수학 모의 평가"])), "\n\n".join(md)


JAMO = [list("ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎ"), list("ㅏㅑㅓㅕㅗㅛㅜㅠㅡㅣ"), list("ㄲㄸㅃㅆㅉ"), list("ㅐㅒㅔㅖㅘㅙㅚㅝㅞㅟㅢ")]


def lang_page(r, pool):
    """지문 상자(그림이 낀 것 포함) + 문항. 왼쪽 단을 다 읽고 오른쪽 단."""
    from hanparse_vl.examsynth import KIYEOK, clause
    no, md, cols = r.randint(1, 40), [], ["", ""]
    marks = r.choice(["ⓐⓑⓒⓓⓔ", "㉠㉡㉢㉣㉤"])

    def fig(cap, w, hh):
        lab = r.sample(["P층", "Q층", "추", "축", "A", "B", "물", "관", "렌즈", "판"], r.choice([0, 0, 2]))
        body = "\n".join(lab + ([cap] if cap else []))
        h = f'<div class="float">{svg(r, w, hh, lab)}{"<div>" + esc(cap) + "</div>" if cap else ""}</div>'
        return h, f"<figure>\n{body}\n</figure>" if body else "<figure></figure>"

    def ptext(t):
        if r.random() < .3:
            i = r.choice([m.start() for m in re.finditer(" ", t)] or [0]); t = t[:i] + " " + r.choice(marks) + t[i + 1:]
        if r.random() < .25:
            s = r.choice(JAMO); t += f" 여기에는 ‘{', '.join(r.sample(s, min(len(s), r.randint(3, 14))))}’의 {min(len(s), 9)}개 안팎의 글자가 쓰인다."
        return t

    k = r.randint(2, 4)
    head = f"[{no}~{no + k - 1}] 다음 글을 읽고 물음에 답하시오."
    full = [t for t in pool if t.endswith("다.") and len(t) >= 45]  # 명단·의안 제목이 아닌 문장만 지문으로 쓴다
    ps = [ptext(" ".join(r.sample(full, r.randint(1, 3)))) for _ in range(r.randint(3, 6))]
    at = r.randrange(len(ps)) if r.random() < .65 else -1
    box, bm = "", []
    for i, t in enumerate(ps):
        if i == at:
            fh, fm = fig(r.choice(["〈그림〉", "〈그림 1〉", ""]), r.randint(90, 170), r.randint(60, 130)); box += fh; bm += [t, fm]
        else:
            bm.append(t)
        box += f'<p class="ind">{esc(t)}</p>'
    cols[0] += f"<p><b>{esc(head)}</b></p>" + (f'<div class="pbox">{box}</div>' if r.random() < .85 else f"<div>{box}</div>")
    md += [head] + bm

    def q(c):
        nonlocal no
        stem = r.choice(["윗글의 내용과 일치하는 것은?", "윗글에 대한 이해로 적절하지 않은 것은?", "〈보기〉를 바탕으로 윗글을 이해한 내용으로 적절한 것은?", f"{marks[0]}, {marks[1]}에 대한 설명으로 가장 적절한 것은?"])
        pt = r.choice(["", "", " [3점]"]); h = f"<p><b>{no}.</b> {esc(stem + pt)}</p>"; m = [f"{no}. {stem}{pt}"]; no += 1
        if "보기" in stem or r.random() < .25:
            inner, im = "", []
            if r.random() < .5:
                fh, fm = fig("", r.randint(80, 130), r.randint(60, 120)); t = r.choice([t for t in pool if 80 < len(t) < 260]); inner += fh + f"<p>{esc(t)}</p>"; im += [t, fm]
            else:
                its = [f"{r.choice(['○', KIYEOK[i] + '.'])} {clause(r, pool, 15, 60) or '해당 없음'}" for i in range(r.randint(2, 4))]
                inner += "".join(f"<p>{esc(t)}</p>" for t in its); im.append("\n".join(its))
            h += f'<div class="pbox"><div class="cap">〈보기〉</div>{inner}</div>'; m += ["〈보기〉"] + im
        elif r.random() < .2:
            n = r.randint(3, 5)
            rows = [[cell("", h=True)] + [cell(marks[i], h=True) for i in range(n)]] + [[cell(l)] + [cell(r.choice(pool).split()[0][:6]) for _ in range(n)] for l in ("옛말", "오늘말")]
            h += f'<div class="pbox lines"><div class="cap">〈자료〉</div>{table_html(rows)}</div>'; m += ["〈자료〉", table_md(rows)]
        ch = [f"{'①②③④⑤'[i]} {clause(r, pool, 15, 55) or '모두 옳다'}{r.choice(['', '.'])}" for i in range(5)]
        cols[c] += h + "".join(f'<p class="hang">{esc(t)}</p>' for t in ch) + '<div style="height:14px"></div>'; md.extend(m + ["\n".join(ch)])
    if sum(map(len, ps)) < 700:
        q(0)
    for _ in range(r.randint(2, 4)):
        q(1)
    return exam_shell(r, cols, r.choice(["언어 연습", "국어 모의 평가", "읽기 평가 문제지"])), "\n\n".join(md)


CSS = """@page{size:794px 1123px;margin:0}*{box-sizing:border-box}body{margin:0;color:#111}
.page{width:794px;height:1123px;padding:56px 58px 50px;page-break-after:always;overflow:hidden;position:relative;line-height:1.5}
.fit{height:985px;overflow:hidden}.no{position:absolute;bottom:22px;left:0;right:0;text-align:center;font-size:13px}p{margin:.25em 0;word-break:break-all}
table{border-collapse:collapse;width:100%;font-size:.86em;line-height:1.25;border:1.5px solid #222}td{border:1px solid #777;padding:2px 4px;text-align:center;height:1.7em}
.lines-v td{border-top:0;border-bottom:0;border-left:1px solid #555;border-right:1px solid #555}td.h{background:var(--head);color:var(--hc);border:1px solid #555}
.exam{padding-top:40px}.eh{display:flex;justify-content:space-between;border-bottom:2px solid #111;font-size:22px;padding-bottom:6px;margin-bottom:14px}.tag{border:1px solid #111;font-size:14px;padding:3px 8px}
.two{display:flex}.col{width:50%;padding:0 14px;height:100%;overflow:hidden}.col+.col{border-left:1px solid #111}.pbox{border:1px solid #333;padding:8px 10px;margin:6px 0;overflow:hidden}
.box{border:1px solid #111;padding:3px 12px}.cap{text-align:center;font-size:.95em}.float{float:right;margin:2px 0 4px 10px;text-align:center;font-size:.85em}.ind{text-indent:1em;text-align:justify}.hang{padding-left:1.4em;text-indent:-1.4em}
"""
FIT = """document.fonts.ready.then(()=>{for(const p of document.querySelectorAll('.page')){const f=p.querySelector('.fit');let s=parseFloat(p.style.fontSize);
const over=()=>[f,...f.querySelectorAll('.col')].some(e=>e.scrollHeight>e.clientHeight+1||e.scrollWidth>e.clientWidth+1);
while(over()&&s>9.5){s-=.5;p.style.fontSize=s+'px'}if(over())f.innerHTML='BADPAGE'}})"""


PAGE = {}  # 다른 모듈(synth.wide)이 더하는 쪽 종류: 이름 -> f(r, pool)


def turn(pid: str, kind: str) -> bool:
    """그림을 왼쪽으로 90도 돌려 낼까."""
    return False


def build(pid: str, kind: str, pool) -> tuple[str, str]:
    r = random.Random(int(hashlib.sha1(pid.encode()).hexdigest(), 16))
    return PAGE[kind](r, pool) if kind in PAGE else math_page(r, pool) if kind == "math" else lang_page(r, pool) if kind == "lang" else table_page(kind, r, pool)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["html", "render"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=900)
    ap.add_argument("--prefix", default="hard")
    ap.add_argument("--ds", nargs="*", default=["data/ds_mois", "data/ds_asm"])
    ap.add_argument("--fonts", default="fonts", help="pages.html 에서 본 글꼴 폴더(Nanum*.ttf)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "html":
        from hanparse_vl.examsynth import source_pool
        pool = source_pool([Path(d) for d in a.ds], "train")
        wheel = [k for k, w in KINDS for _ in range(w)]; random.Random(0).shuffle(wheel)
        face = "".join(f'@font-face{{font-family:{f};src:url("{a.fonts}/{f}.ttf")}}' for f in FONTS)
        with open(out / "pages.html", "w") as fh, open(out / "pages.jsonl", "w") as js:
            fh.write(f'<!DOCTYPE html><html lang="ko"><meta charset="utf-8"><style>{face}{CSS}</style><body>')
            for i in range(a.n):
                pid, kind = f"{a.prefix}_{i:05d}", wheel[i % len(wheel)]
                h, md = build(pid, kind, pool)
                fh.write(h + "\n"); js.write(json.dumps({"id": pid, "kind": kind, "image": f"img/{pid}.png", "target_md": md}, ensure_ascii=False) + "\n")
            fh.write(f"<script>{FIT}</script></body></html>")
        print(f"[hard] {a.n}쪽 -> {out}/pages.html")
        return
    import collections
    import pypdfium2 as pdfium
    from distill.build import letters, plain
    pdf = pdfium.PdfDocument(str(out / "pages.pdf")); rows = [json.loads(l) for l in open(out / "pages.jsonl")]
    if len(pdf) not in (len(rows), len(rows) + 1):
        raise SystemExit(f"쪽 수가 다름: PDF {len(pdf)} / 목록 {len(rows)}")
    (out / "img").mkdir(exist_ok=True); why, keep = collections.Counter(), []
    for i, r in enumerate(rows):
        layer = pdf[i].get_textpage().get_text_bounded()
        want = letters(plain(re.sub(r"\$[^$]*\$", "", r["target_md"].replace("< ", "").replace(" >", "")), True))  # 수식은 글자층과 순서·기호가 달라 뺀다
        pre = sum((want & letters(layer)).values()) / max(1, sum(want.values()))
        bad = "넘침" if "BADPAGE" in layer else "글자층과 다름" if pre < .97 else "김" if len(r["target_md"]) > 6000 else ""
        why[r["kind"], bad or "남김"] += 1
        if bad:
            continue
        r_ = random.Random(r["id"]); im = pdf[i].render(scale=r_.uniform(1.9, 2.8)).to_pil().convert("RGB")
        (im.rotate(90, expand=True) if turn(r["id"], r["kind"]) else im).save(out / r["image"]); keep.append(r)
    (out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
    print(f"[hard] 남긴 쪽 {len(keep)}/{len(rows)}", dict(why))


if __name__ == "__main__":
    main()
