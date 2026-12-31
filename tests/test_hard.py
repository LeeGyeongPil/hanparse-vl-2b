import random, re

from synth.hard import KINDS, dollar, frac, grid_ok, halves, mn, question, spans, sqrt, stair, table_md, twoline


def test_tables_fill_their_grid():
    for f in (stair, halves, spans, twoline):
        for s in range(60):
            rows, _ = f(random.Random(s))
            assert grid_ok(rows), (f.__name__, s)
            assert table_md(rows).count("<tr>") == len(rows)


def test_grid_check_catches_gap():
    rows, _ = twoline(random.Random(0)); rows[-1].pop()
    assert not grid_ok(rows)


def test_math_is_wrapped_and_balanced():
    assert dollar(frac(mn(1), sqrt(mn(2)))) == "$\\frac{1}{\\sqrt{2}}$"
    for s in range(200):
        for part in question(random.Random(s))[0]:
            if not isinstance(part, str):
                m = part[1] if part[0] == "block" else part
                tex = re.sub(r"\\[{}]", "", m[1])
                assert tex.count("{") == tex.count("}") and "$" not in tex, tex


def test_kind_weights_sum_to_100():
    assert sum(w for _, w in KINDS) == 100
