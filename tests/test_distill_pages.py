from distill.pages import is_vrule, pick, usable


def test_pick_prefers_ruled_pages_and_caps_per_doc():
    rows = [{"id": f"a_p{i}", "doc": "a", "lines": 100 - i} for i in range(5)] + [{"id": "b_p1", "doc": "b", "lines": 9}, {"id": "c_p1", "doc": "c", "lines": 2}]
    got = pick(rows, limit=9, per_doc=2)
    assert [r["id"] for r in got] == ["a_p0", "a_p1", "b_p1"]


def test_usable_drops_blank_and_too_long_pages():
    assert not usable(5) and usable(800) and not usable(9000)


def test_vrule_ignores_quotes_and_horizontal_rules():
    assert is_vrule(100, 200, 100.5, 230)
    assert not is_vrule(100, 200, 104, 206) and not is_vrule(50, 700, 500, 700.5)
