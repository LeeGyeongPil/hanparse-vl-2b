import pytest

from synth.mix import mix


def test_mix_keeps_every_new_page_once():
    new, base = [{"n": i} for i in range(5)], [{"b": i} for i in range(20)]
    rows = mix(new, base, 12, 1)
    assert len(rows) == 12 and sum("n" in r for r in rows) == 5 and rows == mix(new, base, 12, 1)
    with pytest.raises(SystemExit):
        mix(new, base, 40, 1)
