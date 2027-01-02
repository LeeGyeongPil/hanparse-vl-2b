import random, re

import pytest

pytest.importorskip("hanparse_vl.examsynth")
from synth import wide
from synth.hard import grid_ok

POOL = ["이 사업은 지난해보다 신청이 크게 늘어 올해는 접수 기간을 두 달 더 늘리기로 하였습니다.", "위원회는 다음 달까지 세부 기준을 마련하고, 현장의 의견을 들어 보완할 계획입니다."]


@pytest.mark.parametrize("kind", [k for k, _ in wide.KINDS])
def test_pages_are_valid_and_repeatable(kind):
    for s in range(25):
        h, md = wide.page(kind, random.Random(s), POOL)
        assert (h, md) == wide.page(kind, random.Random(s), POOL)
        assert md.count("<table>") == 1 and md.count("<tr>") == md.count("</tr>") and 'class="page' in h


def test_tall_merges_stay_inside_the_table():
    for s in range(25):
        rows = wide.tall(random.Random(s)); assert grid_ok(rows) and max(c["rs"] for r in rows for c in r) <= len(rows) - 1
