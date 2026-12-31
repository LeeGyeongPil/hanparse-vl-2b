import math

import pytest

from prefer.dpo_train import dpo_weight
from prefer.pairs import choose, reward
from prefer.sample import parse_src, pick


def test_weight_matches_numeric_gradient():
    args = (0.1, -50.0, -40.0, -52.0, -41.0)
    loss, w = dpo_weight(*args)
    eps = 1e-5
    up, _ = dpo_weight(0.1, -50.0 + eps, *args[2:])
    assert (up - loss) / eps == pytest.approx(-w, rel=1e-3)
    assert dpo_weight(0.1, 0, 0, 0, 0)[0] == pytest.approx(math.log(2))
    assert dpo_weight(0.1, -9999, 0, 0, 0)[1] == pytest.approx(0.1)  # 아주 틀려도 넘치지 않는다
    assert dpo_weight(0.1, 0, -99999, 0, 0)[1] == pytest.approx(0)


def test_reward_sees_missing_text_and_broken_table():
    gt = "제목 줄입니다\n<table><tr><th>구분</th><th>값</th></tr><tr><td>서울</td><td>10</td></tr></table>"
    assert reward(gt, gt) == 1.0
    assert reward("제목 줄입니다", gt) < 0.5  # 표를 빠뜨림
    assert 0.5 < reward(gt.replace("<td>10</td>", ""), gt) < 1.0
    assert reward("앞 문단만", "앞 문단만 쓰고 뒤를 빠뜨린 쪽") < 0.5


def o(score, ended=True):
    return {"score": score, "ended": ended}


def test_choose_uses_truth_when_no_good_answer():
    assert choose([o(.99), o(.985)], .97, .03) is None
    p = choose([o(.99), o(.6)], .97, .03)
    assert p["chosen"]["score"] == .99 and p["rejected"]["score"] == .6
    assert choose([o(.8), o(.7)], .97, .03)["chosen"] is None
    assert choose([o(.99, ended=False), o(.6)], .97, .03)["chosen"] is None  # 끝맺지 못한 답은 본보기로 쓰지 않는다


def test_only_train_split_and_condition():
    with pytest.raises(SystemExit):
        parse_src("data/ds_mois/test.jsonl:10")
    rows = [{"id": str(i), "target_md": "<table></table>" if i % 2 else "글"} for i in range(10)]
    assert len(pick(rows, 3, "table")) == 3 and all("<table" in r["target_md"] for r in pick(rows, 9, "table"))
    assert pick(rows, 4) == pick(rows[::-1], 4)


def test_reward_wants_formulas_inside_dollars():
    gt = "1. $\\frac{1}{2}$의 값은?"
    assert reward(gt, gt) == 1.0 and reward(gt.replace("$", ""), gt) < 0.6
    assert reward("1. $\\frac{ 1 }{2}$의 값은?", gt) == 1.0
    assert reward("① $4$ $x$", "① 4 $x$") > 0.9
