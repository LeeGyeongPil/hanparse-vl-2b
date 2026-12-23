import re

from compress.quant_vllm import SCHEMES, pick


def test_pick_is_repeatable_and_unique():
    rows = [{"images": [f"p{i % 7}.png"], "n": i} for i in range(30)]
    a, b = pick(rows, 5, 0), pick(rows, 5, 0)
    assert a == b and len({r["images"][0] for r in a}) == 5
    assert len(pick(rows, 99, 0)) == 7


def test_no_scheme_goes_below_four_bits():
    for _, scheme, _ in SCHEMES.values():
        assert int(re.search(r"(?:W|FP)(\d+)", scheme).group(1)) >= 4


def test_small_state_layers_are_never_compressed():
    names = ["model.language_model.layers.0.linear_attn.in_proj_a", "model.language_model.layers.0.linear_attn.conv1d"]
    for _, _, ignore in SCHEMES.values():
        for n in names:
            assert any(re.match(p[3:], n) for p in ignore if p.startswith("re:"))
