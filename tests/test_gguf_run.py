import json

import pytest

from compress.gguf_run import consume, fit_size, payload


def sse(*pieces, finish="stop", usage=None):
    out = [f'data: {json.dumps({"choices": [{"delta": {"content": p}, "finish_reason": None}]})}'.encode() for p in pieces]
    if finish:
        out.append(f'data: {json.dumps({"choices": [{"delta": {}, "finish_reason": finish}], "usage": usage})}'.encode())
        out.append(b"data: [DONE]")
    return out


def test_fit_size_keeps_small_page_and_caps_large_one():
    assert fit_size(1682, 1190, 4_000_000) == (1696, 1184)
    h, w = fit_size(4000, 3000, 4_000_000)
    assert h * w <= 4_000_000 and h % 32 == 0 and w % 32 == 0


def test_fit_size_rejects_extreme_ratio():
    with pytest.raises(ValueError):
        fit_size(10, 5000, 4_000_000)


def test_consume_joins_pieces_and_reads_usage():
    r = consume(sse("가", "나", usage={"completion_tokens": 3, "prompt_tokens": 9}), check=lambda t: (t, False))
    assert (r["text"], r["n"], r["prompt_tokens"], r["looped"]) == ("가나", 3, 9, False)


def test_consume_stops_at_loop():
    r = consume(sse(*["x"] * 10), every=4, check=lambda t: (t[:1], len(t) >= 8))
    assert r["looped"] and r["text"] == "x" and r["n"] == 8


def test_consume_raises_when_stream_is_cut():
    with pytest.raises(RuntimeError):
        consume(sse("가", finish=None), check=lambda t: (t, False))


def test_payload_is_greedy_and_puts_image_first():
    p = payload("data:x", "지시", 10)
    assert p["temperature"] == 0 and "repeat_penalty" not in p
    assert [c["type"] for c in p["messages"][0]["content"]] == ["image_url", "text"]
    assert payload("data:x", "지시", 10, 1.05)["repeat_penalty"] == 1.05
    assert payload("data:x", "지시", 10, 1.05)["repeat_last_n"] >= 12_800  # 서버는 음수를 받지 않는다
