"""GGUF 압축본을 llama.cpp 서버로 평가 쪽마다 실행한다 — hanparse_vl.vllm_run 과 같은 쪽·지시문·멈춤 규칙.

  cd <hanparse-vl 폴더>   # 평가 세트와 예측 폴더(data/bench)가 있는 곳
  PYTHONPATH=.:<이 레포> python -m compress.gguf_run --server <llama-server> --model <x.gguf> --mmproj <mmproj.gguf> \
      --tag <이름> --set dev_mois asm hw2 chart2 koocr_s5

- 프롬프트는 [쪽 이미지, 지시문], 생각 끔, 탐욕 생성. 이미지는 보내기 전에 학습·vLLM 평가와 같은 규칙으로 줄여
  (32의 배수, 화소 상한) 서버가 다시 줄이지 않게 한다.
- 답을 흘려 받으면서 64토큰마다 되풀이를 확인하고, 걸리면 요청을 끊는다. 끊긴 쪽은 repeat_penalty 로 한 번 더 만든다.
- --retry-scales 0.9 0.8: 그래도 되풀이로 남으면 그림을 이 배율로 줄여 차례로 다시 읽는다(D-018). --fix-rowspans: 넘치는 세로 병합을 줄인다.
- 이미 만든 쪽은 건너뛴다(이어하기).
"""
from __future__ import annotations

import argparse, base64, io, json, math, signal, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FACTOR = 32
REPEAT_WINDOW = 12_800  # 되풀이 벌점을 볼 앞 토큰 수. 쪽 하나의 최대 길이라 전체를 본다(서버가 -1 을 받지 않는다)


def fit_size(h: int, w: int, max_pixels: int, min_pixels: int = 65536, factor: int = FACTOR) -> tuple[int, int]:
    """Qwen 처리기의 smart_resize 와 같은 규칙: 두 변을 factor 의 배수로, 화소를 [min, max] 안으로."""
    if max(h, w) / min(h, w) > 200:
        raise ValueError(f"가로세로 비율이 너무 큼: {h}x{w}")
    nh, nw = round(h / factor) * factor, round(w / factor) * factor
    if nh * nw > max_pixels:
        b = math.sqrt(h * w / max_pixels)
        nh, nw = max(factor, math.floor(h / b / factor) * factor), max(factor, math.floor(w / b / factor) * factor)
    elif nh * nw < min_pixels:
        b = math.sqrt(min_pixels / (h * w))
        nh, nw = math.ceil(h * b / factor) * factor, math.ceil(w * b / factor) * factor
    return nh, nw


def image_url(path: str, max_pixels: int, scale: float = 1.0) -> str:
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        k = scale * min(1.0, math.sqrt(max_pixels / (im.height * im.width))) if scale != 1.0 else 1.0
        h, w = fit_size(round(im.height * k), round(im.width * k), max_pixels)
        if (h, w) != (im.height, im.width):
            im = im.resize((w, h), Image.BICUBIC)
        buf = io.BytesIO(); im.save(buf, "PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def payload(url: str, prompt: str, max_tokens: int, penalty: float = 1.0) -> dict:
    p = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                   {"type": "text", "text": prompt}]}],
         "temperature": 0, "top_k": 1, "max_tokens": max_tokens, "stream": True, "cache_prompt": False,
         "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    if penalty > 1.0:
        p.update(repeat_penalty=penalty, repeat_last_n=REPEAT_WINDOW)
    return p


def cut(text: str) -> tuple[str, bool]:
    from hanparse_vl.loop import cut_char_loop, deloop, tail_char_loop, tail_loop
    if tail_loop(text):
        return deloop(text), True
    if tail_char_loop(text):
        return cut_char_loop(text), True
    return text, False


def consume(lines, every: int = 64, check=cut) -> dict:
    """SSE 줄들을 읽어 {text, looped, n, prompt_tokens, finish}. every 조각마다 되풀이를 본다."""
    text, n, usage, finish = "", 0, {}, None
    for raw in lines:
        ln = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
        if not ln.startswith("data:"):
            continue
        body = ln[5:].strip()
        if body == "[DONE]":
            break
        d = json.loads(body)
        if "error" in d:
            raise RuntimeError(d["error"])
        usage = d.get("usage") or usage
        for c in d.get("choices", []):
            finish = c.get("finish_reason") or finish
            piece = (c.get("delta") or {}).get("content")
            if piece:
                text += piece; n += 1
                if n % every == 0:
                    t, looped = check(text)
                    if looped:
                        return {"text": t, "looped": True, "n": n, "prompt_tokens": None, "finish": "loop"}
    if finish is None:
        raise RuntimeError("답이 끝나기 전에 연결이 끊김")
    return {"text": text, "looped": False, "n": usage.get("completion_tokens", n),
            "prompt_tokens": usage.get("prompt_tokens"), "finish": finish}


def ask(base: str, body: dict, timeout: int = 1800) -> dict:
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return consume(r)


def one(base: str, pg: dict, prompt: str, a) -> tuple[str, dict]:
    t0 = time.time()
    url = image_url(pg["image"], a.max_pixels)
    r = ask(base, payload(url, prompt, a.max_tokens)); first = r["looped"]; retry = False
    if first and a.retry_loops > 1:
        r2 = ask(base, payload(url, prompt, a.max_tokens, a.retry_loops))
        if not r2["looped"] or len(r2["text"]) > len(r["text"]):
            r, retry = r2, True
    used = None
    if a.retry_scales:
        from hanparse_vl.loop import odd_answer
    for scale in a.retry_scales if r["looped"] or a.retry_scales and odd_answer(r["text"]) else []:
        r3 = ask(base, payload(image_url(pg["image"], a.max_pixels, scale), prompt, a.max_tokens))
        if not r3["looped"] and not odd_answer(r3["text"]):
            r, used = r3, scale
            break
    if a.fix_rowspans:
        from hanparse_vl.loop import fix_rowspans
        r["text"] = fix_rowspans(r["text"])
    return r["text"], {"id": pg["id"], "sec": round(time.time() - t0, 1), "prompt_tokens": r["prompt_tokens"],
                       "generation_tokens": r["n"], "hit_max": r["finish"] == "length", "loop_stop": r["looped"],
                       "chars": len(r["text"]), "loop_first": first, "retry": retry, **({"scale": used} if used else {})}


def wait_ready(base: str, proc, sec: int = 180) -> None:
    for _ in range(sec * 2):
        if proc.poll() is not None:
            raise SystemExit(f"llama-server 가 끝남(rc={proc.returncode})")
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise SystemExit("llama-server 가 준비되지 않음")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--runner", default="vllm", help="예측 폴더 앞 이름. 비교 도구가 vllm__<tag> 를 읽어 기본값도 같다")
    ap.add_argument("--set", nargs="+", required=True); ap.add_argument("--prompt", default="v4")
    ap.add_argument("--max-tokens", type=int, default=8192); ap.add_argument("--max-pixels", type=int, default=4_000_000)
    ap.add_argument("--ctx", type=int, default=12800, help="쪽 하나의 최대 길이"); ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--retry-loops", type=float, default=1.05); ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--ngl", type=int, default=99, help="GPU 에 올릴 층 수(0 = CPU)")
    ap.add_argument("--retry-scales", type=float, nargs="*", default=[]); ap.add_argument("--fix-rowspans", action="store_true")
    a = ap.parse_args()

    from hanparse_vl.bench import PROMPTS, gt_file, pred_dir
    out = pred_dir(a.runner, a.tag); out.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{a.port}"
    cmd = [a.server, "-m", a.model, "--mmproj", a.mmproj, "-ngl", str(a.ngl), "-c", str(a.ctx * a.parallel), "-np", str(a.parallel),
           "--no-kv-unified", "--image-max-tokens", str(a.max_pixels // FACTOR**2 + 64), "--cache-ram", "0",
           "--ctx-checkpoints", "0", "--reasoning", "off", "--host", "127.0.0.1", "--port", str(a.port)]
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # 밖에서 끝내도 finally 에서 서버를 내린다
    proc = subprocess.Popen(cmd, stdout=sys.stderr, stderr=sys.stderr)
    failed = 0
    try:
        wait_ready(base, proc)
        for s in a.set:
            gt = json.load(open(gt_file(s)))[: a.limit or None]
            todo = [p for p in gt if not (out / f"{p['id']}.md").exists()]
            t0, toks = time.time(), 0
            with ThreadPoolExecutor(a.parallel) as ex, open(out / "_stats.jsonl", "a") as fh:
                jobs = [(p, ex.submit(one, base, p, PROMPTS[a.prompt], a)) for p in todo]
                for p, f in jobs:
                    try:
                        text, st = f.result()
                    except Exception as e:  # 한 쪽의 실패가 나머지를 멈추지 않게 하되, 끝에 실패로 알린다
                        failed += 1; print(f"[gguf_run] {p['id']} 실패: {e}", flush=True); continue
                    (out / f"{p['id']}.md").write_text(text)
                    fh.write(json.dumps(st) + "\n"); fh.flush(); toks += st["generation_tokens"]
            sec = time.time() - t0
            print(f"[gguf_run] {s} done: {len(todo)} pages, {toks} tok in {sec:.0f}s ({toks / max(sec, 1e-6):.0f} tok/s)", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
    if failed:
        raise SystemExit(f"실패한 쪽 {failed}개")


if __name__ == "__main__":
    main()
