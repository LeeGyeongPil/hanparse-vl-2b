"""README 그림: 목표 지표 9개에서 원본 2B · 가장 새로운 2B · 4B(hanparse-vl E-027) 견주기.

  uv run --no-project --with matplotlib python research/plot_goal.py --pred <hanparse-vl>/data/bench/pred \
      --base vllm__b2_b0 --new vllm__b2_e05_s5027=E-005 --ref vllm__e027_s5027

값은 채점 파일(_score_<세트>.json, _koocr_<세트>_noaihub.txt)에서 읽는다. docs/images/goal.{ko,en}.png 를 쓴다.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent.parent / "docs/images"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = [
    ("test_mois", "text_1mCER", "보도자료 글자", "press release text", 0.95),
    ("test_mois", "table_TEDS", "보도자료 표 TEDS", "press release tables (TEDS)", 0.95),
    ("test_mois", "order_tau", "보도자료 읽기 순서", "press release reading order", 0.95),
    ("asm", "text_1mCER", "회의록 글자", "minutes text", 0.95),
    ("asm", "order_tau", "회의록 읽기 순서", "minutes reading order", 0.95),
    ("hw2", "text_1mCER", "손글씨 글자", "handwriting text", 0.95),
    ("chart2", "chart_value_acc", "차트 수치", "chart values", 0.95),
    ("chart2", "desc_fact_acc", "차트 설명 사실", "chart description facts", 0.95),
    ("koocr_s20", "koocr", "공개 벤치마크 종합, 238쪽 표본\n(AI Hub 출처 쪽 제외)", "KoOCR-Bench total, 238-page sample\n(no AI Hub-sourced pages)", 0.90),
]


def value(run: Path, gset: str, key: str) -> float | None:
    if key == "koocr":
        f = run / f"_koocr_{gset}_noaihub.txt"
        lines = f.read_text().splitlines() if f.is_file() else []
        return next((float(b.split()[1]) for a, b in zip(lines, lines[1:]) if a.startswith("engine")), None)
    f = run / f"_score_{gset}.json"
    return json.loads(f.read_text())["agg"].get(key) if f.is_file() else None


def font() -> str:
    have = {f.name for f in font_manager.fontManager.ttflist}
    for p in Path("/mnt/c/Windows/Fonts").glob("malgun*.ttf"):
        font_manager.fontManager.addfont(p); have.add("Malgun Gothic")
    return next((n for n in ("Pretendard", "Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "Apple SD Gothic Neo") if n in have), "DejaVu Sans")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True); ap.add_argument("--base", required=True)
    ap.add_argument("--new", help="<폴더>=<이름>"); ap.add_argument("--ref", required=True)
    a = ap.parse_args()
    pred = Path(a.pred)
    runs = [(a.base, "원본 2B", "2B, untrained", ORANGE, "s")]
    if a.new:
        d, n = a.new.split("=")
        runs.append((d, f"2B {n}", f"2B {n}", BLUE, "o"))
    runs.append((a.ref, "4B E-027", "4B E-027", GREEN, "D"))
    vals = [[value(pred / d, s, k) for s, k, *_ in METRICS] for d, *_ in runs]
    lo = min(v for vs in vals for v in vs if v is not None)
    x0 = max(0.0, int((lo - 0.03) * 10) / 10)
    plt.rcParams.update({"font.family": font(), "axes.unicode_minus": False})
    OUT.mkdir(parents=True, exist_ok=True)
    n = len(METRICS); ys = list(range(n))[::-1]; w = 1.0 - x0
    for lang in ("ko", "en"):
        i = 0 if lang == "ko" else 1
        fig, ax = plt.subplots(figsize=(9, 5.6), dpi=150)
        for y, m in zip(ys, METRICS):
            ax.plot([m[4]] * 2, [y - 0.38, y + 0.38], color=MUTED, lw=1.5, zorder=1)
        off = [0.2, 0.0, -0.2] if len(runs) == 3 else [0.1, -0.1]
        for k, (_, ko, en, color, mk) in enumerate(runs):
            p = [(v, y + off[k]) for v, y in zip(vals[k], ys) if v is not None]
            ax.scatter(*zip(*p), s=60, marker=mk, color=color, edgecolors="#fff", linewidths=1, zorder=3, label=(ko, en)[i])
            x = 1.0 + w * (0.05 + 0.115 * k)  # 값은 오른쪽 열에 글자로: 색만으로 읽지 않게 한다
            ax.text(x, n - 0.4, (ko, en)[i].replace(", ", ",\n").replace(" ", "\n", 1), ha="left", va="bottom", fontsize=7.5, color=MUTED)
            for v, y, m in zip(vals[k], ys, METRICS):
                if v is not None:
                    ax.text(x, y, f"{v:.3f}", ha="left", va="center", fontsize=8, color=TEXT, fontweight="bold" if v >= m[4] else "normal")
        ax.set_yticks(ys); ax.set_yticklabels([m[2 + i] for m in METRICS], fontsize=9, color=TEXT)
        ax.set_xlim(x0, 1.0 + w * (0.05 + 0.115 * len(runs))); ax.set_ylim(-0.7, n + 0.25)
        ax.set_xticks([t / 10 for t in range(round(x0 * 10), 11)])
        ax.tick_params(axis="x", labelsize=8, colors=MUTED, length=0); ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#999")
        ax.set_title(("목표 지표 9개 — 세로 막대가 목표, 굵은 값은 목표를 넘음",
                      "Nine target metrics - vertical tick is the target, bold values pass")[i], fontsize=11, loc="left", color=TEXT, pad=14)
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.05), ncol=3)
        fig.patch.set_facecolor("#fff"); fig.tight_layout()
        fig.savefig(OUT / f"goal.{lang}.png"); plt.close(fig)
        print(OUT / f"goal.{lang}.png")


if __name__ == "__main__":
    main()
