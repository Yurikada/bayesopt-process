"""A0 解説用の図を生成する(docs/A0-dataset.md に埋め込む).

data/dataset.npz(00-dataset.py の出力)を読み、A0 の2つの主張を絵にする。
    1) a0_y_gap.png       — 強度 y の分布と「初期ベスト→全体ベスト」の伸びしろ(gap)
    2) a0_init_coverage.png — 初期8点が8次元探索空間をどれだけ薄くしか覆えていないか

出力: docs/figs/a0_*.png
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
FIGS = ROOT / "docs" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

# 日本語フォント(Windows 標準を優先。無ければ tofu になるので明示指定)
for _f in ("Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP"):
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.family"] = _f
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

BLUE, ORANGE, GREEN, GRAY = "#2a6fdb", "#e8710a", "#1a9e5c", "#888888"


def load() -> dict:
    d = np.load(ROOT / "data" / "dataset.npz", allow_pickle=True)
    return {k: d[k] for k in d.files}


def fig_gap(data: dict) -> None:
    """強度 y のヒストグラムに初期8点・best_init・global best・gap を重ねる。"""
    y = data["y"]
    init_idx = data["init_idx"]
    y_init = y[init_idx]
    best_init = float(y_init.max())
    best_all = float(y.max())
    gap = best_all - best_init

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.hist(y, bins=40, color=BLUE, alpha=0.28, edgecolor="white", label="全1030点の強度分布")
    # 初期8点を下部のラグ+散布で
    ax.plot(y_init, np.full_like(y_init, -2.0), "o", color=ORANGE, ms=8,
            clip_on=False, label="初期観測 8 点", zorder=5)
    ax.axvline(best_init, color=ORANGE, lw=2.2, ls="--",
               label=f"best_init = {best_init:.2f}(BOの出発点)")
    ax.axvline(best_all, color=GREEN, lw=2.2, ls="-",
               label=f"global best = {best_all:.2f}(到達可能な天井)")
    # gap をハイライト
    ax.axvspan(best_init, best_all, color=GREEN, alpha=0.10)
    ymax = ax.get_ylim()[1]
    ax.annotate("", xy=(best_all, ymax * 0.82), xytext=(best_init, ymax * 0.82),
                arrowprops=dict(arrowstyle="<->", color="#333", lw=1.6))
    ax.text((best_init + best_all) / 2, ymax * 0.86, f"gap = +{gap:.2f}",
            ha="center", va="bottom", fontsize=12, fontweight="bold", color="#222")

    ax.set_xlabel("圧縮強度 y(MPa)")
    ax.set_ylabel("頻度(点の数)")
    ax.set_title("A0: 埋めるべき伸びしろ(gap)— これが A3/A4 の評価基準")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(FIGS / "a0_y_gap.png", dpi=130)
    plt.close(fig)


def fig_coverage(data: dict) -> None:
    """初期8点が各特徴の範囲[min,max]内でどこにあるか(0..1正規化の帯)。"""
    X = data["X"]
    bounds = data["bounds"]              # (d, 2) = [min, max]
    names = [str(s) for s in data["feature_names"]]
    init_idx = data["init_idx"]
    pool_idx = data["pool_idx"]

    span = (bounds[:, 1] - bounds[:, 0])
    span[span == 0] = 1.0
    Xn = (X - bounds[:, 0]) / span       # 各特徴を[0,1]へ

    d = X.shape[1]
    rng = np.random.default_rng(0)
    pool_show = rng.choice(pool_idx, size=min(250, len(pool_idx)), replace=False)

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for j in range(d):
        ax.scatter(Xn[pool_show, j], np.full(len(pool_show), j),
                   color=GRAY, alpha=0.20, s=14,
                   label="候補プール(伏せた1022点の一部)" if j == 0 else None)
        ax.scatter(Xn[init_idx, j], np.full(len(init_idx), j),
                   color=ORANGE, s=70, edgecolor="white", zorder=5,
                   label="初期観測 8 点" if j == 0 else None)
    ax.set_yticks(range(d))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("各特徴の範囲内での位置(0 = min, 1 = max に正規化)")
    ax.set_title("A0: 8次元空間を初期8点は薄くしか覆えない → だから賢い次点選びが要る")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=9,
              framealpha=0.9)
    ax.set_xlim(-0.03, 1.03)
    fig.tight_layout()
    fig.savefig(FIGS / "a0_init_coverage.png", dpi=130)
    plt.close(fig)


def main() -> None:
    data = load()
    fig_gap(data)
    fig_coverage(data)
    print(f"[figs_a0] wrote -> {FIGS / 'a0_y_gap.png'}")
    print(f"[figs_a0] wrote -> {FIGS / 'a0_init_coverage.png'}")


if __name__ == "__main__":
    main()
