"""A4 — ベースラインとサンプル効率.

Random / Latin Hypercube (lib.doe) を BO(EI) と同じ予算で回し、best-so-far を
複数 seed(初期分割を変える)で平均±分散比較。BO のサンプル効率を定量化する。

初期分割は A0 と同じ流儀で seed ごとに作り直す(平均±分散が「初期運」でなく
「手法の差」を測るため)。BO ループは A3 の run_bo を再利用。

出力: out/efficiency.json, docs/figs/a4_efficiency.png
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
ROOT = SRC.parent
FIGS = ROOT / "docs" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

from lib.doe import maximin_subset  # noqa: E402

# A3 の run_bo を再利用(番号付きファイル名なので importlib で読み込む)
_spec = importlib.util.spec_from_file_location("loop03", SRC / "03-loop.py")
_loop03 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_loop03)
run_bo = _loop03.run_bo

for _f in ("Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP"):
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.family"] = _f
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

GREEN, BLUE, ORANGE, GRAY = "#1a9e5c", "#2a6fdb", "#e8710a", "#888888"


def split(n: int, n0: int, seed: int):
    """A0 と同じ流儀: seed でシャッフルし先頭 n0 を初期点、残りをプールに。"""
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[:n0]), np.sort(perm[n0:])


def running_best(ys: np.ndarray, start: float) -> list[float]:
    """初期ベスト start から、順に開示された ys の best-so-far 曲線。"""
    curve = [start]
    b = start
    for v in ys:
        b = max(b, float(v))
        curve.append(b)
    return curve


def run_random(X, y, init_idx, pool_idx, budget, seed):
    start = float(y[init_idx].max())
    rng = np.random.default_rng(1000 + seed)
    pick = rng.choice(pool_idx, size=budget, replace=False)
    return running_best(y[pick], start)


def run_maximin(X, y, init_idx, pool_idx, budget, seed):
    """空間充填ベースライン: プールから maximin(最遠点)で budget 点を選ぶ。"""
    start = float(y[init_idx].max())
    bounds = np.column_stack([X.min(0), X.max(0)])
    span = bounds[:, 1] - bounds[:, 0]
    span[span == 0] = 1.0
    pool_n = (X[pool_idx] - bounds[:, 0]) / span               # [0,1] 正規化空間
    rel = maximin_subset(pool_n, budget, seed=2000 + seed)     # プール点上で直接充填
    pick = pool_idx[rel]
    return running_best(y[pick], start)


def main() -> None:
    d = np.load(ROOT / "data" / "dataset.npz", allow_pickle=True)
    X, y = d["X"], d["y"]
    n, n0 = X.shape[0], int(len(d["init_idx"]))
    global_best = float(y.max())
    budget, n_seeds = 15, 20

    methods = ["BO(EI)", "Random", "空間充填(maximin)"]
    curves = {m: [] for m in methods}       # seedごとの best-so-far 曲線
    for seed in range(n_seeds):
        init_idx, pool_idx = split(n, n0, seed)
        c_bo, _ = run_bo(X, y, init_idx, pool_idx, "ei", budget)
        curves["BO(EI)"].append(c_bo)
        curves["Random"].append(run_random(X, y, init_idx, pool_idx, budget, seed))
        curves["空間充填(maximin)"].append(
            run_maximin(X, y, init_idx, pool_idx, budget, seed))

    # 集計(平均±標準偏差)と指標
    report = {"budget": budget, "n_seeds": n_seeds, "global_best": global_best,
              "methods": {}}
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    ax.axhline(global_best, color=GRAY, lw=1.6, label=f"global best = {global_best:.2f}")
    xs = np.arange(budget + 1)
    for m, col in zip(methods, [GREEN, BLUE, ORANGE]):
        arr = np.array(curves[m])                    # (n_seeds, budget+1)
        mean, sd = arr.mean(0), arr.std(0)
        ax.plot(xs, mean, color=col, lw=2.2, marker="o", ms=3, label=m)
        ax.fill_between(xs, mean - sd, mean + sd, color=col, alpha=0.15)
        # 天井到達反復(seedごと, 未到達は budget+1 として集計)
        reach = [next((t for t, v in enumerate(c) if v >= global_best - 1e-9),
                      budget + 1) for c in curves[m]]
        report["methods"][m] = {
            "final_best_mean": float(mean[-1]), "final_best_std": float(sd[-1]),
            "reached_global_frac": float(np.mean([r <= budget for r in reach])),
            "reach_iter_median": float(np.median(reach)),
        }
        print(f"[A4] {m:9s} final={mean[-1]:.2f}±{sd[-1]:.2f}  "
              f"天井到達率={report['methods'][m]['reached_global_frac']:.0%}  "
              f"到達反復中央値={report['methods'][m]['reach_iter_median']:.0f}")

    ax.set_xlabel(f"反復回数(追加実験の数)  ※{n_seeds}種の初期分割で平均±1σ")
    ax.set_ylabel("best-so-far(平均 MPa)")
    ax.set_title("A4: BO は少ない実験で天井へ — Random / 空間充填 との差")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIGS / "a4_efficiency.png", dpi=130)
    plt.close(fig)

    out = ROOT / "out" / "efficiency.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[A4] saved -> {out}")
    print(f"[A4] wrote -> {FIGS / 'a4_efficiency.png'}")


if __name__ == "__main__":
    main()
