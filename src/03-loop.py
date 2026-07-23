"""A3 — 逐次ベイズ最適化ループ.

A1(自前GP) と A2(獲得関数) を結合し、初期8点から実際に最適化を回す。
1反復: GP再fit -> プール上で獲得関数を最大化 -> argmax点を"評価"(オラクル開示)
       -> 観測に追加・プールから除外 -> best-so-far を記録。
EI を主軸に UCB / PI も併走させ、best-so-far 曲線で gap(+15.65)を何反復で埋めるか測る。
(Random / Latin Hypercube などのベースライン比較は A4。)

出力: out/loop_result.json, docs/figs/a3_best_so_far.png
"""
from __future__ import annotations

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

from lib.gp import GaussianProcess  # noqa: E402
from lib.acquisition import (  # noqa: E402
    expected_improvement, upper_confidence_bound, probability_of_improvement,
)

for _f in ("Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP"):
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.family"] = _f
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

GREEN, ORANGE, PURPLE, GRAY = "#1a9e5c", "#e8710a", "#8e44ad", "#888888"


def acquire(name: str, mu, s, y_best_std, xi=0.01, kappa=2.0):
    """獲得関数を名前で切り替えて評価(UCB は y_best 不要)。"""
    if name == "ei":
        return expected_improvement(mu, s, y_best_std, xi=xi)
    if name == "pi":
        return probability_of_improvement(mu, s, y_best_std, xi=xi)
    if name == "ucb":
        return upper_confidence_bound(mu, s, kappa=kappa)
    raise ValueError(name)


def run_bo(X, y, init_idx, pool_idx, acq_name: str, budget: int):
    """1つの獲得関数で BO を budget 反復回し、best-so-far 曲線と選点を返す。"""
    D = list(int(i) for i in init_idx)          # 観測済み行番号
    pool = list(int(i) for i in pool_idx)       # 候補行番号
    best = float(y[D].max())
    curve = [best]                              # 反復0 = 初期ベスト
    picks = []
    for _ in range(budget):
        Xtr_raw, ytr_raw = X[D], y[D]
        muX, sdX = Xtr_raw.mean(0), Xtr_raw.std(0) + 1e-12
        muy, sdy = ytr_raw.mean(), ytr_raw.std() + 1e-12
        Xtr = (Xtr_raw - muX) / sdX
        ytr = (ytr_raw - muy) / sdy

        gp = GaussianProcess(kernel="rbf", n_restarts=5, seed=0).fit(Xtr, ytr)
        Xpool = (X[pool] - muX) / sdX
        mu, s = gp.predict(Xpool)

        val = acquire(acq_name, mu, s, float(ytr.max()))
        j = int(np.argmax(val))                 # プール内位置
        gi = pool.pop(j)                        # 選点(行番号)をプールから除外
        D.append(gi)
        best = max(best, float(y[gi]))
        curve.append(best)
        picks.append({"row": gi, "true_y": float(y[gi])})
    return curve, picks


def iters_to_reach(curve, target, tol=1e-9):
    """best-so-far が target に到達した最初の反復番号(未到達なら None)。"""
    for t, v in enumerate(curve):
        if v >= target - tol:
            return t
    return None


def main() -> None:
    d = np.load(ROOT / "data" / "dataset.npz", allow_pickle=True)
    X, y = d["X"], d["y"]
    init_idx, pool_idx = d["init_idx"], d["pool_idx"]

    global_best = float(y.max())
    best_init = float(y[init_idx].max())
    budget = 15

    report = {
        "budget": budget, "best_init": best_init, "global_best": global_best,
        "gap": global_best - best_init, "runs": {},
    }

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.axhline(global_best, color=GRAY, ls="-", lw=1.6,
               label=f"global best = {global_best:.2f}(天井)")
    ax.axhline(best_init, color=GRAY, ls=":", lw=1.4,
               label=f"best_init = {best_init:.2f}(出発点)")

    # 3曲線はほぼ重なるので線種で見分ける(EI=実線, UCB=破線, PI=点線)
    styles = {"ei": (GREEN, "-", "o"), "ucb": (ORANGE, "--", "s"),
              "pi": (PURPLE, ":", "^")}
    print(f"[A3] budget={budget}  best_init={best_init:.2f}  "
          f"global_best={global_best:.2f}  gap={global_best-best_init:+.2f}")
    for name in ("ei", "ucb", "pi"):
        curve, picks = run_bo(X, y, init_idx, pool_idx, name, budget)
        hit = iters_to_reach(curve, global_best)
        report["runs"][name] = {
            "curve": curve, "reached_global_at": hit,
            "final_best": curve[-1], "picks": picks,
        }
        col, ls, mk = styles[name]
        ax.plot(range(len(curve)), curve, color=col, lw=2.0, ls=ls,
                marker=mk, ms=5, label=f"{name.upper()}"
                + (f"(天井到達 {hit}反復)" if hit is not None else "(未到達)"))
        print(f"[A3] {name:4s}: final_best={curve[-1]:.2f}  "
              f"reached_global_at={hit}")

    ax.set_xlabel("反復回数(追加した実験の数)")
    ax.set_ylabel("best-so-far(到達した最高強度 MPa)")
    ax.set_title("A3: 逐次BOが gap(+{:.2f})を何反復で埋めるか".format(
        global_best - best_init))
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIGS / "a3_best_so_far.png", dpi=130)
    plt.close(fig)

    out = ROOT / "out" / "loop_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[A3] saved -> {out}")
    print(f"[A3] wrote -> {FIGS / 'a3_best_so_far.png'}")


if __name__ == "__main__":
    main()
