"""A2 — 獲得関数 EI / UCB / PI.

A1 と同じ標準化・自前GP(RBF)を初期8点で学習し、プール1022点に事後 (mu, s) を出す。
その同一事後に EI/UCB/PI を評価し、各獲得関数が「次に選ぶ1点」がどう違うかを比べる。
選点の真の強度(オラクル)も見て、貪欲(活用)寄り/探索寄りの性格を数値で確認する。

出力: out/acquisition_demo.json(+ 教材図は src/figs_a2.py が docs/figs へ)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
ROOT = SRC.parent

from lib.gp import GaussianProcess  # noqa: E402
from lib.acquisition import (  # noqa: E402
    expected_improvement, upper_confidence_bound, probability_of_improvement,
)


def main() -> None:
    d = np.load(ROOT / "data" / "dataset.npz", allow_pickle=True)
    X, y = d["X"], d["y"]
    init_idx, pool_idx = d["init_idx"], d["pool_idx"]

    Xtr_raw, ytr_raw = X[init_idx], y[init_idx]
    muX, sdX = Xtr_raw.mean(0), Xtr_raw.std(0) + 1e-12
    muy, sdy = ytr_raw.mean(), ytr_raw.std() + 1e-12
    Xtr = (Xtr_raw - muX) / sdX
    ytr = (ytr_raw - muy) / sdy
    Xpool = (X[pool_idx] - muX) / sdX

    gp = GaussianProcess(kernel="rbf", n_restarts=8, seed=0).fit(Xtr, ytr)
    mu, s = gp.predict(Xpool)                 # 標準化空間の事後
    y_best = float(ytr.max())                 # 標準化空間の現ベスト

    global_best = float(y.max())
    best_init_raw = float(ytr_raw.max())

    acqs = {
        "ei": expected_improvement(mu, s, y_best, xi=0.01),
        "ucb": upper_confidence_bound(mu, s, kappa=2.0),
        "pi": probability_of_improvement(mu, s, y_best, xi=0.01),
    }

    report: dict = {
        "n_train": int(len(init_idx)), "n_pool": int(len(pool_idx)),
        "best_init_raw": best_init_raw, "global_best_raw": global_best,
        "picks": {},
    }
    print(f"[A2] best_init(raw)={best_init_raw:.2f}  global_best(raw)={global_best:.2f}")
    print(f"[A2] {'acq':4s} {'pick_pool_pos':>13s} {'true_y(raw)':>12s} "
          f"{'mu(std)':>8s} {'s(std)':>7s}  改善?")
    for name, val in acqs.items():
        j = int(np.argmax(val))               # プール内での選点位置
        gi = int(pool_idx[j])                  # 元データ行番号
        true_y = float(y[gi])                  # オラクルの真の強度
        improved = true_y > best_init_raw
        report["picks"][name] = {
            "pool_pos": j, "global_row": gi, "true_y_raw": true_y,
            "mu_std": float(mu[j]), "s_std": float(s[j]),
            "acq_value": float(val[j]), "improves_over_init": bool(improved),
        }
        print(f"[A2] {name:4s} {j:13d} {true_y:12.2f} {mu[j]:8.3f} {s[j]:7.3f}"
              f"  {'YES' if improved else 'no'}")

    # EI と UCB が同じ点を選んだか
    same = report["picks"]["ei"]["global_row"] == report["picks"]["ucb"]["global_row"]
    report["ei_ucb_same_pick"] = bool(same)
    print(f"[A2] EI と UCB は同じ点を選んだか: {same}")

    out = ROOT / "out" / "acquisition_demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[A2] saved -> {out}")


if __name__ == "__main__":
    main()
