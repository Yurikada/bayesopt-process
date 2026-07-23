"""A1 — GP代理モデル(自前 ↔ ライブラリ).

A0 の初期8点で自前GP(RBF / Matern-5/2 両方)を学習し、同じ標準化データで学習した
sklearn の GaussianProcessRegressor と、予測平均・予測標準偏差・周辺尤度を突き合わせる。
ハイブリッド検証: 一致すれば自前実装の正しさの傍証、ずれれば理由を scheme.md A1 に書く。

標準化: X, y とも学習点(8点)の統計で z-score(実運用のGPと同じ)。
出力: out/surrogate_check.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))           # `from lib...` を可能に
ROOT = SRC.parent

from lib.gp import GaussianProcess      # noqa: E402


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    d = np.load(ROOT / "data" / "dataset.npz", allow_pickle=True)
    X, y = d["X"], d["y"]
    init_idx, pool_idx = d["init_idx"], d["pool_idx"]

    Xtr_raw, ytr_raw = X[init_idx], y[init_idx]
    # 学習点の統計で標準化(テスト側にも同じ変換を適用)
    muX, sdX = Xtr_raw.mean(0), Xtr_raw.std(0) + 1e-12
    muy, sdy = ytr_raw.mean(), ytr_raw.std() + 1e-12
    Xtr = (Xtr_raw - muX) / sdX
    ytr = (ytr_raw - muy) / sdy

    # テスト = プールから 200 点サンプル(予測の突き合わせ用)
    rng = np.random.default_rng(0)
    te = rng.choice(pool_idx, size=min(200, len(pool_idx)), replace=False)
    Xte = (X[te] - muX) / sdX

    report: dict = {"n_train": int(len(init_idx)), "n_test": int(len(te))}

    # --- 自前GP(2カーネル)---
    self_pred = {}
    for kname in ("rbf", "matern52"):
        gp = GaussianProcess(kernel=kname, n_restarts=8, seed=0).fit(Xtr, ytr)
        mu, sd = gp.predict(Xte)
        self_pred[kname] = (mu, sd)
        report[f"self_{kname}"] = {
            "lengthscale": float(gp.lengthscale_),
            "variance": float(gp.variance_),
            "noise": float(gp.noise_),
            "lml": gp.log_marginal_likelihood(),
        }
        print(f"[A1] self  {kname:9s}: {gp!r}")

    # --- sklearn GP(RBF)を同じ標準化データで ---
    try:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import (RBF, Matern, WhiteKernel,
                                                      ConstantKernel as C)
        sk_kernels = {
            "rbf": C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2))
                   + WhiteKernel(1e-2, (1e-6, 1e0)),
            "matern52": C(1.0, (1e-3, 1e3)) * Matern(1.0, (1e-2, 1e2), nu=2.5)
                        + WhiteKernel(1e-2, (1e-6, 1e0)),
        }
        for kname, kern in sk_kernels.items():
            gpr = GaussianProcessRegressor(kernel=kern, normalize_y=False,
                                           n_restarts_optimizer=8,
                                           random_state=0).fit(Xtr, ytr)
            mu_sk, sd_sk = gpr.predict(Xte, return_std=True)
            mu_s, sd_s = self_pred[kname]
            report[f"sklearn_{kname}"] = {
                "lml": float(gpr.log_marginal_likelihood_value_),
                "kernel": str(gpr.kernel_),
                "corr_mean_vs_self": pearson(mu_s, mu_sk),
                "corr_std_vs_self": pearson(sd_s, sd_sk),
                "rmse_mean_vs_self": float(np.sqrt(np.mean((mu_s - mu_sk) ** 2))),
            }
            print(f"[A1] sklearn {kname:9s}: lml={gpr.log_marginal_likelihood_value_:.3f} "
                  f"corr(mean)={report[f'sklearn_{kname}']['corr_mean_vs_self']:.4f} "
                  f"corr(std)={report[f'sklearn_{kname}']['corr_std_vs_self']:.4f}")
    except Exception as e:  # noqa: BLE001
        report["sklearn_error"] = f"{type(e).__name__}: {e}"
        print(f"[A1] sklearn 比較スキップ: {e}")

    out = ROOT / "out" / "surrogate_check.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[A1] saved -> {out}")


if __name__ == "__main__":
    main()
