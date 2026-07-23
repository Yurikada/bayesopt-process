"""ガウス過程回帰(自前実装).

fit:     周辺対数尤度 log p(y|X) を最大化して (lengthscale, variance, noise) を推定。
         K = k(X,X) + noise*I を Cholesky K = L L^T で分解し数値安定に解く。
             log p(y|X) = -1/2 y^T K^-1 y - 1/2 log|K| - n/2 log(2pi)
             y^T K^-1 y = alpha^T y  (alpha = L^-T L^-1 y),  log|K| = 2 sum(log diag L)
predict: 事後平均 mu* = K_*^T alpha, 事後分散 s2* = k(x*,x*) - v^T v (v = L^-1 K_*)。

「何を最適化しているか」を説明できることが学習目標(scheme.md A1)。
最適化ルーチン(L-BFGS)だけ scipy に委ね、尤度・事後分布の数式は自前で持つ。
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from lib.kernels import KERNELS


class GaussianProcess:
    def __init__(self, kernel: str = "rbf", jitter: float = 1e-8,
                 n_restarts: int = 5, seed: int = 0) -> None:
        if kernel not in KERNELS:
            raise ValueError(f"unknown kernel {kernel!r}; choose {list(KERNELS)}")
        self.kernel_name = kernel
        self._k = KERNELS[kernel]
        self.jitter = jitter
        self.n_restarts = n_restarts
        self.rng = np.random.default_rng(seed)
        # fit 後に埋まる
        self.X_: np.ndarray | None = None
        self.y_: np.ndarray | None = None
        self.lengthscale_ = 1.0
        self.variance_ = 1.0
        self.noise_ = 1e-2
        self.L_ = None
        self.alpha_ = None
        self.lml_ = None

    # --- 内部: 与えたハイパラで (Cholesky, alpha, 負のLML) を計算 ---
    def _build(self, theta: np.ndarray, X: np.ndarray, y: np.ndarray):
        lengthscale, variance, noise = np.exp(theta)  # 正値制約は log で担保
        K = self._k(X, X, lengthscale, variance)
        K[np.diag_indices_from(K)] += noise + self.jitter * variance
        c, low = cho_factor(K, lower=True)
        alpha = cho_solve((c, low), y)
        # log|K| = 2 sum(log diag(L))
        logdet = 2.0 * np.sum(np.log(np.diag(c)))
        n = X.shape[0]
        lml = -0.5 * y @ alpha - 0.5 * logdet - 0.5 * n * np.log(2 * np.pi)
        return (c, low), alpha, lml

    def _neg_lml(self, theta, X, y) -> float:
        try:
            _, _, lml = self._build(theta, X, y)
            return -lml
        except np.linalg.LinAlgError:
            return 1e25  # 非正定 → 大きな損失で回避

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianProcess":
        X = np.asarray(X, float)
        y = np.asarray(y, float).ravel()
        self.X_, self.y_ = X, y

        # log 空間の探索範囲(標準化済み X, y を前提)
        bounds = [(np.log(1e-2), np.log(1e2)),   # lengthscale
                  (np.log(1e-3), np.log(1e1)),   # variance(信号分散)
                  (np.log(1e-6), np.log(1e0))]   # noise
        # 既定 + ランダム多スタート(尤度は多峰なので局所解回避)
        inits = [np.log([1.0, 1.0, 1e-2])]
        for _ in range(self.n_restarts):
            inits.append(np.array([self.rng.uniform(lo, hi) for lo, hi in bounds]))

        best = None
        for t0 in inits:
            res = minimize(self._neg_lml, t0, args=(X, y),
                           method="L-BFGS-B", bounds=bounds)
            if best is None or res.fun < best.fun:
                best = res

        (c, low), alpha, lml = self._build(best.x, X, y)
        self.lengthscale_, self.variance_, self.noise_ = np.exp(best.x)
        self.L_, self._low_, self.alpha_, self.lml_ = c, low, alpha, lml
        return self

    def predict(self, Xstar: np.ndarray, return_std: bool = True,
                include_noise: bool = False):
        """事後平均 mu と(必要なら)標準偏差を返す。"""
        Xstar = np.asarray(Xstar, float)
        Ks = self._k(self.X_, Xstar, self.lengthscale_, self.variance_)  # (n, m)
        mu = Ks.T @ self.alpha_
        if not return_std:
            return mu
        v = cho_solve((self.L_, self._low_), Ks)          # K^-1 K_*
        kss = np.full(Xstar.shape[0], self.variance_)     # k(x*,x*) = variance
        s2 = kss - np.einsum("ij,ij->j", Ks, v)           # 対角のみ
        if include_noise:
            s2 = s2 + self.noise_
        s2 = np.maximum(s2, 1e-12)
        return mu, np.sqrt(s2)

    def log_marginal_likelihood(self) -> float:
        return float(self.lml_)

    def __repr__(self) -> str:
        return (f"GaussianProcess(kernel={self.kernel_name}, "
                f"l={self.lengthscale_:.3g}, var={self.variance_:.3g}, "
                f"noise={self.noise_:.3g}, lml={self.lml_:.3f})")
