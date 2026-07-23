"""RBF / Matern カーネル(自前実装).

カーネル k(x, x') は「2点の似てる度合い(共分散)」。GP はこれで
共分散行列 K = k(X, X) を作り、K + sigma_n^2 I を解いて予測する。
標準化済みの X(等方 lengthscale で妥当)を前提とする。

scheme.md A1 の設計判断: RBF は無限回微分可能で滑らかすぎる。
Matern-5/2 は2回微分可能で、実プロセスのやや粗い応答に向くとされる。
"""
from __future__ import annotations

import numpy as np


def _sqdist(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    """全ペアの二乗ユークリッド距離 ||x_i - x_j||^2 を返す (n1, n2)。"""
    # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b (数値誤差で微小負になるので clip)
    s1 = np.sum(X1**2, axis=1)[:, None]
    s2 = np.sum(X2**2, axis=1)[None, :]
    d2 = s1 + s2 - 2.0 * X1 @ X2.T
    return np.maximum(d2, 0.0)


def rbf(X1: np.ndarray, X2: np.ndarray,
        lengthscale: float, variance: float) -> np.ndarray:
    """RBF(ガウス)カーネル: k = variance * exp(-0.5 * ||x-x'||^2 / l^2)。"""
    d2 = _sqdist(X1, X2)
    return variance * np.exp(-0.5 * d2 / (lengthscale**2))


def matern52(X1: np.ndarray, X2: np.ndarray,
             lengthscale: float, variance: float) -> np.ndarray:
    """Matern-5/2: k = variance * (1 + s + s^2/3) * exp(-s), s = sqrt(5) r / l。"""
    r = np.sqrt(_sqdist(X1, X2))
    s = np.sqrt(5.0) * r / lengthscale
    return variance * (1.0 + s + s**2 / 3.0) * np.exp(-s)


# 名前 -> 関数 の対応表(GP から切り替えて使う)
KERNELS = {"rbf": rbf, "matern52": matern52}
