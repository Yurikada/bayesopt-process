"""獲得関数(自前実装).

GP 事後 (mu, s) と現時点ベスト y_best から次点の有望度を返す。導出は docs/A2-acquisition.md。
    改善量 I(x) = max(0, f(x) - y_best - xi),  f(x) ~ N(mu, s^2)
    EI  = E[I] = (mu - y_best - xi) * Phi(z) + s * phi(z),  z = (mu - y_best - xi)/s
    PI  = P(I>0) = Phi(z)                       (改善の"確率"のみ、幅を見ない)
    UCB = mu + kappa * s                        (予測 + 不確かさ*係数)
探索・活用は xi / kappa が制御する(scheme.md A2)。

方針(ハイブリッド): 標準正規の Phi/phi を自前で持ち(erf は基本特殊関数として使用)、
scipy.stats.norm と突き合わせて一致を確認する(02-acquisition.py)。
s->0(不確かさゼロ)では z が発散するため、EI/PI は確定極限に場合分けする:
    EI -> max(0, mu - y_best - xi),   PI -> 1{mu > y_best + xi}
"""
from __future__ import annotations

from math import erf as _erf_scalar

import numpy as np

# --- 標準正規の pdf / cdf(自前) ---
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
_SQRT2 = np.sqrt(2.0)
_erf = np.vectorize(_erf_scalar, otypes=[float])  # erf を要素ごとに(基本特殊関数)


def norm_pdf(z: np.ndarray) -> np.ndarray:
    """標準正規密度 phi(z) = exp(-z^2/2)/sqrt(2 pi)。"""
    z = np.asarray(z, dtype=float)
    return _INV_SQRT_2PI * np.exp(-0.5 * z * z)


def norm_cdf(z: np.ndarray) -> np.ndarray:
    """標準正規累積 Phi(z) = 1/2 (1 + erf(z/sqrt2))。"""
    z = np.asarray(z, dtype=float)
    return 0.5 * (1.0 + _erf(z / _SQRT2))


def _z(mu: np.ndarray, s: np.ndarray, y_best: float, xi: float):
    """改善マージン imp = mu - y_best - xi と、s>0 のマスク・安全な z を返す。"""
    mu = np.asarray(mu, dtype=float)
    s = np.asarray(s, dtype=float)
    imp = mu - y_best - xi
    pos = s > 0.0
    # s=0 での 0除算を避けるため、分母を安全化してから pos で上書きする
    s_safe = np.where(pos, s, 1.0)
    z = imp / s_safe
    return imp, s, pos, z


def expected_improvement(mu, s, y_best: float, xi: float = 0.01) -> np.ndarray:
    """期待改善 EI = imp*Phi(z) + s*phi(z)。s->0 では max(0, imp) に収束。"""
    imp, s, pos, z = _z(mu, s, y_best, xi)
    ei = imp * norm_cdf(z) + s * norm_pdf(z)
    ei = np.where(pos, ei, np.maximum(imp, 0.0))   # s=0 の確定極限
    return np.maximum(ei, 0.0)                       # 数値誤差の微小負を床止め


def probability_of_improvement(mu, s, y_best: float, xi: float = 0.01) -> np.ndarray:
    """改善確率 PI = Phi(z)。s->0 では 1{imp>0}(改善するか否かの確定)。"""
    imp, s, pos, z = _z(mu, s, y_best, xi)
    pi = norm_cdf(z)
    return np.where(pos, pi, (imp > 0.0).astype(float))


def upper_confidence_bound(mu, s, kappa: float = 2.0) -> np.ndarray:
    """上側信頼限界 UCB = mu + kappa*s(最大化なので上側を攻める)。"""
    mu = np.asarray(mu, dtype=float)
    s = np.asarray(s, dtype=float)
    return mu + kappa * s


# 名前 -> 関数(02-acquisition.py から切り替えて使う)
ACQUISITIONS = {
    "ei": expected_improvement,
    "pi": probability_of_improvement,
    "ucb": upper_confidence_bound,
}
