"""実験計画 (Design of Experiments) — 自前実装.

BO の baseline(A4)および初期点(A0)に使う空間充填サンプリング。
    Latin Hypercube: 各次元を n 層に分け各層に1点、層内はランダム、
                     層の割当を次元ごとに独立シャッフル(周辺一様 + 空間充填)。
方針(ハイブリッド): 自前 LHS の層構造(各次元・各層にちょうど1点)を検証し、
scipy.stats.qmc.LatinHypercube と充填品質を突き合わせる(04-baselines.py / tests)。
"""
from __future__ import annotations

import numpy as np


def latin_hypercube(n: int, bounds: np.ndarray, seed: int = 0) -> np.ndarray:
    """bounds=(d,2) の箱の中に LHS で n 点を生成して返す (n, d)。

    手順:
      1. 各次元を [i/n, (i+1)/n) の n 層に分ける。
      2. 各層内に一様乱数で1点(層内ジッター)。
      3. 層の順序を次元ごとに独立にシャッフル(次元間の相関を消す)。
      4. [0,1]^d を bounds の箱へ線形スケール。
    """
    bounds = np.asarray(bounds, dtype=float)
    d = bounds.shape[0]
    rng = np.random.default_rng(seed)

    # (n, d): 列 j は 0..n-1 の層番号 + 層内ジッター を n で割った [0,1) 値
    strata = np.arange(n)[:, None]                       # (n, 1)
    jitter = rng.random((n, d))                          # 層内位置
    u = (strata + jitter) / n                            # (n, d) 各列は層別1点
    for j in range(d):                                   # 次元ごとに独立シャッフル
        u[:, j] = rng.permutation(u[:, j])

    lo, hi = bounds[:, 0], bounds[:, 1]
    return lo + u * (hi - lo)


def maximin_subset(pool_X: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """プール pool_X(m,d) から空間充填する k 点を貪欲 maximin(最遠点)で選ぶ。

    連続LHS→最近傍スナップは孤立点を過剰選択する人工物があるため、プール点上で
    直接「既選択集合への最小距離が最大の点」を足していく farthest-point sampling を使う。
    最初の点は seed 依存(seed 間の分散のため)。距離は呼び出し側で正規化した空間で。
    """
    pool_X = np.asarray(pool_X, float)
    m = pool_X.shape[0]
    rng = np.random.default_rng(seed)
    first = int(rng.integers(m))
    chosen = [first]
    mind = np.sqrt(np.sum((pool_X - pool_X[first]) ** 2, axis=1))  # 各点→選択集合の最小距離
    for _ in range(min(k, m) - 1):
        j = int(np.argmax(mind))                    # 最も"空いている"点
        chosen.append(j)
        dj = np.sqrt(np.sum((pool_X - pool_X[j]) ** 2, axis=1))
        mind = np.minimum(mind, dj)                 # 最小距離を更新
    return np.array(chosen, dtype=int)


def nearest_pool_indices(points: np.ndarray, pool_X: np.ndarray) -> np.ndarray:
    """生成点 points(n,d) を pool_X(m,d) の最近傍(ユークリッド)にマップし、
    重複なくプール内インデックスを返す(pool-based baseline 用, 貪欲に一意化)。"""
    points = np.asarray(points, float)
    pool_X = np.asarray(pool_X, float)
    chosen: list[int] = []
    used = np.zeros(pool_X.shape[0], dtype=bool)
    for p in points:
        d2 = np.sum((pool_X - p) ** 2, axis=1)
        d2[used] = np.inf                                # 既選択は除外
        j = int(np.argmin(d2))
        used[j] = True
        chosen.append(j)
    return np.array(chosen, dtype=int)
