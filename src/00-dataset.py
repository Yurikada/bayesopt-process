"""A0 — データセットと探索空間.

「少量実験データのベイズ最適化」を公開データで再現する pool-based in-silico BO の
土台を作る。実データの1行を「1回の実験」とみなし、入力 X(配合)→ 出力 y(強度)。
最初に少数 n0 点だけ観測済みとし、残りを候補プールとして伏せる。BO は次にどの実験を
やるかをプールから選び、y の最大を最少実験回数で当てにいく(A3 以降)。

題材: UCI Concrete Compressive Strength(配合8変数 → 圧縮強度、n≈1030、最大化)。

設計判断(scheme.md A0):
    - pool-based(候補リストから次を選ぶ)= 製造現場の「次の実験選定」に対応
    - 最大化問題(強度を最大化)
    - 標準化は A1(GP)側で行い、ここでは生の X と探索空間 bounds を保存
    - 初期点 n0 は seed 固定のランダム抽出(再現性)

出力: data/dataset.npz
    X (n,d), y (n,), feature_names (d,), bounds (d,2),
    init_idx (n0,), pool_idx (n-n0,), seed, objective
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    """config.json があれば優先、なければ config.example.json を使う。"""
    for name in ("config.json", "config.example.json"):
        p = ROOT / name
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


def load_concrete() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """OpenML から Concrete Compressive Strength を取得して X, y, 特徴名を返す。

    data_id=44959 は clean 版(1030x9, 目的列 'strength', 特徴8つ全て数値)。
    """
    ds = fetch_openml(data_id=44959, as_frame=True, parser="auto")
    frame = ds.frame.apply(lambda c: c.astype(float))
    # 目的列(圧縮強度)。取得できないケースは最後の列にフォールバック
    target_col = ds.target.name if ds.target is not None else frame.columns[-1]
    if target_col not in frame.columns:
        target_col = frame.columns[-1]
    feature_names = [c for c in frame.columns if c != target_col]
    X = frame[feature_names].to_numpy(dtype=float)
    y = frame[target_col].to_numpy(dtype=float)
    return X, y, feature_names


def main() -> None:
    cfg = load_config()
    seed = int(cfg.get("seed", 0))
    n_initial = int(cfg.get("n_initial", 8))
    objective = cfg.get("objective", "maximize")
    data_dir = ROOT / cfg.get("data_dir", "data")
    data_dir.mkdir(parents=True, exist_ok=True)

    X, y, feature_names = load_concrete()
    n, d = X.shape

    # 探索空間 = 各特徴のデータ範囲(pool-based では実在候補の包絡)
    bounds = np.column_stack([X.min(axis=0), X.max(axis=0)])

    # 初期観測点をランダム抽出、残りをプールに
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    init_idx = np.sort(perm[:n_initial])
    pool_idx = np.sort(perm[n_initial:])

    out = data_dir / "dataset.npz"
    np.savez(
        out,
        X=X,
        y=y,
        feature_names=np.array(feature_names, dtype=object),
        bounds=bounds,
        init_idx=init_idx,
        pool_idx=pool_idx,
        seed=seed,
        objective=objective,
    )

    # --- Observed 用サマリ(scheme.md A0 にそのまま転記できる形で表示) ---
    best_all = y.max() if objective == "maximize" else y.min()
    best_init = (y[init_idx].max() if objective == "maximize"
                 else y[init_idx].min())
    print(f"[A0] saved -> {out}")
    print(f"[A0] n={n}, d={d}, objective={objective}, seed={seed}")
    print(f"[A0] features: {feature_names}")
    print(f"[A0] y: min={y.min():.2f} max={y.max():.2f} "
          f"mean={y.mean():.2f} std={y.std():.2f}")
    print(f"[A0] initial n0={n_initial}: best_init={best_init:.2f} "
          f"(vs global best={best_all:.2f}); gap={best_all - best_init:+.2f}")
    print(f"[A0] pool size={len(pool_idx)} (BO はここから次点を選ぶ)")


if __name__ == "__main__":
    main()
