"""A5a — 観測ノイズ下の挙動.

これまでのオラクルは決定論的だった。本物の実験は測定ばらつきを持つ:
    y_obs = y_true + N(0, sigma^2)   (点を"実験"するたび違う値)
GP のノイズ sigma_n^2 はもう下限に張り付かず推定対象になる。

重要: Random / 空間充填は観測値を見ずに点を選ぶので「サンプルした真値の best」は
ノイズ不変。BO の優位が出るのは**最終推奨点の質**:
    BO      -> GP事後平均の argmax を推奨(ノイズを平滑化, 頑健)
    素朴法  -> 観測値が最大の点を推奨(ノイズで水増しされたハズレを掴む)
そこで指標は「各手法の最終推奨点の真の強度」を noise レベル別に測る(A4仮説の検証)。

出力: out/noise.json, docs/figs/a5a_noise.png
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

from lib.gp import GaussianProcess  # noqa: E402
from lib.acquisition import expected_improvement  # noqa: E402
from lib.doe import maximin_subset  # noqa: E402

for _f in ("Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP"):
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.family"] = _f
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

GREEN, BLUE, ORANGE, GRAY = "#1a9e5c", "#2a6fdb", "#e8710a", "#888888"


def split(n, n0, seed):
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[:n0]), np.sort(perm[n0:])


def _fit_predict(Xtr_raw, yobs_raw, Xq_raw):
    """観測(ノイズ入り)で GP を学習し、Xq の事後 (mu,s) を生の y スケールで返す。"""
    muX, sdX = Xtr_raw.mean(0), Xtr_raw.std(0) + 1e-12
    muy, sdy = yobs_raw.mean(), yobs_raw.std() + 1e-12
    gp = GaussianProcess(kernel="rbf", n_restarts=4, seed=0).fit(
        (Xtr_raw - muX) / sdX, (yobs_raw - muy) / sdy)
    mu, s = gp.predict((Xq_raw - muX) / sdX)
    return mu * sdy + muy, s * sdy, gp.noise_ * sdy**2


def run_bo_noisy(X, y, init_idx, pool_idx, budget, sigma, seed, noise_aware=False):
    """ノイズ入りオラクルで BO。返り値: (推奨点の真値, サンプル真値best)。

    noise_aware=False: incumbent(EIの y_best) = ノイズ入り観測の最大(素朴)。
    noise_aware=True : incumbent = 評価済み点の事後平均の最大(denoise済み)。
    """
    rng = np.random.default_rng(7000 + seed)
    D = list(int(i) for i in init_idx)
    pool = list(int(i) for i in pool_idx)
    yobs = {i: float(y[i] + rng.normal(0, sigma)) for i in D}   # 初期も観測ノイズ

    for _ in range(budget):
        Xtr = X[D]; yv = np.array([yobs[i] for i in D])
        muX, sdX = Xtr.mean(0), Xtr.std(0) + 1e-12
        muy, sdy = yv.mean(), yv.std() + 1e-12
        gp = GaussianProcess(kernel="rbf", n_restarts=4, seed=0).fit(
            (Xtr - muX) / sdX, (yv - muy) / sdy)
        mu, s = gp.predict((X[pool] - muX) / sdX)
        if noise_aware:                                 # 事後平均の最大を incumbent に
            mu_tr, _ = gp.predict((Xtr - muX) / sdX)
            y_best = float(mu_tr.max())
        else:                                           # ノイズ入り観測の最大(素朴)
            y_best = float(((yv - muy) / sdy).max())
        ei = expected_improvement(mu, s, y_best, xi=0.01)
        j = int(np.argmax(ei))
        gi = pool.pop(j)
        D.append(gi)
        yobs[gi] = float(y[gi] + rng.normal(0, sigma))

    # 最終推奨 = 評価済み点の中で GP 事後平均が最大の点(in-sample のノイズ平滑化)。
    # 素朴法(観測最大で推奨)と同じ土俵(評価済み点から選ぶ)で比べるのが公平。
    Xtr = X[D]; yv = np.array([yobs[i] for i in D])
    mu_D, _, _ = _fit_predict(Xtr, yv, Xtr)
    rec = D[int(np.argmax(mu_D))]
    sampled_best_true = float(y[D].max())
    return float(y[rec]), sampled_best_true


def run_naive_noisy(X, y, init_idx, pool_idx, budget, sigma, seed, method):
    """観測非依存で点を選ぶ素朴法。推奨 = 観測値(ノイズ入り)が最大の点の真値。"""
    rng = np.random.default_rng(9000 + seed)
    init = list(int(i) for i in init_idx)
    if method == "random":
        picks = list(np.random.default_rng(1000 + seed).choice(
            pool_idx, size=budget, replace=False))
    else:  # maximin(空間充填)
        bounds = np.column_stack([X.min(0), X.max(0)])
        span = bounds[:, 1] - bounds[:, 0]; span[span == 0] = 1.0
        pool_n = (X[pool_idx] - bounds[:, 0]) / span
        rel = maximin_subset(pool_n, budget, seed=2000 + seed)
        picks = list(pool_idx[rel])
    evaluated = init + [int(p) for p in picks]
    yobs = np.array([y[i] + rng.normal(0, sigma) for i in evaluated])
    rec = evaluated[int(np.argmax(yobs))]            # "観測が最大"を信じて推奨
    return float(y[rec]), float(y[evaluated].max())


def main() -> None:
    d = np.load(ROOT / "data" / "dataset.npz", allow_pickle=True)
    X, y = d["X"], d["y"]
    n, n0 = X.shape[0], int(len(d["init_idx"]))
    global_best = float(y.max())
    budget, n_seeds = 15, 12
    sigmas = [0.0, 2.0, 4.0, 8.0, 12.0]     # MPa (参考: y の std ~16.7)

    methods = ["BO(素朴EI)", "BO(noise-aware)", "Random", "空間充填(maximin)"]
    # rec[method][sigma] = seedごとの推奨点真値のリスト
    rec = {m: {s: [] for s in sigmas} for m in methods}
    report = {"budget": budget, "n_seeds": n_seeds, "global_best": global_best,
              "sigmas": sigmas, "y_std": float(y.std()), "recommend_true": {}}

    for seed in range(n_seeds):
        init_idx, pool_idx = split(n, n0, seed)
        for sig in sigmas:
            r_naive, _ = run_bo_noisy(X, y, init_idx, pool_idx, budget, sig, seed,
                                      noise_aware=False)
            rec["BO(素朴EI)"][sig].append(r_naive)
            r_na, _ = run_bo_noisy(X, y, init_idx, pool_idx, budget, sig, seed,
                                   noise_aware=True)
            rec["BO(noise-aware)"][sig].append(r_na)
            for m, key in [("Random", "random"), ("空間充填(maximin)", "maximin")]:
                rv, _ = run_naive_noisy(X, y, init_idx, pool_idx, budget, sig, seed, key)
                rec[m][sig].append(rv)

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.axhline(global_best, color=GRAY, lw=1.4, ls="-",
               label=f"global best = {global_best:.1f}")
    palette = {"BO(素朴EI)": "#8fd6ac", "BO(noise-aware)": GREEN,
               "Random": BLUE, "空間充填(maximin)": ORANGE}
    for m in methods:
        col = palette[m]
        means = np.array([np.mean(rec[m][s]) for s in sigmas])
        sds = np.array([np.std(rec[m][s]) for s in sigmas])
        ls = "--" if m == "BO(素朴EI)" else "-"
        ax.plot(sigmas, means, color=col, lw=2.2, ls=ls, marker="o", ms=5, label=m)
        ax.fill_between(sigmas, means - sds, means + sds, color=col, alpha=0.12)
        report["recommend_true"][m] = {
            "mean": [float(v) for v in means], "std": [float(v) for v in sds]}
        print(f"[A5a] {m:16s} 推奨真値(σ={sigmas}): "
              + " ".join(f"{v:.1f}" for v in means))

    ax.set_xlabel("観測ノイズ σ (MPa)")
    ax.set_ylabel("最終推奨点の真の強度(平均±σ, MPa)")
    ax.set_title("A5a: 観測ノイズ下の最終推奨点の真値 — incumbent の選び方が効く")
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIGS / "a5a_noise.png", dpi=130)
    plt.close(fig)

    out = ROOT / "out" / "noise.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[A5a] saved -> {out}")
    print(f"[A5a] wrote -> {FIGS / 'a5a_noise.png'}")


if __name__ == "__main__":
    main()
