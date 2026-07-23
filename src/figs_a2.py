"""A2 解説用の図を生成する(docs/A2-acquisition.md に埋め込む).

1次元のトイ問題で、同じGP事後 (mu, s) に対し EI/UCB/PI が
「次にどこを選ぶか」がどう違うかを可視化する(式と絵の対応を見せる教材)。
    a2_acquisitions.png    — 事後 + 3獲得関数の選点の違い
    a2_xi_kappa_sweep.png  — xi(EI) と kappa(UCB) の探索・活用スイープ

出力: docs/figs/a2_*.png
"""
from __future__ import annotations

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

from scipy.linalg import cho_factor, cho_solve  # noqa: E402

from lib.kernels import rbf  # noqa: E402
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

BLUE, ORANGE, GREEN, GRAY = "#2a6fdb", "#e8710a", "#1a9e5c", "#888888"
PURPLE = "#8e44ad"


def true_f(x: np.ndarray) -> np.ndarray:
    """教材用の真の関数(1次元, 最大化対象)。"""
    return np.sin(3.0 * np.pi * x) * 0.7 + x


def _posterior(Xtr, yz, Xg, ell, var, noise):
    """固定ハイパラで事後 (mu, s) を式どおり計算(figs_a1 と同じ流儀)。"""
    K = rbf(Xtr, Xtr, ell, var)
    K[np.diag_indices_from(K)] += noise
    Ks = rbf(Xtr, Xg, ell, var)
    c, low = cho_factor(K, lower=True)
    alpha = cho_solve((c, low), yz)
    mu = Ks.T @ alpha
    v = cho_solve((c, low), Ks)
    s2 = var - np.einsum("ij,ij->j", Ks, v)
    return mu, np.sqrt(np.maximum(s2, 1e-12))


def fit_posterior():
    """観測点をわざと偏らせ(未探索の空白を作り)、GP事後を返す。

    教材図は縮退フィットを避けるため固定ハイパラ(ell=0.15)で事後を直接計算する。
    y は標準化し、描画用に mu/s を元スケールへ戻す。獲得関数は標準化空間で評価。
    """
    Xtr = np.array([0.05, 0.15, 0.27, 0.60, 0.68])[:, None]
    ytr = true_f(Xtr.ravel())
    ybar, ysd = ytr.mean(), ytr.std()
    yz = (ytr - ybar) / ysd
    Xg = np.linspace(0, 1, 400)[:, None]

    muz, sz = _posterior(Xtr, yz, Xg, ell=0.15, var=1.0, noise=1e-4)
    # 描画用に元スケールへ戻す(獲得関数は標準化空間の muz, sz, ybest_z で評価)
    mu = muz * ysd + ybar
    s = sz * ysd
    ybest_z = float(yz.max())
    return (Xtr.ravel(), ytr, Xg.ravel(), mu, s, float(ytr.max()),
            muz, sz, ybest_z)


def _norm01(a):
    a = np.asarray(a, float)
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo + 1e-12)


def fig_acquisitions() -> None:
    xtr, ytr, xg, mu, s, ybest, muz, sz, ybest_z = fit_posterior()
    ei = expected_improvement(muz, sz, ybest_z, xi=0.01)
    ucb = upper_confidence_bound(muz, sz, kappa=2.0)
    pi = probability_of_improvement(muz, sz, ybest_z, xi=0.01)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.4, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1.4]})
    # 上: GP 事後
    ax1.plot(xg, true_f(xg), "--", color=GRAY, lw=1.6, label="真の関数(最大化対象)")
    ax1.fill_between(xg, mu - 2 * s, mu + 2 * s, color=BLUE, alpha=0.15,
                     label="±2s(事後)")
    ax1.plot(xg, mu, color=BLUE, lw=2.2, label="事後平均 mu(x)")
    ax1.plot(xtr, ytr, "o", color="black", ms=7, zorder=5, label="観測点")
    ax1.axhline(ybest, color="black", ls=":", lw=1.2, label="現ベスト y*")
    ax1.set_ylabel("f(x)")
    ax1.set_title("A2: 同じGP事後でも、獲得関数ごとに「次の1点」が違う")
    ax1.legend(loc="upper left", fontsize=8, ncol=2, framealpha=0.9)

    # 下: 3獲得関数(形の比較のため各々 [0,1] 正規化)+ 各 argmax
    for name, val, col in [("EI", ei, GREEN), ("UCB", ucb, ORANGE), ("PI", pi, PURPLE)]:
        vn = _norm01(val)
        ax2.plot(xg, vn, color=col, lw=2.0, label=name)
        xstar = xg[int(np.argmax(val))]
        ax2.axvline(xstar, color=col, ls="--", lw=1.6, alpha=0.9)
        ax1.axvline(xstar, color=col, ls="--", lw=1.4, alpha=0.7)
        ax2.plot([xstar], [1.0], marker="v", color=col, ms=9, clip_on=False)
    ax2.set_ylabel("獲得(各々[0,1]正規化)")
    ax2.set_xlabel("x")
    ax2.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax2.set_ylim(-0.03, 1.08)
    fig.tight_layout()
    fig.savefig(FIGS / "a2_acquisitions.png", dpi=130)
    plt.close(fig)


def fig_sweep() -> None:
    xtr, ytr, xg, mu, s, ybest, muz, sz, ybest_z = fit_posterior()
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.4, 4.2))

    # 左: EI の xi スイープ(xi 大 → 探索的)
    greens = ["#7bd39a", "#1a9e5c", "#0b5c34"]
    for xi, col in zip([0.0, 0.3, 0.8], greens):
        ei = expected_improvement(muz, sz, ybest_z, xi=xi)
        axL.plot(xg, _norm01(ei), color=col, lw=2.0, label=f"xi = {xi}")
        xstar = xg[int(np.argmax(ei))]
        axL.axvline(xstar, color=col, ls="--", lw=1.4, alpha=0.8)
    axL.set_title("EI: xi を上げると近ベストの小改善(左の小山)を捨てる")
    axL.set_xlabel("x"); axL.set_ylabel("EI(各々[0,1]正規化)")
    axL.legend(fontsize=9, framealpha=0.9)

    # 右: UCB の kappa スイープ(kappa 大 → 辺境探索)
    oranges = ["#f6b26b", "#e8710a", "#a34e00"]
    for kappa, col in zip([0.5, 2.0, 5.0], oranges):
        ucb = upper_confidence_bound(muz, sz, kappa=kappa)
        axR.plot(xg, _norm01(ucb), color=col, lw=2.0, label=f"kappa = {kappa}")
        xstar = xg[int(np.argmax(ucb))]
        axR.axvline(xstar, color=col, ls="--", lw=1.4, alpha=0.8)
    axR.set_title("UCB: kappa を上げると選点が不確かな辺境へ")
    axR.set_xlabel("x"); axR.set_ylabel("UCB(各々[0,1]正規化)")
    axR.legend(fontsize=9, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(FIGS / "a2_xi_kappa_sweep.png", dpi=130)
    plt.close(fig)


def main() -> None:
    fig_acquisitions()
    fig_sweep()
    print(f"[figs_a2] wrote -> {FIGS / 'a2_acquisitions.png'}")
    print(f"[figs_a2] wrote -> {FIGS / 'a2_xi_kappa_sweep.png'}")


if __name__ == "__main__":
    main()
