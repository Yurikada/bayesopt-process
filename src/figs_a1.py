"""A1 解説用の図を生成する(docs/A1-gp-explained.md に埋め込む).

各図は GP の数式をそのまま絵にしたもの。lib.kernels の自作カーネルを使い、
事後分布の式 mu*, cov* を明示的に計算して描く(式と絵の対応を見せる教材)。

出力: docs/figs/*.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from numpy.linalg import cholesky  # noqa: E402
from scipy.linalg import cho_factor, cho_solve  # noqa: E402

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
ROOT = SRC.parent
FIGS = ROOT / "docs" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

from lib.kernels import rbf, matern52  # noqa: E402

# 日本語フォント(Windows 標準を優先。無ければ tofu になるので明示指定)
for _f in ("Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP"):
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.family"] = _f
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

BLUE, ORANGE, GREEN, GRAY = "#2a6fdb", "#e8710a", "#1a9e5c", "#888888"


def true_f(x: np.ndarray) -> np.ndarray:
    """教材用の真の関数(1次元)。"""
    return np.sin(3.0 * np.pi * x) * 0.7 + x


def posterior(Xtr, ytr, Xg, lengthscale, variance, noise):
    """事後平均 mu* と事後共分散 cov* を式どおり計算して返す。"""
    K = rbf(Xtr, Xtr, lengthscale, variance)
    K[np.diag_indices_from(K)] += noise
    Ks = rbf(Xtr, Xg, lengthscale, variance)          # K_*  (n, m)
    Kss = rbf(Xg, Xg, lengthscale, variance)          # K_** (m, m)
    c, low = cho_factor(K, lower=True)
    alpha = cho_solve((c, low), ytr)
    mu = Ks.T @ alpha                                 # mu*  = K_*^T K^-1 y
    v = cho_solve((c, low), Ks)                        # K^-1 K_*
    cov = Kss - Ks.T @ v                               # cov* = K_** - K_*^T K^-1 K_*
    return mu, cov


# ---------------------------------------------------------------- 図1: カーネル形状
def fig_kernel_shape() -> None:
    r = np.linspace(0, 3, 400)[:, None]
    zero = np.zeros_like(r)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(r[:, 0], np.exp(-0.5 * r[:, 0] ** 2 / 1.0 ** 2), color=BLUE, lw=2,
            label="RBF, $\\ell=1$")
    ax.plot(r[:, 0], np.exp(-0.5 * r[:, 0] ** 2 / 0.5 ** 2), color=BLUE, lw=2,
            ls="--", label="RBF, $\\ell=0.5$")
    s = np.sqrt(5.0) * r[:, 0] / 1.0
    ax.plot(r[:, 0], (1 + s + s ** 2 / 3) * np.exp(-s), color=ORANGE, lw=2,
            label="Matérn-5/2, $\\ell=1$")
    ax.set_xlabel("distance $r = \\|x-x'\\|$")
    ax.set_ylabel("$k(r)\\,/\\,\\sigma_f^2$")
    ax.set_title("カーネル: 距離が離れるほど相関が落ちる")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "kernel_shape.png", dpi=130)
    plt.close(fig)


# ------------------------------------------------------ 図2: 事前分布 vs 事後分布
def fig_prior_posterior() -> None:
    rng = np.random.default_rng(1)
    Xg = np.linspace(0, 1, 200)[:, None]
    l, var, noise = 0.12, 1.0, 1e-4

    # 事前: 平均0, 共分散 K(Xg,Xg)
    Kprior = rbf(Xg, Xg, l, var) + 1e-9 * np.eye(len(Xg))
    Lp = cholesky(Kprior)
    prior_samples = (Lp @ rng.standard_normal((len(Xg), 3)))

    # 訓練点
    Xtr = np.array([[0.1], [0.35], [0.55], [0.8], [0.92]])
    ytr = true_f(Xtr[:, 0])
    mu, cov = posterior(Xtr, ytr, Xg, l, var, noise)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    Lpost = cholesky(cov + 1e-9 * np.eye(len(Xg)))
    post_samples = mu[:, None] + Lpost @ rng.standard_normal((len(Xg), 3))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    # 事前
    a1.fill_between(Xg[:, 0], -2, 2, color=BLUE, alpha=0.12, label="±2σ (事前)")
    a1.plot(Xg[:, 0], prior_samples, color=BLUE, lw=1, alpha=0.7)
    a1.axhline(0, color=GRAY, lw=1, ls=":")
    a1.set_title("事前分布: データを見る前\n平均0・幅一定"); a1.set_xlabel("x")
    a1.set_ylabel("f(x)"); a1.legend(loc="upper right")
    # 事後
    a2.fill_between(Xg[:, 0], mu - 2 * sd, mu + 2 * sd, color=GREEN, alpha=0.18,
                    label="±2σ (事後)")
    a2.plot(Xg[:, 0], post_samples, color=GREEN, lw=1, alpha=0.6)
    a2.plot(Xg[:, 0], mu, color=GREEN, lw=2.2, label="事後平均 μ(x)")
    a2.plot(Xg[:, 0], true_f(Xg[:, 0]), color=GRAY, lw=1.5, ls="--",
            label="真の関数")
    a2.scatter(Xtr[:, 0], ytr, color="black", zorder=5, label="観測点")
    a2.set_title("事後分布: 5点を観測した後\n点の近くは細く・遠くは太く")
    a2.set_xlabel("x"); a2.legend(loc="upper right")
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "prior_posterior.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------- 図3: lengthscale の効き方
def fig_lengthscale_effect() -> None:
    Xg = np.linspace(0, 1, 200)[:, None]
    Xtr = np.array([[0.1], [0.35], [0.55], [0.8], [0.92]])
    ytr = true_f(Xtr[:, 0])
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
    for ax, l in zip(axes, (0.04, 0.12, 0.4)):
        mu, cov = posterior(Xtr, ytr, Xg, l, 1.0, 1e-4)
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        ax.fill_between(Xg[:, 0], mu - 2 * sd, mu + 2 * sd, color=BLUE, alpha=0.18)
        ax.plot(Xg[:, 0], mu, color=BLUE, lw=2)
        ax.plot(Xg[:, 0], true_f(Xg[:, 0]), color=GRAY, lw=1.3, ls="--")
        ax.scatter(Xtr[:, 0], ytr, color="black", zorder=5)
        ax.set_title(f"$\\ell={l}$"); ax.set_xlabel("x"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("f(x)")
    axes[0].text(0.02, 0.02, "小=ガタガタ\n(過学習ぎみ)", transform=axes[0].transAxes,
                 fontsize=9, va="bottom")
    axes[2].text(0.02, 0.02, "大=なめらか\n(鈍い)", transform=axes[2].transAxes,
                 fontsize=9, va="bottom")
    fig.suptitle("長さスケール ℓ: 「どれだけ離れたら別物とみなすか」", y=1.03)
    fig.tight_layout()
    fig.savefig(FIGS / "lengthscale_effect.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------- 図4: 共分散行列ヒートマップ
def fig_covariance_heatmap() -> None:
    Xg = np.linspace(0, 1, 60)[:, None]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, l in zip(axes, (0.1, 0.3)):
        K = rbf(Xg, Xg, l, 1.0)
        im = ax.imshow(K, cmap="viridis", origin="lower",
                       extent=[0, 1, 0, 1])
        ax.set_title(f"K(X,X)  $\\ell={l}$")
        ax.set_xlabel("x'"); ax.set_ylabel("x")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("共分散行列: 対角=1、近い x どうしほど明るい(帯状)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS / "covariance_heatmap.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig_kernel_shape()
    fig_prior_posterior()
    fig_lengthscale_effect()
    fig_covariance_heatmap()
    print(f"[figs] saved 4 figures -> {FIGS}")


if __name__ == "__main__":
    main()
