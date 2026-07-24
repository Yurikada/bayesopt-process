"""A5c — 事後分散のキャリブレーション.

GP の「自信」(予測区間 ±z·s)は名目通り真値を被覆するか。信頼度 p を横軸、実測被覆率を
縦軸にした**信頼性曲線**で見る。対角線 = 完璧、対角より下 = 過信(区間が狭すぎ)。

3シナリオ:
  1. ノイズなしデータ・潜在関数の被覆(GPがノイズ~0を学習, s=関数の不確かさ) — 基準。
  2. ノイズありデータ・観測の被覆(正しく s_obs=sqrt(s²+ノイズ)を使う) — 較正されるはず。
  3. ノイズありデータ・観測の被覆(誤って s=関数の不確かさだけ, ノイズ加算を忘れる) — 過信。
「新しいノイズ観測を予測するなら予測分散に観測ノイズを足す」という実践的教訓を可視化。

出力: out/calibration.json, docs/figs/a5c_calibration.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm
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

for _f in ("Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP"):
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.family"] = _f
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False

GREEN, BLUE, ORANGE, GRAY = "#1a9e5c", "#2a6fdb", "#e8710a", "#888888"


def coverage_curve(resid_over_s, nominal):
    """|y-mu|/s の分布から、各名目信頼度での実測被覆率(両側)を返す。"""
    z = norm.ppf((1.0 + nominal) / 2.0)          # 両側 p% の z
    return np.array([np.mean(resid_over_s <= zz) for zz in z])


def main() -> None:
    d = np.load(ROOT / "data" / "dataset.npz", allow_pickle=True)
    X, y = d["X"], d["y"]
    n = X.shape[0]
    n_train, n_test, sigma, n_seeds = 40, 200, 8.0, 20
    nominal = np.linspace(0.05, 0.99, 25)

    # 3シナリオの |resid|/s を全 seed・全テスト点ぶん集める
    ratios = {"1_noisefree_latent": [], "2_noisy_obs_correct": [],
              "3_noisy_obs_overconfident": []}

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        tr, te = perm[:n_train], perm[n_train:n_train + n_test]
        Xtr, Xte = X[tr], X[te]
        ytr_true, yte_true = y[tr], y[te]

        muX, sdX = Xtr.mean(0), Xtr.std(0) + 1e-12
        Xtr_s, Xte_s = (Xtr - muX) / sdX, (Xte - muX) / sdX

        # --- シナリオ1: ノイズなし, 潜在関数の被覆 ---
        muy, sdy = ytr_true.mean(), ytr_true.std() + 1e-12
        gp = GaussianProcess(kernel="rbf", n_restarts=5, seed=0).fit(
            Xtr_s, (ytr_true - muy) / sdy)
        mu, s = gp.predict(Xte_s)                     # s = 潜在(include_noise=False)
        r = np.abs(((yte_true - muy) / sdy) - mu) / np.maximum(s, 1e-9)
        ratios["1_noisefree_latent"].append(r)

        # --- シナリオ2/3: ノイズあり観測 ---
        ytr_obs = ytr_true + rng.normal(0, sigma, n_train)
        yte_obs = yte_true + rng.normal(0, sigma, len(te))
        muy2, sdy2 = ytr_obs.mean(), ytr_obs.std() + 1e-12
        gp2 = GaussianProcess(kernel="rbf", n_restarts=5, seed=0).fit(
            Xtr_s, (ytr_obs - muy2) / sdy2)
        mu2, s_lat = gp2.predict(Xte_s, include_noise=False)   # 関数の不確かさのみ
        _, s_obs = gp2.predict(Xte_s, include_noise=True)      # + 観測ノイズ
        yte_obs_s = (yte_obs - muy2) / sdy2
        ratios["2_noisy_obs_correct"].append(
            np.abs(yte_obs_s - mu2) / np.maximum(s_obs, 1e-9))
        ratios["3_noisy_obs_overconfident"].append(
            np.abs(yte_obs_s - mu2) / np.maximum(s_lat, 1e-9))

    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1.4, label="完璧な較正(対角)")
    labels = {"1_noisefree_latent": ("ノイズなし・潜在の被覆", GREEN),
              "2_noisy_obs_correct": ("ノイズあり・観測(s_obs, 正しい)", BLUE),
              "3_noisy_obs_overconfident": ("ノイズあり・観測(sだけ, ノイズ加算忘れ)", ORANGE)}
    report = {"n_train": n_train, "n_test": n_test, "sigma": sigma,
              "n_seeds": n_seeds, "coverage_at_95": {}}
    for key, (lab, col) in labels.items():
        r_all = np.concatenate(ratios[key])
        emp = coverage_curve(r_all, nominal)
        ax.plot(nominal, emp, color=col, lw=2.2, marker="o", ms=3, label=lab)
        c95 = float(np.mean(r_all <= norm.ppf(0.975)))    # 名目95%(±~2s)での実測被覆
        report["coverage_at_95"][key] = c95
        print(f"[A5c] {lab:34s} 名目95%での実測被覆 = {c95:.1%}")

    ax.set_xlabel("名目信頼度 p")
    ax.set_ylabel("実測被覆率")
    ax.set_title("A5c: 信頼性曲線 — ノイズ加算を忘れると過信(対角より下)")
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(FIGS / "a5c_calibration.png", dpi=130)
    plt.close(fig)

    out = ROOT / "out" / "calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[A5c] saved -> {out}")
    print(f"[A5c] wrote -> {FIGS / 'a5c_calibration.png'}")


if __name__ == "__main__":
    main()
