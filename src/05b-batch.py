"""A5b — バッチ提案(Kriging Believer).

現実の実験室は複数を並列で回せる。1ラウンドで q>1 点を提案したい。素朴に「EI 上位 q 点」を
取ると同じ山に密集して無駄。Kriging Believer は、x1 を EI で選んだら**まだ観測していないのに
事後平均 mu(x1) を仮の観測値**として GP に足し、x2 を選ぶ…を q 回繰り返して batch をばらけさせる。
batch を真に評価してから次ラウンドへ。

トレードオフ: バッチ化で反復(ラウンド)は減るが、1ラウンドの情報が薄いので点あたり効率は落ちうる。
best-so-far を**実験数(点数)あたり**で q=1/2/5 比較(ノイズなしでバッチ効果を分離)。

出力: out/batch.json, docs/figs/a5b_batch.png
"""
from __future__ import annotations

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


def _select(Xtr_raw, yv_raw, Xpool_raw):
    """augmented 観測で GP を学習し、プールの EI と 選点の事後平均(生)を返す。"""
    muX, sdX = Xtr_raw.mean(0), Xtr_raw.std(0) + 1e-12
    muy, sdy = yv_raw.mean(), yv_raw.std() + 1e-12
    gp = GaussianProcess(kernel="rbf", n_restarts=4, seed=0).fit(
        (Xtr_raw - muX) / sdX, (yv_raw - muy) / sdy)
    mu, s = gp.predict((Xpool_raw - muX) / sdX)
    ei = expected_improvement(mu, s, float(((yv_raw - muy) / sdy).max()), xi=0.01)
    return ei, mu * sdy + muy            # EI と 生スケール事後平均


def run_batch_bo(X, y, init_idx, pool_idx, total_budget, q, seed):
    """Kriging Believer バッチBO。best-so-far(真値)を実験数あたりで返す。"""
    D = list(int(i) for i in init_idx)
    yD = {i: float(y[i]) for i in D}                  # ノイズなし真値
    pool = list(int(i) for i in pool_idx)
    best = float(y[D].max())
    curve = [best]                                    # index = 追加実験数
    done = 0
    while done < total_budget and pool:
        # --- 1ラウンド: Kriging Believer で最大 q 点を選ぶ ---
        Daug = list(D)
        yaug = dict(yD)
        pool_local = list(pool)
        batch = []
        for _ in range(min(q, total_budget - done, len(pool_local))):
            Xtr = X[Daug]
            yv = np.array([yaug[i] for i in Daug])
            ei, mu_raw = _select(Xtr, yv, X[pool_local])
            j = int(np.argmax(ei))
            gi = pool_local[j]
            batch.append(gi)
            yaug[gi] = float(mu_raw[j])               # 仮観測 = 事後平均(Kriging Believer)
            Daug.append(gi)
            pool_local.pop(j)
        # --- batch を真に評価 ---
        for gi in batch:
            D.append(gi)
            yD[gi] = float(y[gi])
            pool.remove(gi)
            best = max(best, float(y[gi]))
            done += 1
            curve.append(best)
    return curve


def main() -> None:
    d = np.load(ROOT / "data" / "dataset.npz", allow_pickle=True)
    X, y = d["X"], d["y"]
    n, n0 = X.shape[0], int(len(d["init_idx"]))
    global_best = float(y.max())
    total_budget, n_seeds = 20, 15
    qs = [1, 2, 5]

    curves = {q: [] for q in qs}
    for seed in range(n_seeds):
        init_idx, pool_idx = split(n, n0, seed)
        for q in qs:
            curves[q].append(run_batch_bo(X, y, init_idx, pool_idx,
                                          total_budget, q, seed))

    report = {"total_budget": total_budget, "n_seeds": n_seeds,
              "global_best": global_best, "qs": qs, "by_q": {}}
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    ax.axhline(global_best, color=GRAY, lw=1.4, label=f"global best = {global_best:.1f}")
    xs = np.arange(total_budget + 1)
    for q, col in zip(qs, [GREEN, BLUE, ORANGE]):
        arr = np.array(curves[q])
        mean, sd = arr.mean(0), arr.std(0)
        rounds = int(np.ceil(total_budget / q))
        ax.plot(xs, mean, color=col, lw=2.2, marker="o", ms=3,
                label=f"q={q}({rounds}ラウンド)")
        ax.fill_between(xs, mean - sd, mean + sd, color=col, alpha=0.13)
        report["by_q"][q] = {"rounds": rounds, "final_mean": float(mean[-1]),
                             "final_std": float(sd[-1]),
                             "at10_mean": float(mean[10])}
        print(f"[A5b] q={q}: {rounds:2d}ラウンド  10点時 best={mean[10]:.2f}  "
              f"20点時 best={mean[-1]:.2f}±{sd[-1]:.2f}")

    ax.set_xlabel(f"追加実験の数(点)  ※{n_seeds}種の初期分割で平均±1σ")
    ax.set_ylabel("best-so-far(平均 MPa)")
    ax.set_title("A5b: バッチ提案(Kriging Believer)— 点あたり効率 vs ラウンド数")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIGS / "a5b_batch.png", dpi=130)
    plt.close(fig)

    out = ROOT / "out" / "batch.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[A5b] saved -> {out}")
    print(f"[A5b] wrote -> {FIGS / 'a5b_batch.png'}")


if __name__ == "__main__":
    main()
