"""A2 — 獲得関数 EI / UCB / PI.

同一の GP 事後 (mu, s) に対して EI/UCB/PI を評価し、提案点の違いを可視化する。
探索・活用パラメータ (xi, kappa) の効果を図にする。

出力: out/acquisition_demo.png, out/acquisition_demo.json
"""

# TODO(A2): compute EI/UCB/PI over a candidate grid from A1 posterior
# TODO(A2): visualize how each picks the next point; sweep xi/kappa


def main() -> None:
    raise NotImplementedError("A2: scheme.md の Built を実装する")


if __name__ == "__main__":
    main()
