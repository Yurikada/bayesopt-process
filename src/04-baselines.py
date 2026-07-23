"""A4 — ベースラインとサンプル効率.

Random / Latin Hypercube (lib.doe) / Grid を BO と同じ予算で回し、
best-so-far を複数 seed で平均±分散比較。BOが baseline を追い抜く点を特定する。

出力: out/efficiency.json, out/efficiency_curve.png
"""

# TODO(A4): run random / LHS / grid baselines vs BO under equal budget
# TODO(A4): aggregate over seeds; find crossover iteration


def main() -> None:
    raise NotImplementedError("A4: scheme.md の Built を実装する")


if __name__ == "__main__":
    main()
