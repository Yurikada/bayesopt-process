"""A3 — 逐次BOループ.

初期点 -> GP fit -> 獲得関数最大化で次点提案 -> 評価(プール最近傍/関数評価)
-> 追加 -> 反復。best-so-far を記録する。

出力: out/bo_trace.json (反復ごとの提案点・観測・best-so-far)
"""

# TODO(A3): sequential loop using lib.gp + lib.acquisition
# TODO(A3): stopping condition, refit cadence, record best-so-far


def main() -> None:
    raise NotImplementedError("A3: scheme.md の Built を実装する")


if __name__ == "__main__":
    main()
