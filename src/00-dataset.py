"""A0 — データセットと探索空間.

公開プロセスデータを取得・整形し、入力 X ∈ R^{n×d} と目的 y を定義する。
少量開始の in-silico BO 設定(初期 n0 点 + 残りプール)に落とす。

設計判断(scheme.md A0 で議論):
    - どの公開データか(第一候補: UCI Concrete Compressive Strength)
    - 最小化/最大化、標準化、探索空間の境界
    - 初期点 n0 の取り方(ランダム / LHS)

出力: data/dataset.npz (X, y, feature_names, bounds)
"""

# TODO(A0): load public dataset -> X, y
# TODO(A0): standardize, define bounds, split initial vs pool
# TODO(A0): save to data/dataset.npz


def main() -> None:
    raise NotImplementedError("A0: scheme.md の Built を実装する")


if __name__ == "__main__":
    main()
