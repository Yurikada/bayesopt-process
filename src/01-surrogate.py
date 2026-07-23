"""A1 — GP代理モデル(自前 ↔ ライブラリ).

lib.gp.GaussianProcess を fit し、事後平均 mu(x) と事後分散 s2(x) を得る。
ハイブリッド検証: sklearn.GaussianProcessRegressor(将来 BoTorch)と
予測平均・対数尤度・ハイパラを突き合わせ、一致/乖離を scheme.md A1 に記録。

出力: out/surrogate_check.json (自前 vs ライブラリの一致指標)
"""

# TODO(A1): fit self GP (marginal likelihood), predict mu/s2
# TODO(A1): fit sklearn GP on same data, compare
# TODO(A1): record correlation of means, log-likelihood, hyperparams


def main() -> None:
    raise NotImplementedError("A1: scheme.md の Built を実装する")


if __name__ == "__main__":
    main()
