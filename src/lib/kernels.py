"""RBF / Matern カーネル(自前実装).

k(x, x') を返す。GP の共分散行列 K = k(X, X) + sigma_n^2 I の構成に使う。
scheme.md A1 の設計判断: RBF は滑らかすぎるか、Matern-5/2 が実プロセス向きか。
"""

# TODO: def rbf(X1, X2, lengthscale, variance) -> K
# TODO: def matern52(X1, X2, lengthscale, variance) -> K
