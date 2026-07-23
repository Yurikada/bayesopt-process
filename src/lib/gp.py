"""ガウス過程回帰(自前実装).

fit:     周辺対数尤度 log p(y|X) を最大化して (lengthscale, variance, noise) を推定。
         Cholesky 分解 K = L L^T で数値安定に解く。
predict: 事後平均 mu(x*) = k_*^T alpha, 事後分散 s2(x*) = k_** - v^T v。

「何を最適化しているか説明できる」ことがこのファイルの学習目標(scheme.md A1)。
"""

# TODO: class GaussianProcess:
# TODO:   def fit(self, X, y): optimize marginal log-likelihood (Cholesky)
# TODO:   def predict(self, Xstar, return_std=True): posterior mean & variance
# TODO:   def log_marginal_likelihood(self, theta): ...
