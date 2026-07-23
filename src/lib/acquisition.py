"""獲得関数(自前実装).

GP 事後 (mu, s) と現時点ベスト y_best から次点の有望度を返す。
    EI  = (mu - y_best - xi) * Phi(z) + s * phi(z),  z = (mu - y_best - xi)/s
    UCB = mu + kappa * s
    PI  = Phi((mu - y_best - xi)/s)
探索・活用は xi / kappa が制御する(scheme.md A2)。
"""

# TODO: def expected_improvement(mu, s, y_best, xi=0.01) -> np.ndarray
# TODO: def upper_confidence_bound(mu, s, kappa=2.0) -> np.ndarray
# TODO: def probability_of_improvement(mu, s, y_best, xi=0.01) -> np.ndarray
