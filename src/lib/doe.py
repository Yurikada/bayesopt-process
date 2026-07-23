"""実験計画 (Design of Experiments) — 自前実装.

BO の baseline(A4)および初期点(A0)に使う空間充填サンプリング。
    Latin Hypercube: 各次元を n 層に分け各層1点、層内はランダム。
    Sobol: 低食い違い量列(scipy.stats.qmc を基準実装として突き合わせ可)。
"""

# TODO: def latin_hypercube(n, bounds, seed=0) -> np.ndarray
# TODO: def sobol(n, bounds, seed=0) -> np.ndarray
