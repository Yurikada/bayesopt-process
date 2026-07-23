# bayesopt-process — 少量実験データのベイズ最適化 (SUPWAT型スタディケース)

製造・化学プロセスの**公開データ**を題材に、少数の実験点から次の実験条件を提案する
ベイズ最適化 (Bayesian Optimization, BO) を、`similarity-radar` と同じ
「番号付きパイプライン + `docs/scheme.md` 設計判断ログ」の型で学びながら実装する。

## この学習の狙い(定着ポイント)

- **ガウス過程 (GP) を自前で書く** — RBF/Matérnカーネル、周辺尤度、事後分散まで。
  「GaussianProcessRegressorを呼んだ」ではなく「何を最適化しているか説明できる」状態にする。
- **獲得関数 (EI/UCB/PI) を自前で書く** — 探索と活用のトレードオフをコードで掴む。
- **ハイブリッド検証** — 自前実装 → `BoTorch`/`scikit-optimize` 版と数値を突き合わせ、
  一致・乖離を `scheme.md` の `Observed` に記録する。
- **サンプル効率の実証** — ランダム/LHS/グリッド探索を baseline に、BOが少数実験で
  どれだけ得かを収束曲線で示す。

## パイプライン (`src/`)

| stage | file | 何をするか |
|---|---|---|
| A0 | `00-dataset.py`    | 公開データの取得・整形、探索空間 `X` と目的 `y` の定義 |
| A1 | `01-surrogate.py`  | GP代理モデル(自前 `lib/gp.py` ↔ ライブラリ版) |
| A2 | `02-acquisition.py`| 獲得関数 EI/UCB/PI(自前 `lib/acquisition.py`) |
| A3 | `03-loop.py`       | 逐次BOループ: 提案→評価→更新 |
| A4 | `04-baselines.py`  | Random / LHS / Grid baseline とサンプル効率比較 |
| A5 | `05-batch-noise.py`| バッチ提案・観測ノイズ・不確実性のキャリブレーション |
| A6 | `06-report.py`     | ケーススタディHTML/図の生成 → `out/` |

## 自前実装ライブラリ (`src/lib/`)

- `kernels.py` — RBF / Matérn カーネル
- `gp.py` — GP回帰(fit=周辺尤度最大化、predict=事後平均・分散)
- `acquisition.py` — EI / UCB / PI
- `doe.py` — Latin Hypercube / Sobol 実験計画

## セットアップ

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows PowerShell
pip install -r requirements.txt
python src/00-dataset.py
```

## データ候補(A0で確定する)

- UCI: Concrete Compressive Strength(配合→強度、n≈1030、回帰の定番)
- UCI: Yeast / Combined Cycle Power Plant などプロセス系
- 目的は「少量サブサンプルで開始し、BOで残りから次点を選ぶ」設定に落とす。

進捗と設計判断はすべて [`docs/scheme.md`](docs/scheme.md) に記録する。

MIT.
