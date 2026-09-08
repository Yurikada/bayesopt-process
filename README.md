# bayesopt-process — 少量実験データのベイズ最適化

**入口:** [ブラウザでケーススタディを読む](https://yurikada.github.io/bayesopt-process/) · [設計判断](docs/scheme.md) · [セットアップ・再現](#セットアップ再現)

公開データの固定候補プールで行う学習用の仮想実験です。実設備で最適条件を確立した結果ではありません。

製造・化学プロセスの**公開データ**(UCI Concrete Compressive Strength, 1030×8)を仮想実験室とし、
少数の実験点から次の実験条件を提案する**ベイズ最適化 (Bayesian Optimization, BO)** を、
ガウス過程・獲得関数の**コアまで framework-free で自前実装**して学ぶスタディケース。
番号付きパイプライン + `docs/scheme.md`(設計判断ログ) + 数式1行ずつの解説 `docs/A0–A5` の型。

📄 **1枚レポート(図・主張つき, 自己完結HTML)**: [`docs/casestudy.html`](docs/casestudy.html)

## 結果ハイライト

1. **固定プール・seed 0 では、BO が3実験で最適点へ到達** — 初期8点から **3実験**で
   最適配合(強度 82.60)を特定した。追加評価は1022候補の **0.3%**。この軌跡では
   Random / 空間充填は同じ予算内に最適点へ届かなかった。
2. **ただし優位は問題依存 — 「いつ効くか」を言える** — 低ノイズ・低次元では空間充填との差は
   中程度(+6MPa)。観測ノイズ下では incumbent 設計を誤ると空間充填に肉薄/逆転する
   (「BO はノイズに自動で強い」は**反証**)。
3. **自前実装を別実装と数値照合し、落とし穴を診断・修正できる** — 自前GP ↔ sklearn
   (LML差 6e-8 以下、予測平均RMSE 2.6e-6 以下)、
   EI 閉形式 ↔ モンテカルロ積分(400万)、較正曲線で数値的な妥当性を点検。加えてベースライン設計の
   孤立点バイアス、予測区間の過信を自分で見つけて修正。

## パイプライン (`src/`)

| stage | file | 何をするか | 解説 |
|---|---|---|---|
| A0 | `00-dataset.py`      | pool-based in-silico BO の盤面(初期8点/候補1022点、gap +15.65) | [A0](docs/A0-dataset.md) |
| A1 | `01-surrogate.py`    | GP代理モデル(自前 `lib/gp.py` ↔ sklearn、数値許容差内で一致) | [A1](docs/A1-gp-explained.md) |
| A2 | `02-acquisition.py`  | 獲得関数 EI/UCB/PI(自前, EI導出 ↔ モンテカルロ) | [A2](docs/A2-acquisition.md) |
| A3 | `03-loop.py`         | 逐次BOループ(3反復で天井到達) | [A3](docs/A3-loop.md) |
| A4 | `04-baselines.py`    | Random / 空間充填(maximin) と20seedで効率比較 | [A4](docs/A4-baselines.md) |
| A5a | `05a-noise.py`      | 観測ノイズ下の推奨質(incumbent 設計が決定的) | [A5](docs/A5-noise-batch-calibration.md) |
| A5b | `05b-batch.py`      | バッチ提案(Kriging Believer, ラウンド vs 効率) | 〃 |
| A5c | `05c-calibration.py`| 予測区間の信頼性曲線(較正) | 〃 |
| A6 | `06-report.py`       | 全図・3主張を1枚HTMLに → [`docs/casestudy.html`](docs/casestudy.html) | — |

図の生成: `figs_a0.py` / `figs_a1.py` / `figs_a2.py` と各段スクリプト → `docs/figs/`。

## 自前実装ライブラリ (`src/lib/`)

- `kernels.py` — RBF / Matérn-5/2 カーネル
- `gp.py` — GP回帰(fit = 周辺尤度最大化 with Cholesky、predict = 事後平均・分散)
- `acquisition.py` — EI / UCB / PI(標準正規 Φ/φ も自前、s→0 の確定極限に場合分け)
- `doe.py` — Latin Hypercube / maximin(farthest-point)空間充填

## 方法論(ハイブリッド検証)

コア数学は framework-free で自前実装し、確立ライブラリ(sklearn GPR / scipy.stats)や
独立なモンテカルロ積分と突き合わせて実装の妥当性を点検する。一致は正しさの傍証、乖離は理由を
`docs/scheme.md` の `Observed` に言語化する。

## セットアップ・再現

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python src/00-dataset.py          # データ取得(OpenML) → data/dataset.npz
python src/01-surrogate.py
python src/02-acquisition.py
python src/03-loop.py
python src/04-baselines.py
python src/05a-noise.py
python src/05b-batch.py
python src/05c-calibration.py
python src/06-report.py           # → docs/casestudy.html
```

`data/` と `out/` は生成物のため gitignore(初回に `00-dataset.py` が再生成)。

進捗と設計判断はすべて [`docs/scheme.md`](docs/scheme.md) に記録。

## License

MIT — see [LICENSE](LICENSE).
