# Scheme & design decisions — bayesopt-process

なぜ各ステージをこう作ったかの running log。各ステージは
`Built / Observed / Decision(Insight) / Consequence` の型で書く。
これはポートフォリオ向けの語り — 「トレードオフを理解している」と読めること。
`Observed` は実装後に実データ・実測値で埋める(現時点は骨組み=TODO)。

> ハイブリッド方針: コア(GP・獲得関数)は `src/lib/` で自前実装し、
> 各ステージの `Observed` で `BoTorch` / `scikit-optimize` の結果と突き合わせる。
> 「自前とライブラリが一致した/ずれた理由」を書けることを定着の指標とする。

---

## A0 — データセットと探索空間

**Built (予定):** 公開プロセスデータを取得し、入力変数 `X ∈ ℝ^{n×d}` と目的 `y` を定義。
少量開始のため初期点 `n0`(例 5〜10)と残りをプールに分ける「in-silico BO」設定にする。
標準化(z-score)と探索空間の境界を確定。

**Observed (TODO):** n=?, d=?, 目的のスケール/ノイズ、初期点の選び方。

**Decision (TODO):** 最小化/最大化、標準化の要否、離散変数の扱い。

**Consequence:** A1のカーネル選択と長さスケール初期値に効く。

---

## A1 — GP代理モデル(自前 ↔ ライブラリ)

**Built (予定):** `lib/kernels.py`(RBF/Matérn)+ `lib/gp.py`。
fit = 周辺対数尤度の最大化で長さスケール `ℓ`・分散 `σ_f²`・ノイズ `σ_n²` を推定。
predict = 事後平均 `μ(x)` と事後分散 `s²(x)`。Cholesky で数値安定に解く。

**Observed (TODO):** 自前GP vs `sklearn.GaussianProcessRegressor` / `BoTorch`。
予測平均の相関、対数尤度、ハイパラの一致。ジッター(nugget)の必要量。

**Decision (TODO):** カーネル(RBF は滑らかすぎる? Matérn-5/2 が実プロセス向き?)、
ノイズを学習するか固定するか。

**Consequence:** 事後分散の質が獲得関数(A2)の探索behaviorを決める。

---

## A2 — 獲得関数 EI / UCB / PI

**Built (予定):** `lib/acquisition.py`。
- EI(期待改善): `E[max(0, y* − f(x))]` を μ,s の閉形式で。
- UCB: `μ(x) + κ·s(x)`。
- PI(改善確率): `Φ((y* − μ)/s)`。
xi/kappa の探索・活用パラメータを可視化。

**Observed (TODO):** 同じGP事後で3獲得関数の提案点がどう違うか。
xi=0 の EI が貪欲になりすぎる例、κ による periphery 探索の増加。

**Decision (TODO):** 既定の獲得関数と探索パラメータ。最大化は L-BFGS 多スタート
か候補離散化か。

**Consequence:** A3ループの収束速度と局所解回避に直結。

---

## A3 — 逐次BOループ

**Built (予定):** 初期点 → GP fit → 獲得関数最大化で次点提案 → 評価(プールから最近傍/
関数評価)→ 追加 → 反復。best-so-far を記録。

**Observed (TODO):** 反復ごとの best-so-far 曲線、収束反復数、再現性(seed差)。

**Decision (TODO):** 停止条件、GP再フィット頻度。

**Consequence:** A4のbaseline比較の土台。

---

## A4 — ベースラインとサンプル効率

**Built (予定):** Random / Latin Hypercube(`lib/doe.py`)/ Grid を同じ予算で回し、
BOと best-so-far を比較。複数seedで平均±分散。

**Observed (TODO):** 「BOが何点で baseline を追い抜くか」。低次元では差が小さい/
高次元やノイズ下で差が開く、などの条件依存。

**Decision (TODO):** BOが効く領域・効かない領域の言語化(これが portfolio の核)。

**Consequence:** A5でノイズ・バッチに拡張したとき効果がどう変わるかの基準線。

---

## A5 — バッチ提案・ノイズ・キャリブレーション

**Built (予定):** バッチBO(q-EI / Kriging Believer など)、観測ノイズ下の挙動、
事後分散のキャリブレーション(予測区間の被覆率)。

**Observed (TODO):** バッチ化で反復あたり効率は落ちるが実験回数は減る、のトレードオフ。
ノイズ過小評価時のオーバーコンフィデンス。

**Decision (TODO):** 実験現場で使うならバッチqと再現実験の設計。

**Consequence:** A6レポートの実務的含意。

---

## A6 — ケーススタディ出力

**Built (予定):** 収束曲線・GP事後(1〜2次元スライス)・獲得関数ヒートマップ・
baseline比較を1枚のHTMLに。`out/casestudy.html`。

**Observed (TODO):** 図から言える3つの主張。

---

## 転移テスト(将来)

同じ「代理モデル + 獲得関数」機構が別ドメイン(材料組成、ハイパラ最適化)で
どこまで転移し、何が壊れるか。similarity-radar の B7 に相当する締め。
