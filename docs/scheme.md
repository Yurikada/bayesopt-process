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

**Built:** OpenML の Concrete Compressive Strength(`data_id=44959`, clean版)を取得し、
入力 `X ∈ ℝ^{1030×8}`(配合8変数)と目的 `y`(圧縮強度)を定義。pool-based in-silico BO
として初期点 `n0=8` を seed=0 でランダム抽出、残り1022点をプールに。探索空間 `bounds` は
各特徴のデータ範囲(実在候補の包絡)。標準化は A1(GP)側で行うためここでは生 `X` を保存。
出力 `data/dataset.npz`。実装: `src/00-dataset.py`。

**Observed:**
- n=1030, d=8。特徴: cement / blast_furnace_slag / fly_ash / water /
  superplasticizer / coarse_aggregate / fine_aggregate / age。
- 目的 `y`(強度): min=2.33, max=82.60, mean=35.82, std=16.70(単位 MPa)。
  スケールが大きく分散も広い → A1 で `y` の標準化(または平均引き)を検討する余地。
- **初期 n0=8(seed 0)の best_init=66.95 に対し全体 best=82.60、ギャップ +15.65。**
  つまり BO が埋めるべき伸びしろが 15.65 MPa 明確に存在する(A3/A4 の成否はここで測れる)。
- age は他が連続量なのに離散的(1,3,7,28,…日)で分布が偏る可能性 → A1 で要確認。

**Decision:** 最大化問題。pool-based(候補プールから次点選択)= 製造現場の「次の実験選定」に
対応させる。標準化は代理モデル側の責務とし A0 は生データ+bounds のみ保持(再現性のため
初期/プール分割インデックスと seed を npz に同梱)。

**Consequence:** A1 のカーネル長さスケール初期値は標準化後の X 前提で決める。
`y` の広いスケールは GP のノイズ/信号分散の初期値と獲得関数の改善量スケールに効く。
best_init→best のギャップ 15.65 が A3/A4 の「BO は何点で到達するか」の評価基準になる。

---

## A1 — GP代理モデル(自前 ↔ ライブラリ)

> 📘 数式を1行ずつ噛み砕いた解説+図: [`A1-gp-explained.md`](A1-gp-explained.md)

**Built:** `lib/kernels.py`(RBF / Matérn-5/2、両方自前)+ `lib/gp.py`。
fit = 周辺対数尤度 `log p(y|X) = -½yᵀK⁻¹y - ½log|K| - n/2·log2π` を L-BFGS で最大化して
`ℓ, σ_f², σ_n²` を推定(K を Cholesky `K=LLᵀ` で分解、多スタートで多峰回避)。
predict = 事後平均 `μ*=K_*ᵀα`、事後分散 `s²*=k(x*,x*)-vᵀv`。数式・事後分布は自前、
最適化ルーチンのみ scipy。初期8点を学習点の統計で z-score 標準化。実装: `src/01-surrogate.py`。

**Observed:** 自前GP vs `sklearn.GaussianProcessRegressor`(同一標準化データ、プール200点で予測比較)。
| kernel | 自前 LML | sklearn LML | corr(μ) | corr(s) |
|---|---|---|---|---|
| RBF | **−10.417** | **−10.417** | 1.0000 | 1.0000 |
| Matérn-5/2 | −10.663 | −10.663 | 1.0000 | 1.0000 |
- **自前実装は sklearn と尤度・予測平均・予測標準偏差まで完全一致** → Cholesky・尤度・事後の
  数式が正しいことの傍証(ハイブリッド検証の合格)。
- **RBF の LML が Matérn より高い(−10.417 > −10.663)** → この8点では RBF がわずかに良く説明。
  ただし n=8/d=8 と点が少なく、A3 で点が増えると逆転しうる(要再確認)。
- **推定ノイズ `σ_n²` が下限 1e-6 に張り付く(自前・sklearn とも)。** オラクルがほぼ無ノイズな
  8点なので GP は「ノイズ≒0」を選ぶ。両実装が同じ癖を示すのも一致の証拠。sklearn は
  ConvergenceWarning(下限接触)を出すが、in-silico の決定論的評価では想定内。

**Decision:** カーネルは **RBF を既定**(LML で上、式が短く A2 の EI 導出も素直)、
Matérn-5/2 は比較用に併走。ノイズは学習(固定せず)だが、決定論オラクルでは下限に
張り付くため下限 1e-6 を維持(数値安定のジッター `1e-8·σ_f²` は別途加算)。

**Consequence:** ノイズ≒0 のため事後分散は「観測点で0・離れると σ_f² へ飽和」の素直な形。
A2 の EI/UCB はこの s(x) を素直に使える。点が増える A3 で LML のカーネル順位と ℓ を再確認する。

---

## A2 — 獲得関数 EI / UCB / PI

> 📘 EI の導出を1行ずつ噛み砕いた解説+図: [`A2-acquisition.md`](A2-acquisition.md)

**Built:** `lib/acquisition.py`(EI/UCB/PI を閉形式で自前実装)。
- EI(期待改善): `E[max(0, f(x) − y* − ξ)] = (μ−y*−ξ)Φ(z) + s·φ(z)`, `z=(μ−y*−ξ)/s`。
- UCB: `μ(x) + κ·s(x)`。 PI(改善確率): `Φ(z)`。
- 標準正規 `Φ/φ` も自前(`erf` は基本特殊関数)。`s→0` は 0除算回避のため確定極限に場合分け:
  `EI→max(0, μ−y*−ξ)`, `PI→1{μ>y*+ξ}`。
- `02-acquisition.py`: 初期8点の自前GP(RBF)事後をプール1022点に出し EI/UCB/PI の選点を比較。
  教材図(1次元トイ)は `figs_a2.py`(`docs/figs/a2_*.png`)。

**Observed:**
- **ハイブリッド検証 全通過**: 自前`Φ/φ` vs `scipy.stats.norm` 差~1e-16、EI/PI vs scipy版 ~1e-16、
  **EI閉形式 vs モンテカルロ積分(400万サンプル) 差~1e-4**(§A2-2 の積分導出が正しい実証)。
  `s→0` 極限も `max(0,imp)` / `1{imp>0}` を正しく返す。
- **実プールでは既定設定(ξ=0.01, κ=2.0)で EI/UCB/PI が同一点を選んだ**(pool#176, 真の強度76.80,
  μ=1.818(標準化)が突出, s=0.722)。best_init 66.95→76.80 に改善、global 82.60 へ前進。
  → **μ が突出した候補があると活用も探索も同じ方向を指す**(相違は下記トイ/スイープで顕在化)。
- **トイ図では3者の性格差が明瞭**: PI は現ベスト近傍(x≈0.16)の安全な小改善に張り付く(保守的)、
  EI x≈0.80、UCB x≈0.84 と探索寄り。κ↑で UCB は不確かな辺境へ、ξ↑で EI は近ベストの小改善を捨てる。

**Decision:** 既定は **EI(ξ=0.01)**、UCB(κ=2.0)を併走。pool-based なので獲得関数の最大化は
**プール上の argmax(離散化)** で済ませ、連続最適化(L-BFGS多スタート)は導入しない(A3も同様)。

**Consequence:** A3ループは EI をプール上で最大化して次点選択。実プールで初期は活用支配に
なりうる(同一点選択)ため、点が増えて EI/UCB が分岐する反復を A4 で観察する。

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
