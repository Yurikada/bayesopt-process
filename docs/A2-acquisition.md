# A2 解説 — 獲得関数 EI / UCB / PI を1行ずつ

> この文書は「なぜそのコードで"次の1点"を選べるのか」を数式レベルで腹落ちさせる教材です。
> `scheme.md` が簡潔な設計ログなのに対し、こちらは**EI の閉形式を導出で組み立て、図で確かめる**。
> 対応コード: [`src/lib/acquisition.py`](../src/lib/acquisition.py)、
> 図の生成: [`src/figs_a2.py`](../src/figs_a2.py)、実プール実験: [`src/02-acquisition.py`](../src/02-acquisition.py)。
> 前提: A1 の GP が各点で予測 $\mu(x)$ と不確かさ $s(x)$ を返す([`A1-gp-explained.md`](A1-gp-explained.md))。

---

## 0. 何を解きたいか

A1 の GP は、まだ試していない配合 $x$ に対して「予測 $\mu(x)$」と「不確かさ $s(x)$」を返す。
BO の各反復で決めたいのは一つ:**次にどの1点を実験するか**。ここで2つの欲が衝突する。

- **活用 (exploitation)**: $\mu(x)$ が高い点＝今の予測で有望な点を選びたい。
- **探索 (exploration)**: $s(x)$ が大きい点＝まだよく分かっていない点を選びたい(大化けの可能性)。

**獲得関数** $a(x)$ は $(\mu, s)$ を1つのスコアに畳んで、この綱引きを数式で定義する。
プール上でこの $a(x)$ が最大の点を次に試す。以下、最大化問題・現ベスト $y^\star$ とする。

---

## 1. 「改善量」という確率変数

候補点 $x$ を次に試したとき、ベスト $y^\star$ をどれだけ更新できるかを **改善量** で定義する:

$$
I(x) = \max\!\big(0,\; f(x) - y^\star - \xi\big)
$$

$f(x)$ はその点の真の値、$\xi \ge 0$ は「この幅以上に超えて初めて改善とみなす」マージン
(探索・活用のつまみ、後述)。更新できなければ $0$。ここで **A1 の事後分布より $f(x)$ は確率変数**:

$$
f(x) \sim \mathcal N\!\big(\mu(x),\; s(x)^2\big)
$$

だから $I(x)$ も確率変数で、実際に試すまで値は分からない。そこで**その期待値**を「試す価値」の
点数にする — これが **期待改善 (Expected Improvement, EI)**:

$$
\mathrm{EI}(x) = \mathbb{E}\big[\max(0,\; f(x) - y^\star - \xi)\big]
$$

---

## 2. 積分を2つに割る(導出の核心)

目標値を $\tau = y^\star + \xi$ と置き、$f(x)$ を標準正規 $\varepsilon \sim \mathcal N(0,1)$ で書き直す:

$$
f(x) = \mu + s\,\varepsilon
$$

すると改善が正になる条件は、$z$ を次で定義して:

$$
f(x) - \tau = (\mu - \tau) + s\,\varepsilon > 0
\iff \varepsilon > -z,
\qquad z = \frac{\mu - \tau}{s} = \frac{\mu - y^\star - \xi}{s}
$$

期待値の積分は $\varepsilon > -z$ の範囲だけ取ればよく、被積分関数 $(\mu - \tau + s\varepsilon)$ を
2つに分ける($\phi$ は標準正規密度):

$$
\mathrm{EI} = \underbrace{(\mu - \tau)\int_{-z}^{\infty}\!\phi(\varepsilon)\,d\varepsilon}_{\text{第1項}}
\; + \; \underbrace{s\int_{-z}^{\infty}\!\varepsilon\,\phi(\varepsilon)\,d\varepsilon}_{\text{第2項}}
$$

**第1項の積分** は「$\varepsilon > -z$ の確率」。$\Phi$ を標準正規の累積分布として、対称性 $\Phi(-z)=1-\Phi(z)$ より:

$$
\int_{-z}^{\infty}\phi(\varepsilon)\,d\varepsilon = 1 - \Phi(-z) = \Phi(z)
$$

これは後述の **PI(改善確率)そのもの**。

**第2項の積分** は、恒等式 $\phi'(\varepsilon) = -\varepsilon\,\phi(\varepsilon)$ を使うと $\varepsilon\phi(\varepsilon)$ の
原始関数が $-\phi(\varepsilon)$ なので、$\phi$ が偶関数($\phi(-z)=\phi(z)$)であることから:

$$
\int_{-z}^{\infty}\varepsilon\,\phi(\varepsilon)\,d\varepsilon
= \big[-\phi(\varepsilon)\big]_{-z}^{\infty}
= 0 - \big(-\phi(-z)\big) = \phi(z)
$$

---

## 3. EI の閉形式と2項の意味

2つを戻すと、EI が閉じた式になる:

$$
\boxed{\;\mathrm{EI}(x) = (\mu - y^\star - \xi)\,\Phi(z) \;+\; s\,\phi(z),
\qquad z = \frac{\mu - y^\star - \xi}{s}\;}
$$

**導出から2項の役割が自然に読める:**

- **第1項 $(\mu - y^\star - \xi)\,\Phi(z)$ ＝ 活用**: 平均が目標をどれだけ超えているか $\times$ 改善する確率。
  $\mu$ が高いほど大きい。
- **第2項 $s\,\phi(z)$ ＝ 探索**: 不確かさ $s$ に比例。$\mu$ が目標付近($z\approx0$)でも $s$ が大きければ
  点が高い。$\phi$ は $z=0$ で最大。

**EI は探索と活用を1つの積分から自動で両立している** — これが既定に据える理由。コードは
[`expected_improvement`](../src/lib/acquisition.py) がこの式そのまま:

```python
ei = imp * norm_cdf(z) + s * norm_pdf(z)   # imp = mu - y_best - xi
```

同じ GP 事後でも、獲得関数ごとに選ぶ「次の1点」が違う:

![獲得関数の選点](figs/a2_acquisitions.png)

上段が GP 事後(観測点で締まり、空白で太る)。下段が EI/UCB/PI(形の比較のため各々 $[0,1]$ 正規化)と
各々の $\arg\max$(縦破線)。**PI は現ベスト近傍($x\approx0.16$)の安全な小改善に張り付く**(保守的)、
**EI は $x\approx0.80$**、**UCB は $x\approx0.84$ と探索寄り** — 性格差がはっきり出ている。

---

## 4. PI と UCB、そして探索・活用のつまみ

**PI(改善確率, Probability of Improvement)** は、EI の**第1項の積分だけ**:

$$
\mathrm{PI}(x) = \Pr\big(f(x) > y^\star + \xi\big) = \Phi(z)
$$

改善の「幅」を捨てて確率だけ見る。だから $\xi$ が小さいと「ほぼ確実にちょっとだけ改善」する点に
張り付きやすい(上図の PI が現ベスト近傍を選ぶのはこれ)。EI は幅 $(\mu-y^\star)$ を掛けるので違う。

**UCB(上側信頼限界, Upper Confidence Bound)** は導出不要の別発想:

$$
\mathrm{UCB}(x) = \mu(x) + \kappa\,s(x)
$$

「予測 $+$ 不確かさ $\times$ 係数」。$\kappa$ が探索の強さのつまみ。

**$\xi$ / $\kappa$ の効果**:

![xi/kappa スイープ](figs/a2_xi_kappa_sweep.png)

- **左(EI, $\xi$ スイープ)**: $\xi$ を上げると目標 $\tau=y^\star+\xi$ が上がり、$z$ が下がる。
  近ベストの小さな改善(左の小山)が消え、大きな改善見込みの点だけが残る。
- **右(UCB, $\kappa$ スイープ)**: $\kappa$ を上げると $\arg\max$ が**不確かな辺境へ移動**する
  ($x\approx0.80 \to 0.84 \to 0.89$)。探索の強さがそのまま選点に効く。

---

## 5. $s \to 0$ の極限と実装

$z = (\mu - y^\star - \xi)/s$ は $s\to 0$ で発散する。素朴に計算すると **0除算**になるので、
コードでは場合分けが要る。極限を取ると:

$$
s \to 0 \;\Rightarrow\;
\mathrm{EI} \to \max(0,\; \mu - y^\star - \xi),
\qquad
\mathrm{PI} \to \mathbf 1\{\mu > y^\star + \xi\}
$$

不確かさが消えると EI は「賭け」ではなくなり、**確定した改善幅そのもの**になる
(第2項 $s\,\phi(z)$ が $0$ に潰れる)。導出を確かめると:

- $\mu > \tau$: $z\to+\infty$, $\Phi(z)\to1$, $\phi(z)\to0$ より $\mathrm{EI}\to \mu-\tau$。
- $\mu < \tau$: $z\to-\infty$, $\Phi(z)\to0$, $\phi(z)\to0$ より $\mathrm{EI}\to 0$。

コード([`_z`](../src/lib/acquisition.py) と各獲得関数)は、$s>0$ のマスクで安全化してから極限で上書きする:

```python
pos = s > 0.0
s_safe = np.where(pos, s, 1.0)        # s=0 の 0除算を避ける
z = imp / s_safe
ei = imp * norm_cdf(z) + s * norm_pdf(z)
ei = np.where(pos, ei, np.maximum(imp, 0.0))   # s=0 の確定極限で上書き
```

なお $\Phi, \phi$ も自前で持つ([`norm_cdf`](../src/lib/acquisition.py) は
$\Phi(z)=\tfrac12(1+\mathrm{erf}(z/\sqrt2))$、`erf` は基本特殊関数として使用)。方針は A1 と同じ
**ハイブリッド**: 自前の閉形式を確立ライブラリと突き合わせて正しさを裏取りする。

---

## 6. だから A2 の結果はこうなった(ハイブリッド検証)

[`02-acquisition.py`](../src/02-acquisition.py) と検証スクリプトで確かめた:

| 検証 | 対象 | 結果 |
|---|---|---|
| 自前 $\Phi,\phi$ | vs `scipy.stats.norm` | 差 $\sim 10^{-16}$ |
| EI / PI 閉形式 | vs scipy 版の直接計算 | 差 $\sim 10^{-16}$ |
| **EI 閉形式** | **vs モンテカルロ積分(400万サンプル)** | **差 $\sim 10^{-4}$** |
| $s\to0$ 極限 | $\max(0,\mathrm{imp})$ / $\mathbf 1\{\mathrm{imp}>0\}$ | 一致 |

- **モンテカルロ誤差の範囲で一致** … §2 で導いた積分・閉形式を数値的に点検した結果。特に
  **EI を式変形せず「乱数を400万回引いて $\max(0, f-\tau)$ を平均」という方法**でも
  閉形式に近い値を得た。これは導出の妥当性を支持するが、証明そのものではない。
- **実プールでは既定設定($\xi=0.01,\kappa=2.0$)で EI/UCB/PI が同一点を選んだ**
  (pool#176、真の強度 76.80、$\mu=1.818$ が突出)。best\_init 66.95 → 76.80 に改善し
  global 82.60 へ前進。**$\mu$ が突出した候補があると活用も探索も同じ方向を指す**。
  相違は $\xi/\kappa$ を振るか、点が増えて事後が変わると顕在化する(§3-§4 の図)。

---

## 7. 定着チェック(自分で答えてみる)

1. EI の第2項 $s\,\phi(z)$ が「探索」を担うと言えるのはなぜ? $s\to0$ のとき EI 全体はどうなる?
2. PI と EI の決定的な違いを一言で。なぜ PI は「保守的になりやすい」?
3. $\xi$ を大きくすると EI は探索的/活用的のどちらに寄る? 導出中のどの量が動くから?
4. 実プールで3獲得関数が同じ点を選んだのはなぜ? どういう状況だと分岐する?

<details><summary>答え</summary>

1. $s$ が大きいほど第2項が大きく、不確かな点を高く評価するから。$s\to0$ では第2項が $0$ に潰れ、
   $\mathrm{EI}\to\max(0,\mu-y^\star-\xi)$(確定した改善幅)。無限大にはならない。
2. PI は改善の「幅」を見ず「確率 $\Phi(z)$」だけを見る。だから改善幅は小さくてもほぼ確実に超える
   現ベスト近傍に張り付きやすい(保守的)。EI は幅 $(\mu-y^\star)$ を掛けるので大きな改善を狙う。
3. **探索的**に寄る。目標 $\tau=y^\star+\xi$ が上がり $z=(\mu-\tau)/s$ が下がるので、近ベストの
   小改善が抑えられ、大きな予測改善(や高い不確かさ)を持つ点が相対的に有利になる。
4. $\mu$ が突出した候補が1つあると、活用(高 $\mu$)も探索(その点は $s$ も相応)も同じ点を指すから。
   $\mu$ が拮抗し不確かさの分布に差がある状況、または $\xi/\kappa$ を強めると分岐する。

</details>

---

**次(A3)への橋渡し:** ここで得た「プール各点の獲得スコア」を最大化して**次の1点**を選び、
その点を評価して観測に加え、GP を再フィットして…を繰り返すのが**逐次 BO ループ**。
best-so-far がどれだけの反復で gap(+15.65)を埋めるかを測る。詳しくは A3。
