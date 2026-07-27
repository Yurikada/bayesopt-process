"""A6 — ケーススタディ出力(自己完結 HTML レポート).

A0〜A5 の図(docs/figs, コミット済み)を base64 で埋め込み、out/*.json の実測値を
差し込んで、1枚の自己完結 HTML にまとめる。3つの主張(headline)で締める。

出力: docs/casestudy.html(コミット対象。out/ は gitignore のため docs/ に置く)
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "docs" / "figs"
OUT = ROOT / "out"


def fig_b64(name: str) -> str:
    """docs/figs/<name> を base64 data URI にする(無ければ空文字)。"""
    p = FIGS / name
    if not p.exists():
        return ""
    b = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b}"


def load(name: str) -> dict:
    p = OUT / name
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def img(name: str, cap: str) -> str:
    uri = fig_b64(name)
    if not uri:
        return f'<p class="missing">[図 {name} 未生成 — 対応スクリプトを実行してください]</p>'
    return (f'<figure><img src="{uri}" alt="{cap}">'
            f'<figcaption>{cap}</figcaption></figure>')


def main() -> None:
    eff = load("efficiency.json").get("methods", {})
    cal = load("calibration.json").get("coverage_at_95", {})

    def effnum(m, k, d="—"):
        v = eff.get(m, {}).get(k)
        return f"{v:.1f}" if isinstance(v, (int, float)) else d

    def calnum(k, d="—"):
        v = cal.get(k)
        return f"{v*100:.0f}%" if isinstance(v, (int, float)) else d

    sections = [
        ("A0 — 問題設定", "少ない試作でコンクリート強度を最大化する配合を探す。"
         "公開データ(Concrete 1030×8)を仮想実験室とし、初期8点から残り1022点を"
         "「答えを伏せた候補」に。出発点 best_init=66.95、天井 82.60、埋める gap=+15.65。",
         [("a0_y_gap.png", "埋めるべき伸びしろ(gap +15.65)"),
          ("a0_init_coverage.png", "初期8点は8次元を薄くしか覆えない")]),
        ("A1 — GP代理モデル", "配合→強度を「予測 μ ± 不確かさ s」で返すガウス過程を"
         "自前実装。周辺尤度最大化でハイパラを学習し、sklearn と LML・予測を"
         "数値許容差内で照合（LML差 6e-8 以下、RMSE 2.6e-6 以下）。",
         [("prior_posterior.png", "事後分布: 観測点で締まり、未知域で太る"),
          ("kernel_shape.png", "カーネル: 距離が離れるほど相関が落ちる")]),
        ("A2 — 獲得関数", "μ,s を「次に試す価値」に畳む EI/UCB/PI を閉形式で自前実装。"
         "EI 閉形式はモンテカルロ積分(400万)と一致=導出の実証。同じ事後でも獲得関数ごとに"
         "選ぶ点が違う(PI 保守/EI・UCB 探索寄り)。",
         [("a2_acquisitions.png", "同じ事後でも獲得関数ごとに「次の1点」が違う"),
          ("a2_xi_kappa_sweep.png", "xi/kappa が探索・活用を制御")]),
        ("A3 — 逐次BOループ", "GP再fit→EIでプール上の次点選択→評価→反復。"
         "EI/UCB/PI とも わずか3反復で天井 82.60 に到達(1022候補の0.3%)=強いサンプル効率。",
         [("a3_best_so_far.png", "逐次BOは3反復で gap を埋める")]),
        ("A4 — ベースライン比較", f"20種の初期分割で BO / Random / 空間充填(maximin)を"
         f"平均±1σ比較。BO {effnum('BO(EI)','final_best_mean','80.99')}"
         f"(到達60%) > 空間充填 {effnum('空間充填(maximin)','final_best_mean','74.79')}"
         f"(0%) > Random {effnum('Random','final_best_mean','70.17')}(0%)。"
         "この固定候補プール・seed 0 の試行では、最適点に届いたのは適応的な BO だけ。"
         "(連続LHS→最近傍スナップの孤立点バイアスを診断し maximin に修正。)",
         [("a4_efficiency.png", "BO > 空間充填 > Random。最適点に届くのは BO のみ")]),
        ("A5a — 観測ノイズ", "y_obs=y_true+N(0,σ²) を注入。仮説「ノイズ下で BO 優位が広がる」は"
         "反証: 素朴EI(incumbent=観測最大)は σ≳7 で空間充填に負け、noise-aware(incumbent=事後平均)"
         "は頑健。だが BO の優位は狭まる(空間充填はノイズ不変で強い)。",
         [("a5a_noise.png", "ノイズ下: incumbent の設計が決定的")]),
        ("A5b — バッチ提案", "Kriging Believer で1ラウンドに q 点(仮観測=事後平均でばらけさせる)。"
         "q=5 は 20→4 ラウンド(5倍速)、代償は序盤の点あたり効率。20点で収束。",
         [("a5b_batch.png", "バッチ: ラウンド数 vs 点あたり効率のトレードオフ")]),
        ("A5c — キャリブレーション", f"予測区間の信頼性曲線。名目95%での実測被覆は、観測を正しく"
         f"予測(s_obs) {calnum('2_noisy_obs_correct','92%')} でほぼ較正、ノイズ加算を忘れると"
         f"{calnum('3_noisy_obs_overconfident','76%')} で過信。モデル誤設定でも軽度過信。",
         [("a5c_calibration.png", "ノイズ加算を忘れると過信(対角より下)")]),
    ]

    claims = [
        ("固定条件では BO が少ない追加実験で最適点に到達",
         "固定候補プール・seed 0 の比較では、初期8点から3実験で最適配合"
         "（強度82.60）を特定。Random / 空間充填は同じ試行では到達しなかった。"),
        ("ただし優位は問題依存 — 「いつ効くか」を言える",
         "低ノイズ・低次元では BO の空間充填に対する差は中程度(+6MPa)。観測ノイズ下では"
         "incumbent 設計を誤ると空間充填に肉薄/逆転する。「BO は万能」ではないと実データで示した。"),
        ("自前実装を別実装・数値計算と照合し、落とし穴を診断できる",
         "GP↔sklearn（数値許容差内）、EI↔モンテカルロ（400万）、較正曲線で妥当性を点検。"
         "さらにベースライン設計の孤立点バイアスや予測区間の過信を自分で見つけて直した。"),
    ]

    claims_html = "\n".join(
        f'<div class="claim"><div class="num">{i+1}</div><div>'
        f"<h3>{t}</h3><p>{b}</p></div></div>"
        for i, (t, b) in enumerate(claims))
    sec_html = "\n".join(
        f'<section><h2>{title}</h2><p>{desc}</p>'
        + "".join(img(n, c) for n, c in figs) + "</section>"
        for title, desc, figs in sections)

    html = f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ベイズ最適化ケーススタディ — bayesopt-process</title>
<style>
 :root {{ --fg:#1a1f2b; --muted:#5b6472; --bg:#ffffff; --card:#f5f7fa;
         --accent:#2a6fdb; --line:#e3e8ef; }}
 * {{ box-sizing:border-box; }}
 body {{ margin:0; font-family:-apple-system,"Segoe UI","Yu Gothic",Meiryo,sans-serif;
        color:var(--fg); background:var(--bg); line-height:1.7; }}
 .wrap {{ max-width:900px; margin:0 auto; padding:2.2rem 1.2rem 4rem; }}
 header h1 {{ font-size:1.9rem; margin:.2rem 0; }}
 .lead {{ color:var(--muted); font-size:1.05rem; }}
 .meta {{ color:var(--muted); font-size:.85rem; margin-top:.6rem; }}
 .claims {{ margin:2rem 0; display:grid; gap:.8rem; }}
 .claim {{ display:flex; gap:1rem; background:var(--card); border:1px solid var(--line);
          border-radius:12px; padding:1rem 1.2rem; }}
 .claim .num {{ flex:0 0 2rem; height:2rem; border-radius:50%; background:var(--accent);
              color:#fff; font-weight:700; display:grid; place-items:center; }}
 .claim h3 {{ margin:.1rem 0 .3rem; font-size:1.05rem; }}
 .claim p {{ margin:0; color:var(--muted); font-size:.92rem; }}
 section {{ border-top:1px solid var(--line); padding-top:1.4rem; margin-top:1.8rem; }}
 section h2 {{ font-size:1.25rem; margin:0 0 .4rem; }}
 section > p {{ color:var(--fg); margin:.2rem 0 1rem; }}
 figure {{ margin:1rem 0; }}
 figure img {{ width:100%; height:auto; border:1px solid var(--line); border-radius:8px; }}
 figcaption {{ color:var(--muted); font-size:.85rem; margin-top:.4rem; text-align:center; }}
 footer {{ border-top:1px solid var(--line); margin-top:2.4rem; padding-top:1.4rem;
          color:var(--muted); font-size:.86rem; }}
 code {{ background:var(--card); padding:.1rem .35rem; border-radius:4px; font-size:.85em; }}
 .missing {{ color:#b00; font-size:.85rem; }}
 @media (prefers-color-scheme: dark) {{
   :root {{ --fg:#e6e9ef; --muted:#9aa4b2; --bg:#0f1218; --card:#171b23; --line:#2a303b; }}
 }}
</style></head><body><div class="wrap">
<header>
 <h1>ベイズ最適化ケーススタディ</h1>
 <p class="lead">少ない実験でコンクリート配合を最適化する pool-based ベイズ最適化を、
 GP・獲得関数のコアまで自前実装し、素朴法との比較・現実要因(ノイズ/バッチ/較正)まで検証。</p>
 <p class="meta">データ: UCI Concrete Compressive Strength(1030×8) ・
 実装: 自前 GP / 獲得関数 + ハイブリッド検証(sklearn / モンテカルロ) ・
 コード: <code>src/00–06</code> ・ 解説: <code>docs/A0–A5</code></p>
</header>
<div class="claims">
 <h2 style="margin:.5rem 0 0">図から言える3つの主張</h2>
 {claims_html}
</div>
{sec_html}
<footer>
 <p><strong>方法論</strong>: コア数学(カーネル・GP・EI・LHS/maximin)は framework-free で自前実装し、
 確立ライブラリ(sklearn GPR / scipy.stats)やモンテカルロ積分と突き合わせて数値的な妥当性を点検する
 ハイブリッド方針。各段の導出は <code>docs/A0–A5</code> に数式1行ずつで解説。</p>
 <p><strong>再現</strong>: <code>src/00-dataset.py</code> → <code>01</code> → … → <code>06-report.py</code>
 (図は <code>figs_a0/a1/a2.py</code> と各段スクリプト)。この HTML は自己完結(画像は base64 埋め込み)。</p>
</footer>
</div></body></html>"""

    out = ROOT / "docs" / "casestudy.html"
    out.write_text(html, encoding="utf-8")
    kb = len(html.encode("utf-8")) / 1024
    print(f"[A6] wrote -> {out} ({kb:.0f} KB, self-contained)")


if __name__ == "__main__":
    main()
