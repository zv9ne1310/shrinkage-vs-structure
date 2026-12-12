"""CLI: run the full study and export a standalone HTML report (docs/index.html).

    python run_pipeline.py --source auto --start 2007-06-01
The docs/ folder can be published directly with GitHub Pages.
"""
from __future__ import annotations

import argparse
import logging
from datetime import datetime

from quantalloc import charts
from quantalloc.allocators import build_allocators
from quantalloc.config import DISCLAIMER, DOCS_DIR, OUTPUT_DIR, BacktestConfig, DEFAULT_START
from quantalloc.pipeline import full_corr, run_pipeline
from quantalloc.resampling import run_resampling


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="auto", choices=["auto", "live", "cache", "synthetic"])
    p.add_argument("--start", default=DEFAULT_START)
    p.add_argument("--lookback", type=int, default=756)
    p.add_argument("--cost-bps", type=float, default=10.0)
    p.add_argument("--sims", type=int, default=200)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = BacktestConfig(lookback_days=a.lookback, cost_bps=a.cost_bps)
    out = run_pipeline(cfg, a.start, a.source)
    OUTPUT_DIR.mkdir(exist_ok=True)
    DOCS_DIR.mkdir(exist_ok=True)
    out.table.to_csv(OUTPUT_DIR / "metrics.csv")

    window = out.returns.iloc[-cfg.lookback_days:]
    rs = run_resampling(window, build_allocators(cfg), n_sims=a.sims)
    corr = full_corr(out.returns)
    figs = [charts.fig_equity(out.results), charts.fig_drawdown(out.results),
            charts.fig_risk_return(out.table), charts.fig_turnover(out.table),
            charts.fig_weights_area(out.results["Mean-Variance (Sample)"]),
            charts.fig_weights_area(out.results["HRP"]),
            charts.fig_dendrogram(corr), charts.fig_corr_heatmap(corr),
            charts.fig_weight_dispersion(rs), charts.fig_frontier_cloud(rs)]
    fmt = {c: "{:.1%}" for c in ["CAGR", "Volatility", "Max Drawdown", "Annual Turnover",
                                 "Avg Monthly Weight Change", "Avg Max Weight"]}
    fmt.update({c: "{:.2f}" for c in ["Sharpe", "Sortino", "Calmar", "Avg Effective N"]})
    html_table = out.table.drop(columns="Failed Rebalances").style.format(fmt).to_html()
    body = "".join(f.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
                   for i, f in enumerate(figs))
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Shrinkage vs. Structure</title>
<style>body{{font-family:Inter,Segoe UI,Arial,sans-serif;max-width:1000px;margin:auto;padding:24px;color:#222}}
table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #ddd;padding:4px 8px;text-align:right}}</style>
</head><body><h1>Shrinkage vs. Structure</h1>
<p>Seven portfolio allocation methods tested walk-forward on 10 asset-class ETFs.
Data: {out.source}. Generated {datetime.now():%Y-%m-%d}.</p>
<h2>Scorecard</h2>{html_table}{body}
<p style="font-size:12px;color:#666">{DISCLAIMER}</p></body></html>"""
    (DOCS_DIR / "index.html").write_text(page, encoding="utf-8")
    print(out.table.round(3).to_string())
    print(f"\nReport written to {DOCS_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
