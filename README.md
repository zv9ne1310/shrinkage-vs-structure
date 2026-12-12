

**Does the "mathematically optimal" portfolio beat simple methods out-of-sample?**
A walk-forward comparison of seven allocation methods on 10 asset-class ETFs, with transaction
costs, a Michaud-style resampling experiment, and an interactive Streamlit dashboard.

## Methods
Equal Weight · Inverse Volatility · Minimum Variance · Mean-Variance (sample covariance) ·
Mean-Variance (Ledoit-Wolf covariance) · Risk Parity · Hierarchical Risk Parity (HRP)
<img width="1612" height="675" alt="image" src="https://github.com/user-attachments/assets/16b58b60-3ba3-427a-a786-33fb6af85b30" />
<img width="1624" height="803" alt="image" src="https://github.com/user-attachments/assets/da9d094f-c23c-497e-82e4-0b2131ce68e0" />
<img width="1663" height="656" alt="image" src="https://github.com/user-attachments/assets/dfa83f50-fd53-40e7-a0ca-17c9015abd7e" />


## Key design choices
- **No look-ahead:** each month-end rebalance uses only the trailing window (default 3 years).
  A unit test proves that rewriting the future does not change past results.
- **Realistic frictions:** weights drift between rebalances; costs are charged on traded notional.
- **Honest data labelling:** live → cached → synthetic fallback, with the source shown in the UI.
- **Resilience:** if an optimiser fails, the backtest holds the previous weights and counts the failure.

## Run it (Replit or local)
```bash
pip install -r requirements.txt
streamlit run app.py                      # interactive site
python run_pipeline.py --source live      # CLI: metrics.csv + docs/index.html
pytest                                    # tests
```
On Replit: create a Python Repl, upload the folder, press Run. To deploy, use Replit Deployments
(the `.replit` file already points at port 8080).

## Layout
```
app.py              Streamlit dashboard
run_pipeline.py     CLI + static HTML report (docs/ -> GitHub Pages)
quantalloc/         config · data · features · allocators · backtest · metrics · resampling · charts · pipeline
tests/              pytest suite
```

## Reading the results honestly
With 10 assets and a 3-year window, covariance estimation error is modest; the bigger source of
instability in mean-variance is the **noisy mean-return estimate**. Expect Ledoit-Wolf to help the
conditioning of the covariance matrix far more than it changes the final portfolio. Report what you
find; that is a legitimate and interesting result.

## Possible upgrades
Shrinking the mean returns (James-Stein / Black-Litterman) · Ledoit-Wolf vs. MP-clipped covariance
in the backtest (`mp_clip_cov` is already implemented) · more assets incl. ASX (`VAS.AX`) with calendar
alignment · AUD-hedged returns · QuantStats tear-sheets · scheduled data refresh (GitHub Actions) ·
bootstrap confidence intervals on Sharpe differences · PDF memo export.

*General information only; not financial advice. Data via Yahoo Finance (yfinance), which is unofficial.*
