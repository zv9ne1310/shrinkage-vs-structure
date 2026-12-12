# Shrinkage vs. Structure

### Does the "mathematically optimal" portfolio actually beat simple methods on data it hasn't seen?

A research project and interactive website that tests **seven portfolio-allocation methods** on a universe of **10 asset-class ETFs**, using a strict walk-forward backtest with realistic transaction costs. It then runs a **resampling experiment** that shows, visually, how estimation error makes "optimal" portfolios unstable.

**Live app:** `[<your-streamlit-link>](https://shrinkage-vs-structure-8xhpgexjpcg78ujb4maaaq.streamlit.app/)` &nbsp;|&nbsp; **Static report:** `<your-github-pages-link>`

> *General information and education only. Not financial advice. See the [disclaimer](#disclaimer).*

![Equity curves](docs/img/equity.png)
*(Replace with your screenshots after running on live data: equity curves, weight instability, resampling scatter.)*

---

## Table of contents
1. [Summary](#1-summary)
2. [Why this problem matters](#2-why-this-problem-matters)
3. [Key findings](#3-key-findings)
4. [Quick start](#4-quick-start)
5. [The investment universe (and why each ETF is here)](#5-the-investment-universe)
6. [Using ASX-domiciled ETFs (Australian investor version)](#6-using-asx-domiciled-etfs)
7. [The seven methods](#7-the-seven-methods)
8. [Backtest design](#8-backtest-design)
9. [Performance metrics explained](#9-performance-metrics-explained)
10. [The resampling experiment](#10-the-resampling-experiment)
11. [Dashboard guide](#11-dashboard-guide)
12. [Project structure](#12-project-structure)
13. [Configuration reference](#13-configuration-reference)
14. [Testing and quality](#14-testing-and-quality)
15. [Limitations and honest caveats](#15-limitations-and-honest-caveats)
16. [Roadmap](#16-roadmap)
17. [References](#17-references)
18. [Disclaimer](#disclaimer)

---

## 1. Summary

| | |
|---|---|
| **Question** | Do sophisticated allocation methods beat simple ones out-of-sample, after costs? |
| **Universe** | 10 liquid ETFs spanning equities, bonds, credit, gold, commodities and property |
| **Methods** | Equal Weight, Inverse Volatility, Minimum Variance, Mean-Variance (sample), Mean-Variance (Ledoit-Wolf), Risk Parity, Hierarchical Risk Parity |
| **Evaluation** | Monthly walk-forward rebalancing, 3-year estimation window (configurable), 10 bps trading cost (configurable) |
| **Extras** | Covariance shrinkage, Marchenko-Pastur eigenvalue clipping, Michaud-style resampling, interactive dashboard, static HTML report |
| **Stack** | Python, pandas, NumPy, SciPy, scikit-learn, Plotly, Streamlit |

## 2. Why this problem matters

Classic mean-variance optimisation (Markowitz, 1952) says: given expected returns and a covariance matrix, there is a best portfolio. In practice those inputs are **estimated from limited, noisy history**. The optimiser treats the estimates as truth and builds large, concentrated positions on whatever looks best in the sample, often just noise. This is called **estimation error** or "error maximisation".

Consequences if you ignore it:
- Extreme, concentrated portfolios (a few assets at near 100% weight)
- Weights that swing from month to month, producing high **turnover**
- High trading costs that erode any edge
- Disappointing results out-of-sample

Two broad families of fixes are compared here:
- **Shrinkage** (Ledoit-Wolf): pull the noisy covariance estimate toward a simpler, more stable target.
- **Structure** (Risk Parity, HRP, Inverse Volatility, Equal Weight): avoid depending on fragile inputs, or use the asset hierarchy instead of matrix inversion.

A well-known result (DeMiguel, Garlappi & Uppal, 2009) is that naive 1/N diversification is surprisingly hard to beat out-of-sample. This project lets you test that claim yourself.

## 3. Key findings

> **Fill this in with your own results after running on live data. Do not publish numbers you have not produced.**

Template:

- **Best risk-adjusted method:** `<method>` (Sharpe `<x.xx>`, CAGR `<x.x%>`, max drawdown `<x.x%>`).
- **Turnover:** sample Mean-Variance traded about `<x>` times the portfolio per year versus `<x>` for Equal Weight.
- **Does shrinkage help?** `<Yes / barely / no>`. With only 10 assets and a 3-year window, covariance estimation error is modest, so Ledoit-Wolf may change results only slightly. The noisy **mean-return** estimates are usually the bigger problem. A small effect is still a valid finding.
- **Resampling:** the least stable method was `<method>` (average weight std-dev `<x%>` across resamples); the most stable was `<method>`.

Include period tested, data source and cost assumption next to every number.

## 4. Quick start

```bash
git clone https://github.com/<you>/shrinkage-vs-structure.git
cd shrinkage-vs-structure
pip install -r requirements.txt

streamlit run app.py                         # interactive website
python run_pipeline.py --source live         # CLI run, writes outputs/metrics.csv + docs/index.html
pytest                                        # run the test suite
```

**Data sources** (`--source` / sidebar selector):

| Value | Behaviour |
|---|---|
| `auto` | Try live download, then the saved file in `data/prices.csv`, then synthetic demo data |
| `live` | Yahoo Finance via `yfinance`; saves a cache; errors if unavailable |
| `cache` | Use only the saved file |
| `synthetic` | Factor-model fake data for demos and tests. The app shows a warning banner when it is used. It is **not** market data |

`yfinance` is an unofficial scraper and can be rate-limited or blocked on cloud hosts. If live data fails, wait and retry, or run locally once and commit `data/prices.csv` (remove the line from `.gitignore` if you want it tracked).

## 5. The investment universe

Ten US-listed ETFs, chosen so each one represents a **distinct source of risk and return**. If two assets move almost identically, the optimiser has little to work with. Diversification only exists where assets behave differently.

| Ticker | Exposure | Role in the portfolio | Why it is here |
|---|---|---|---|
| **SPY** | US large-cap equities (S&P 500) | Core growth asset | The most liquid equity benchmark; drives most risk in a typical portfolio |
| **EFA** | Developed markets ex-US equities | Equity diversification | Different economies and currencies from the US; correlated with SPY but not identical |
| **EEM** | Emerging-market equities | Higher-risk growth | Higher volatility and a distinct cycle; tests how methods handle a "wild" asset |
| **IEF** | US Treasuries, 7-10 year | Defensive, medium duration | Classic diversifier; typically rallies when equities fall in growth scares |
| **TLT** | US Treasuries, 20+ year | Long-duration rates exposure | Very sensitive to interest rates; shows how methods treat a high-volatility bond |
| **LQD** | US investment-grade corporate bonds | Credit with moderate risk | Mix of rate and credit risk; sits between Treasuries and equities |
| **HYG** | US high-yield corporate bonds | Equity-like credit | Behaves partly like equities in stress; shows hidden correlation |
| **GLD** | Gold | Real asset / crisis hedge | Low correlation to most assets; a physically backed commodity exposure |
| **DBC** | Broad commodity futures | Inflation-sensitive real asset | Driven by energy and industrial cycles; tracks futures, not physical goods |
| **VNQ** | US REITs (listed property) | Income and real-estate cycle | Rate-sensitive, equity-linked, but with its own property cycle |

**Design notes**
- Ten assets means **55 distinct covariance parameters** (10 variances + 45 correlations): enough to create estimation error, few enough to inspect by eye.
- All ten have history from roughly 2007 or earlier, giving more than one full market cycle including the 2008 crisis, the 2020 crash and the 2022 rates shock.
- Prices are **adjusted** (dividends reinvested), so returns are total returns.

## 6. Using ASX-domiciled ETFs

The default universe is US-listed because it is liquid, long-history and standard in research. An Australian investor may prefer ASX-listed equivalents, for these reasons:

- **Currency.** US ETFs are priced in USD. Unless a product is hedged, an Australian investor's returns also depend on AUD/USD moves. ASX-listed products are priced in AUD.
- **Trading hours and convenience.** ASX products trade during Australian hours and settle in AUD through local brokers.
- **Tax and structure considerations.** US-domiciled funds can bring extra paperwork and US-specific rules for non-US residents (for example withholding tax on distributions and US estate-tax exposure above certain thresholds), while ASX-listed funds issue Australian tax statements and may pass through franking credits on Australian shares. These rules are complex and change; **check with a registered tax professional. This is not tax advice.**

### Possible ASX equivalents

> Tickers and products change, merge and close. **Verify each one on the ASX or the issuer's website before use**, and check its inception date, fees, liquidity and whether it is currency-hedged.

| US ETF | Exposure | Possible ASX-listed alternatives (verify) | Notes |
|---|---|---|---|
| SPY | US large caps | `IVV.AX` (S&P 500), `VTS.AX` (total US market) | Unhedged versions carry AUD/USD risk |
| EFA | Developed ex-US | `VGS.AX` (global developed, **includes US**), `IVE.AX` (EAFE) | VGS overlaps heavily with SPY, so correlations rise |
| EEM | Emerging markets | `IEM.AX`, `VGE.AX` | Check index differences (MSCI vs FTSE) |
| IEF | Medium-term government bonds | `VGB.AX` (Australian government bonds), `VAF.AX` (Australian fixed interest) | Duration profile differs from US Treasuries |
| TLT | Long-duration bonds | Few direct matches in Australia | Consider dropping it, or use a long-duration fund if available |
| LQD | Investment-grade credit | `VCF.AX` (international credit, hedged), `CRED.AX` (Australian corporate bonds) | Hedging changes the return profile |
| HYG | High-yield credit | Very limited ASX choice | Often easiest to omit or keep as a USD reference asset |
| GLD | Gold | `GOLD.AX`, `PMGOLD.AX` (physically backed, AUD), `QAU.AX` (hedged) | Gold in AUD often differs from gold in USD |
| DBC | Commodities | `QCB.AX` (hedged commodities basket) | Check the structure and hedging |
| VNQ | Property | `VAP.AX` (Australian property), `DJRE.AX` (global property) | Australian property differs from US REITs |

### Adding an Australian home-bias asset

A natural variation is to add **Australian equities** to the existing universe, for example `VAS.AX` (broad ASX market), `IOZ.AX` or `STW.AX` (ASX 200). This introduces **franking-credit-heavy, bank- and resources-dominated** exposure that differs from global equities.

```python
# quantalloc/config.py  (example "AU-flavoured" universe: edit and re-run)
UNIVERSE = {
    "VAS.AX": "Australian Equities",
    "VGS.AX": "Global Developed Equities (AUD)",
    "VGE.AX": "Emerging Market Equities (AUD)",
    "VGB.AX": "Australian Government Bonds",
    "VAF.AX": "Australian Fixed Interest",
    "GOLD.AX": "Physical Gold (AUD)",
    "VAP.AX": "Australian Property Securities",
}
```

### Practical issues when mixing markets or going all-ASX

1. **Shorter history.** Many ASX ETFs launched in the 2010s. Set a later `DEFAULT_START`, and consider a shorter lookback (for example 504 days). With a 3-year window and about 8 years of data, you only get about 5 years of out-of-sample results, so state this clearly.
2. **Calendar mismatch.** ASX and US holidays differ. The data cleaner keeps only dates where **all** assets have prices, which drops some days but avoids fake returns. Time-zone differences also mean ASX and US closing prices are not simultaneous, which slightly understates correlations (a known effect called asynchronous trading).
3. **Currency.** Mixing USD-priced and AUD-priced assets without converting makes returns inconsistent. Either use all-AUD products, or convert USD series using AUD/USD (for example `AUDUSD=X` on Yahoo) before computing returns. Converting is a roadmap item.
4. **Franking credits.** Adjusted prices include dividends but **not** the tax benefit of franking credits. Results for Australian shares are therefore a pre-tax, pre-franking measure.
5. **Costs.** ASX brokerage and bid-ask spreads differ from the default 10 bps assumption. Adjust `cost_bps` to your actual costs.

## 7. The seven methods

Every method is a function: **past returns in, long-only weights out** (weights are non-negative and sum to 1). Only the supplied window is ever used, so no future data can leak in.

### 1. Equal Weight (1/N)
Put the same amount in every asset. No estimation, so no estimation error. Surprisingly strong baseline.

### 2. Inverse Volatility
Weight proportional to `1 / σᵢ`. Calmer assets get more capital. Uses volatilities only and ignores correlations.

### 3. Minimum Variance
Find the long-only mix with the lowest total variance:

$$\min_w \; w^\top \Sigma w \quad \text{s.t.} \quad \sum_i w_i = 1,\; w_i \ge 0$$

Needs only the covariance matrix Σ, not expected returns, so it avoids the worst source of noise. It can still concentrate in a few low-risk assets.

### 4. Mean-Variance, sample covariance (Markowitz)
Maximise expected return minus a risk penalty:

$$\max_w \; \mu^\top w - \tfrac{\gamma}{2}\, w^\top \Sigma w$$

μ is the historical mean return and Σ the sample covariance. γ (default 5) is risk aversion. This is the "textbook" optimiser and the main subject of the experiment. It is known to produce extreme weights because it trusts noisy estimates.

### 5. Mean-Variance, Ledoit-Wolf covariance
Same optimiser, but Σ is replaced by a **shrunk** estimate:

$$\Sigma_{\text{shrunk}} = (1-\delta)\,S + \delta\,F$$

S is the sample covariance and F a structured target (a scaled identity matrix). The Ledoit-Wolf method picks the optimal δ analytically. You can also set δ manually in the dashboard to see the effect. Shrinkage improves the **conditioning** of Σ (a smaller ratio of largest to smallest eigenvalue), which stops the optimiser amplifying noise.

*Note: shrinkage applies to the covariance only. Expected returns are still raw historical means, which is the likelier source of remaining instability.*

### 6. Risk Parity
Each asset contributes the **same amount of risk** to the portfolio, rather than the same amount of money. Solved with the convex form:

$$\min_w \; \tfrac12 w^\top \Sigma w - \tfrac1n \sum_i \ln w_i$$

then normalised to sum to 1. Holds more of low-volatility assets such as bonds, so it often looks bond-heavy.

### 7. Hierarchical Risk Parity (HRP)
From López de Prado (2016). Steps:
1. Convert correlations to distances: `d = sqrt(0.5 × (1 − ρ))`.
2. **Cluster** assets hierarchically (single linkage) so similar assets sit together.
3. **Reorder** the covariance matrix so related assets are adjacent (quasi-diagonalisation).
4. **Recursive bisection:** split the ordered list in two, then allocate between halves in inverse proportion to each half's variance. Repeat down the tree.

**Key advantage:** HRP never inverts the covariance matrix, so it stays stable when the matrix is noisy or poorly conditioned. The dendrogram in the dashboard shows the clusters it finds (for example equities grouped together, Treasuries grouped together).

### Marchenko-Pastur eigenvalue clipping (implemented, not in the default backtest)
`features.mp_clip_cov` denoises the correlation matrix. Eigenvalues below the random-matrix upper edge `(1 + √(n/T))²` are treated as noise and replaced by their average. It is available as an upgrade path and covered by a unit test.

## 8. Backtest design

**Walk-forward loop**

```
for each month-end t (after the first full estimation window):
    1. take the trailing window of returns up to and including t
    2. run the allocator -> target weights
    3. trade from the drifted current weights to the target; pay costs
    4. hold until the next month-end; weights drift with prices
```

**Design choices and why**
- **No look-ahead bias.** Weights at `t` use only data up to `t`. A unit test rewrites all future returns and confirms past results do not change.
- **Drifting weights.** Between rebalances, winners grow as a share of the portfolio. Turnover is measured against these drifted weights, not the previous target, which is how real portfolios behave.
- **Transaction costs.** Cost = traded notional × `cost_bps`, charged on the first day of each holding period. Initial purchase counts as full turnover.
- **Resilience.** If an optimiser fails to converge on some date, the backtest holds the previous weights, logs a warning, and counts the failure in the results.
- **Long-only, fully invested.** No leverage or shorting, with an optional per-asset weight cap.
- **Simple returns,** computed from adjusted prices.

## 9. Performance metrics explained

| Metric | Meaning | Why it matters |
|---|---|---|
| **CAGR** | Compound annual growth rate | Headline growth |
| **Volatility** | Annualised standard deviation of daily returns | How bumpy the ride is |
| **Sharpe** | Excess return ÷ volatility | Return per unit of total risk |
| **Sortino** | Excess return ÷ downside deviation | Penalises only bad volatility |
| **Max Drawdown** | Worst peak-to-trough fall | What an investor would actually have lived through |
| **Calmar** | CAGR ÷ \|max drawdown\| | Return relative to worst loss |
| **Annual Turnover** | Traded notional per year ÷ portfolio value | Cost driver; 100% means trading the whole portfolio once a year |
| **Avg Monthly Weight Change** | Mean total change in target weights between rebalances | Weight stability |
| **Avg Effective N** | Mean of `1 / Σwᵢ²` | How many assets the portfolio really uses. 10 = perfectly even; near 1 = concentrated in one asset |
| **Avg Max Weight** | Mean of the largest single weight | Concentration |

Sharpe uses a configurable risk-free rate (default 0%), so absolute Sharpe values are slightly flattering; **compare methods with each other, not with external figures.**

## 10. The resampling experiment

**Idea (Michaud-style):** treat the latest estimation window as if it were the true world, with its own mean μ and covariance Σ. Then:

1. Simulate many alternative histories of the same length from (μ, Σ).
2. Re-run every allocation method on each simulated history.
3. Measure how much each method's weights change from one simulation to the next.

If two histories drawn from **exactly the same true world** produce wildly different portfolios, the method is trading on noise.

**Outputs**
- **Weight instability bar chart:** average standard deviation of each asset's weight across resamples. Lower is more stable.
- **Box plots** of each asset's weight for a chosen method.
- **Risk-return scatter:** each resampled portfolio plotted using the *true* inputs. A tight cluster means robust; a wide cloud means unstable.
- **Resampled (Michaud) mean-variance weights:** the average of sample mean-variance weights across simulations, a classic noise-reduction technique.
- **Diagnostics:** Ledoit-Wolf shrinkage intensity and covariance condition numbers before and after shrinkage.

Limitation: simulated data is multivariate normal, so it has no fat tails or volatility clustering. It isolates estimation error but understates real-world messiness.

## 11. Dashboard guide

| Tab | What you see |
|---|---|
| **Overview** | Scorecard table, headline metrics, growth-of-$1 chart |
| **Performance** | Risk vs. return, turnover comparison, drawdowns, CSV download |
| **Weights & clusters** | Weight history per method, HRP dendrogram, clustered correlation heatmap |
| **Estimation error** | Resampling experiment, shrinkage diagnostics |
| **Method & data** | Plain-English method summary and universe |

**Sidebar controls:** data source, start date, estimation window (1-5 years), cost (0-50 bps), Ledoit-Wolf auto or manual shrinkage, risk aversion γ, maximum weight per asset, and which methods to run.

Things worth trying:
- Raise the cost to 30-50 bps and watch the high-turnover methods fall behind.
- Cap the maximum weight at 25% and see how much of Mean-Variance's behaviour comes from concentration.
- Shorten the window to 1 year and watch estimation error get worse.

## 12. Project structure

```
shrinkage-vs-structure/
├── app.py                  # Streamlit dashboard
├── run_pipeline.py         # CLI: run study, export metrics.csv and docs/index.html
├── requirements.txt
├── .replit                 # Replit run/deploy config (port 8080)
├── .streamlit/config.toml  # Server and theme settings
├── quantalloc/
│   ├── config.py           # Universe, paths, BacktestConfig, disclaimer
│   ├── data.py             # Download, cleaning, cache, synthetic fallback
│   ├── features.py         # Returns; sample / Ledoit-Wolf / MP-clipped covariance; distances
│   ├── allocators.py       # The seven methods and the registry
│   ├── backtest.py         # Walk-forward engine with drift and costs
│   ├── metrics.py          # Performance and stability metrics
│   ├── resampling.py       # Michaud-style experiment
│   ├── charts.py           # Plotly figures
│   └── pipeline.py         # Orchestration shared by app and CLI
├── tests/test_core.py      # pytest suite
├── data/                   # Cached prices
├── outputs/                # CLI outputs (metrics.csv)
└── docs/                   # Static report (publish with GitHub Pages)
```

## 13. Configuration reference

Edit `quantalloc/config.py` or use the dashboard.

| Parameter | Default | Meaning |
|---|---|---|
| `lookback_days` | 756 | Estimation window (about 3 years of trading days) |
| `cost_bps` | 10 | Cost per unit of traded notional, in basis points |
| `rf_annual` | 0.0 | Risk-free rate used in Sharpe and Sortino |
| `mv_risk_aversion` | 5.0 | γ in the mean-variance objective |
| `shrinkage` | `None` | `None` = Ledoit-Wolf automatic; or a manual δ between 0 and 1 |
| `max_weight` | 1.0 | Per-asset cap (1.0 = uncapped) |
| `UNIVERSE` | 10 US ETFs | Dictionary of ticker to description |
| `DEFAULT_START` | 2007-06-01 | Start date of the data download |

## 14. Testing and quality

```bash
pytest
```

The suite checks that:
- every allocator returns valid long-only weights summing to 1;
- **there is no look-ahead bias** (rewriting future returns leaves past results unchanged);
- transaction costs reduce returns;
- Ledoit-Wolf improves covariance conditioning;
- eigenvalue clipping preserves variances;
- bad configurations and tiny datasets are rejected.

Code style: typed function signatures, docstrings on all modules, explicit error handling around network, optimiser and I/O boundaries, and logging instead of silent failures.

## 15. Limitations and honest caveats

- **Backtests are not forecasts.** One historical path, one set of dates. Results depend on the period chosen.
- **Data quality.** `yfinance` is unofficial and unsupported. Treat results as research-grade, not audit-grade.
- **Survivorship and selection bias.** The ten ETFs were chosen with hindsight as sensible representatives of their asset classes.
- **Expected-return noise.** Mean-variance methods rely on historical mean returns, which are very noisy. Ledoit-Wolf does not fix this.
- **Costs are simplified.** A flat bps charge ignores bid-ask spreads that vary over time, market impact, and fund fees beyond what is in adjusted prices.
- **No tax, currency or franking modelling.** See Section 6 for Australian considerations.
- **Resampling assumes normal returns.**
- **Statistical significance.** Differences in Sharpe between methods are often within noise. Bootstrap confidence intervals are on the roadmap.

## 16. Roadmap

- [ ] Shrink expected returns (James-Stein / Bayes-Stein) and compare with Black-Litterman
- [ ] Add `mp_clip_cov` as a backtest method
- [ ] AUD conversion and hedged versus unhedged comparison
- [ ] AU-flavoured universe preset in the dashboard
- [ ] Bootstrap confidence intervals on Sharpe differences
- [ ] QuantStats tear-sheet export and one-page PDF memo
- [ ] Scheduled data refresh (GitHub Actions)
- [ ] Time-varying transaction costs and capacity limits
- [ ] Rolling-window and regime-split analysis (for example 2008, 2020, 2022)

## 17. References

- Markowitz, H. (1952). *Portfolio Selection.* Journal of Finance.
- Michaud, R. (1998). *Efficient Asset Management.* Harvard Business School Press.
- Ledoit, O. & Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices.* Journal of Multivariate Analysis.
- Marchenko, V. & Pastur, L. (1967). *Distribution of eigenvalues for some sets of random matrices.*
- Maillard, S., Roncalli, T. & Teïletche, J. (2010). *The properties of equally weighted risk contribution portfolios.* Journal of Portfolio Management.
- DeMiguel, V., Garlappi, L. & Uppal, R. (2009). *Optimal versus naive diversification: how inefficient is the 1/N portfolio strategy?* Review of Financial Studies.
- López de Prado, M. (2016). *Building diversified portfolios that outperform out of sample.* Journal of Portfolio Management.

## Disclaimer

This project is for **education and research only**. It provides general information, not personal financial, tax or legal advice, and does not take your objectives, financial situation or needs into account. Results are hypothetical, based on historical data, and exclude many real-world costs and taxes. Past performance does not predict future results. Before making investment decisions, consider seeking advice from a licensed Australian financial services provider. Data comes from Yahoo Finance via `yfinance`, an unofficial source.

---

*Built by `<your name>`. Feedback welcome via GitHub Issues.*
