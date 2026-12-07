# StockGraphs

**Do stock networks help? A leakage-free evaluation of graph neural networks for cross-sectional
return and volatility prediction.**

Graph neural networks (GNNs) built on stock networks are often reported to improve financial
forecasts. This project tests that claim under three conditions:

- **Strict time-ordering.** Graphs and features use only past data, evaluation is walk-forward, and
  training samples whose target window overlaps the next period are purged.
- **Strong baselines.** The GNNs are compared with Ridge, XGBoost, an MLP and an MLP that averages
  its neighbours' features.
- **Control graphs.** The same GNNs are trained on a random graph and a sector graph, to separate
  information carried by the network from the extra model capacity.

📓 **Notebook with outputs:** [`StockGraphs.ipynb`](StockGraphs.ipynb)

## Main findings (S&P 500 stocks, test period 2014–2025, 622 weeks)

1. **Returns: no gain from graphs.** No GNN beats the plain MLP; all differences in rank IC are
   within ±0.003, with p > 0.4. The correlation graph is no better than a random or a sector graph.
   Ridge regression has the highest rank IC (0.028, Newey–West t = 4.75). The long–short signal is
   real before costs, but at about 68% weekly turnover it disappears after 10 bp trading costs.
2. **Volatility: the neural models and XGBoost beat the HAR baseline clearly.** They reduce the MSE
   of log realised volatility by 9–11% relative to a pooled HAR-type model (Ridge: 3%). The tested
   comparisons with HAR (MLP, SAGE, GAT and XGBoost) remain significant after Holm correction.
3. **Volatility: graph models are slightly better than the MLP, but not because of the network.**
   The best model is the graph transformer (MSE 0.1238 against 0.1271 for the MLP). However, SAGE on
   a *random* graph performs as well as SAGE on the correlation graph (difference 0.0001), so the
   small gain looks like pooling of information across stocks rather than use of the correlation
   structure. No GNN-versus-MLP or graph-versus-control difference survives correction for the 47
   paired tests. The closest is GAT on the correlation graph versus GAT on the random graph:
   p = 0.002 before correction and 0.086 after.

**Conclusion:** once look-ahead is removed and proper controls are used, these data give no evidence
that stock-correlation graphs carry predictive information beyond each stock's own features.

## Results

### Returns task: next-week cross-sectional ranking

Rank IC is the per-date Spearman correlation between predictions and realised returns. The
long–short portfolio is equal-weighted, long the top 10% and short the bottom 10% of predictions,
held for one week. Neural models and XGBoost average the predictions of 3 seeds.

| Model | Rank IC | IC seed s.d. | IC IR (ann.) | NW t | L–S return | L–S vol | Sharpe (gross) | Sharpe (net) | Turnover |
|---|---|---|---|---|---|---|---|---|---|
| Ridge | **0.028** | – | **1.30** | **4.75** | 0.147 | 0.143 | **1.03** | −0.02 | 0.72 |
| XGBoost | 0.025 | 0.000 | 1.27 | 4.72 | 0.130 | 0.135 | 0.97 | −0.09 | 0.68 |
| MLP | 0.021 | 0.002 | 0.88 | 3.09 | 0.126 | 0.172 | 0.73 | −0.07 | 0.66 |
| MLP+nbr | 0.022 | 0.003 | 0.92 | 3.39 | 0.152 | 0.173 | 0.88 | 0.07 | 0.67 |
| GCN | 0.018 | 0.003 | 0.73 | 2.53 | 0.124 | 0.175 | 0.71 | −0.09 | 0.68 |
| SAGE | 0.021 | 0.002 | 0.95 | 3.41 | 0.126 | 0.160 | 0.79 | −0.10 | 0.69 |
| GAT | 0.019 | 0.005 | 0.73 | 2.65 | 0.130 | 0.190 | 0.69 | −0.03 | 0.65 |
| GraphTransformer | 0.021 | 0.002 | 0.87 | 3.01 | 0.121 | 0.168 | 0.72 | −0.11 | 0.68 |
| SAGE (sector) | 0.024 | 0.004 | 1.04 | 3.66 | 0.106 | 0.164 | 0.65 | −0.21 | 0.68 |
| SAGE (random) | 0.024 | 0.003 | 1.03 | 3.61 | 0.126 | 0.160 | 0.79 | −0.11 | 0.69 |
| GAT (sector) | 0.025 | 0.003 | 1.00 | 3.42 | 0.119 | 0.183 | 0.65 | −0.11 | 0.67 |
| GAT (random) | 0.022 | 0.002 | 0.87 | 3.01 | 0.130 | 0.186 | 0.70 | −0.06 | 0.68 |
| Reversal (−r5) | 0.015 | – | 0.58 | 2.12 | 0.072 | 0.189 | 0.38 | −0.56 | 0.86 |
| Momentum (12-1) | 0.008 | – | 0.25 | 0.99 | −0.015 | 0.225 | −0.07 | −0.20 | 0.14 |

The portfolio returns are affected by survivorship bias (see Limitations), and the net Sharpe ratios
show that none of these signals is profitable after costs at weekly rebalancing.

### Volatility task: next-month realised volatility

The loss is the per-date MSE of log annualised realised volatility over the next 20 trading days;
QLIKE is computed on variances.

| Model | MSE | MSE seed s.d. | QLIKE |
|---|---|---|---|
| GraphTransformer | **0.1238** | 0.0002 | **0.3992** |
| MLP+nbr | 0.1240 | 0.0020 | 0.4081 |
| SAGE (random) | 0.1246 | 0.0015 | 0.4041 |
| SAGE | 0.1247 | 0.0009 | 0.4028 |
| SAGE (sector) | 0.1251 | 0.0011 | 0.4037 |
| GCN | 0.1252 | 0.0004 | 0.4014 |
| GAT | 0.1262 | 0.0012 | 0.4103 |
| MLP | 0.1271 | 0.0022 | 0.4350 |
| XGBoost | 0.1273 | 0.0002 | 0.4086 |
| GAT (sector) | 0.1274 | 0.0005 | 0.4108 |
| GAT (random) | 0.1309 | 0.0043 | 0.4227 |
| Ridge | 0.1346 | – | 0.4300 |
| HAR (pooled, 5/20/60-day) | 0.1394 | – | 0.4460 |
| Persistence (rv20) | 0.1929 | – | 0.5625 |

The MSE differences among the top nine models are of the same order as the seed standard deviations.

### Paired tests

Each comparison takes the mean per-date difference A − B and tests it with a Newey–West t-statistic
(6 lags). For returns the difference is in rank IC (positive favours A); for volatility it is in loss
(negative favours A). Holm-adjusted p-values correct for all 47 comparisons. A selection is shown
below; the full list is in [`results/paired_tests.csv`](results/paired_tests.csv).

| Task | Comparison | Difference | NW t | p | p (Holm) |
|---|---|---|---|---|---|
| returns | SAGE − MLP | −0.0006 | −0.18 | 0.858 | 1.000 |
| returns | GraphTransformer − MLP | −0.0003 | −0.08 | 0.933 | 1.000 |
| returns | SAGE − SAGE (random) | −0.0035 | −1.14 | 0.256 | 1.000 |
| returns | GAT − GAT (sector) | −0.0057 | −1.44 | 0.149 | 1.000 |
| returns | SAGE − XGBoost | −0.0044 | −0.95 | 0.340 | 1.000 |
| volatility (MSE) | GraphTransformer − MLP | −0.0033 | −1.49 | 0.137 | 1.000 |
| volatility (MSE) | MLP+nbr − MLP | −0.0031 | −1.97 | 0.048 | 1.000 |
| volatility (MSE) | SAGE − SAGE (random) | 0.0001 | 0.11 | 0.909 | 1.000 |
| volatility (MSE) | GAT − GAT (random) | −0.0047 | −3.16 | 0.002 | 0.086 |
| volatility (MSE) | GraphTransformer − XGBoost | −0.0036 | −2.46 | 0.014 | 0.560 |
| volatility (MSE) | SAGE − HAR | −0.0147 | −6.02 | < 0.001 | < 0.025 |
| volatility (MSE) | XGBoost − HAR | −0.0120 | −6.66 | < 0.001 | < 0.025 |

The notebook prints p-values to three decimals. Holm values were computed from those printed
p-values, using 0.0005 as an upper bound where the printed value is 0.000, so "< 0.025" is a
conservative bound.

<p align="center">
  <img src="figures/returns.png" width="95%"><br>
  <img src="figures/volatility.png" width="95%">
</p>

## Data

| | |
|---|---|
| Universe | Current S&P 500 constituents (Wikipedia list, GICS sectors) with prices on ≥ 99% of trading days, 2005–2025: **381 of 503 stocks** |
| Prices | Daily adjusted close and volume from Yahoo Finance (`yfinance`), 2005-01-03 to 2025-12-30 (5,282 trading days) |
| Samples | 1,038 weekly dates (last trading day of each week), 2006-01-13 to 2025-11-28 |
| Sectors | Industrials 60, Financials 58, IT 52, Health Care 49, Consumer Discretionary 35, Consumer Staples 28, Real Estate 28, Utilities 27, Materials 19, Energy 15, Communication Services 10 |

Three tickers (FDXF, HONA, VYLR) returned no data. They are recent listings, which the coverage
filter would have excluded anyway.

## Method

### Features

There are 13 features, computed from data up to each weekly date:

| Group | Features |
|---|---|
| Past returns | over 1, 5, 20 and 60 days |
| Momentum | 12-1 momentum |
| Volatility | realised volatility over 5, 20 and 60 days |
| Extreme moves | largest daily return over 20 days |
| Market exposure | 60-day beta and idiosyncratic volatility against the equal-weighted market |
| Liquidity | 20-day dollar volume; ratio of 5-day to 60-day volume |

- For the returns task, features are ranked across stocks on each date.
- For the volatility task, they are standardised with training-window statistics.

### Targets

| Task | Target | Training target |
|---|---|---|
| Returns | log return over the next 5 trading days | its cross-sectional rank |
| Volatility | log annualised realised volatility over the next 20 trading days | the value itself |

### Graphs

Graphs are rebuilt monthly. Edges are undirected and unweighted.

| Graph | Edges | Average edge count |
|---|---|---|
| corr | Each stock linked to its 10 most correlated stocks, using the past 252 days of daily returns | 3,162 |
| sector | All stocks in the same GICS sector linked | 7,948 |
| random | Each stock linked to 10 random stocks, redrawn every month (a control with similar degree and no information) | 3,759 |

### Models

All neural models share the same structure:
- a 64-dimensional encoder;
- 2 layers with residual connections, LayerNorm and dropout 0.1;
- a 2-layer head.

They differ only in the layer type:

| Model | Layer |
|---|---|
| MLP | linear (no message passing) |
| MLP+nbr | linear, with each stock's input extended by the mean features of its corr neighbours |
| GCN | GCN convolution |
| SAGE | GraphSAGE, mean aggregation |
| GAT | graph attention, 4 heads |
| GraphTransformer | graph transformer convolution, 4 heads |

Baselines:
- **Ridge**, with its penalty chosen on the validation set.
- **XGBoost**: depth 4, learning rate 0.05, early stopping.
- **Reversal and momentum** rules (returns task).
- **Persistence and a pooled HAR-type regression** on 5/20/60-day realised volatility (volatility task).

### Protocol

- **Walk-forward test blocks:** 2014–16, 2017–19, 2020–22 and 2023–25. Each block uses an expanding
  training window and the preceding year for validation and early stopping.
- **Purging:** samples whose target window crosses into the next period are removed.
- **Training:** Adam (learning rate 10⁻³), batches of 8 weekly dates, early stopping with patience 10.
- **Seeds:** 3 per model; predictions are averaged over seeds.
- **Sanity checks** (all passed):
  - perturbing future prices leaves past features and graphs unchanged;
  - training targets end before validation, and validation targets end before test;
  - the GNNs are permutation equivariant.

## Reproducing

1. Open `StockGraphs.ipynb` in Google Colab and select a GPU runtime (the results here used one).
2. Run all cells.

Prices and every model's predictions are cached in Google Drive (`MyDrive/StockGraphs/`), so an
interrupted run resumes where it stopped. The full run took about 47 minutes of training.
`stockgraphs.py` is the same code as a plain script.

Yahoo Finance data can be revised over time and constituent lists change, so a rerun may differ
slightly from these numbers.

## Repository layout

```
StockGraphs.ipynb      Colab notebook with outputs (the run reported here)
stockgraphs.py         same code as a script
results/               data summary, main tables, paired tests (CSV with Holm-adjusted p-values)
figures/               returns and volatility figures
```

## Limitations

- **Survivorship bias.** The universe contains today's S&P 500 members with a full price history.
  This inflates absolute portfolio returns. It applies to all models equally, so the comparisons
  between models remain valid.
- **No hyperparameter tuning beyond early stopping** for the neural models and XGBoost, while Ridge
  has its penalty tuned. A small tuning study for the GNNs would strengthen the negative result for
  returns.
- **HAR baseline.** The HAR model is pooled across stocks without stock-specific intercepts, so it is
  weaker than per-stock HAR models.
- **QLIKE** is computed from log-volatility forecasts without a bias correction; MSE of log
  volatility is the primary volatility metric.
- **One market and one universe.** Other markets, smaller stocks or intraday data may behave
  differently.

## License

MIT
