# %% [markdown]
# # Do Stock Networks Help? A Leakage-Free Evaluation of Graph Neural Networks for Cross-Sectional Return and Volatility Prediction
#
# **Question.** Graph neural networks (GNNs) over stock networks are often reported to improve
# return and volatility forecasts. Do they, once the evaluation is free of look-ahead bias and the
# GNNs are compared with strong non-graph baselines and with *control graphs*?
#
# **Design.**
# * **Tasks.** (R) next-week cross-sectional return ranking; (V) next-month realised volatility.
# * **Graphs.** Rebuilt monthly from past data only: correlation k-nearest-neighbour graph, sector
#   graph, and a random graph with the same degree (control: does structure matter, or only
#   the extra capacity?).
# * **Models.** Ridge, XGBoost, MLP, MLP with neighbour-averaged features, GCN, GraphSAGE, GAT and
#   a graph transformer; simple factor baselines (reversal, momentum) and HAR-type and persistence
#   baselines for volatility.
# * **Protocol.** Walk-forward evaluation with expanding training windows, a validation year, and
#   purging of samples whose target window overlaps the next period. Results are tested with
#   Newey–West t-statistics on per-date differences.
#
# | Section | Content |
# |---|---|
# | 0 | Configuration |
# | 1 | Universe and price data |
# | 2 | Features and targets |
# | 3 | Stock graphs |
# | 4 | Walk-forward folds |
# | 5 | Models |
# | 6 | Training |
# | 7 | Evaluation and statistical tests |
# | 8 | Sanity checks |
# | 9 | Experiments |
# | 10 | Results |
#
# **Running in Colab:** select a GPU runtime and run all cells. Prices and every trained model's
# predictions are stored in Google Drive; rerunning the notebook skips completed runs.

# %% [markdown]
# ## 0. Configuration

# %%
import importlib.util
import subprocess
import sys

_missing = [p for p, m in [("yfinance", "yfinance"), ("torch_geometric", "torch_geometric"),
                           ("xgboost", "xgboost"), ("lxml", "lxml")] if importlib.util.find_spec(m) is None]
if _missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_missing], check=True)

# %%
import copy
import io
import os
import time
import warnings

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    get_ipython()  # noqa: F821
except NameError:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch_geometric
import xgboost as xgb
from scipy.stats import norm, rankdata
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATConv, GCNConv, SAGEConv, TransformerConv
from torch_geometric.utils import to_undirected

warnings.filterwarnings("ignore", category=FutureWarning)
IN_COLAB = "google.colab" in sys.modules
DEV = "cuda" if torch.cuda.is_available() else "cpu"

CFG = dict(
    VERSION="v1",                    # tag of the stored predictions; changing it starts new runs
    START="2005-01-01", END="2025-12-31",
    MIN_COVERAGE=0.99,               # a stock needs prices on 99% of trading days of the full period
    TASKS=["returns", "volatility"],
    HORIZON={"returns": 5, "volatility": 20},   # target window in trading days
    TEST_START=2014, TEST_END=2025, FOLD_YEARS=3,  # test blocks 2014-16, 2017-19, 2020-22, 2023-25
    VAL_YEARS=1,
    SEEDS=[0, 1, 2],                 # neural networks and XGBoost; predictions are averaged over seeds
    # graphs
    CORR_WINDOW=252,                 # trading days of past returns for the correlation graph
    K_NEIGHBOURS=10,
    # neural networks (same for all)
    HIDDEN=64, LAYERS=2, HEADS=4, DROPOUT=0.1,
    LR=1e-3, WEIGHT_DECAY=1e-5, DATES_PER_BATCH=8, MAX_EPOCHS=100, PATIENCE=10,
    # baselines
    RIDGE_ALPHAS=[0.1, 1.0, 10.0, 100.0, 1000.0],
    XGB_ROUNDS=2000, XGB_EARLY_STOP=100,
    # evaluation
    DECILE=0.1, COST_BPS=10.0,       # long-short portfolio: top/bottom 10%; 10 bp per unit traded
    NW_LAGS=6,                       # Newey-West lags for per-date (weekly) series
)

# (model, graph) pairs trained for every task, fold and seed
MODEL_SPECS = [("Ridge", None), ("XGBoost", None), ("MLP", None), ("MLP+nbr", "corr"),
               ("GCN", "corr"), ("SAGE", "corr"), ("GAT", "corr"), ("GraphTransformer", "corr"),
               ("SAGE", "sector"), ("SAGE", "random"), ("GAT", "sector"), ("GAT", "random")]
DETERMINISTIC = {"Ridge"}            # trained once (seed 0)

USE_DRIVE = IN_COLAB
ROOT = "/content/drive/MyDrive/StockGraphs" if USE_DRIVE else "stockgraphs_work"
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
DATA_DIR, RES_DIR, FIG_DIR = (os.path.join(ROOT, d) for d in ("data", "results", "figures"))
PRED_DIR = os.path.join(RES_DIR, f"predictions_{CFG['VERSION']}")
for _d in (DATA_DIR, RES_DIR, FIG_DIR, PRED_DIR):
    os.makedirs(_d, exist_ok=True)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


print(f"device: {DEV} | torch {torch.__version__} | torch_geometric {torch_geometric.__version__} | "
      f"xgboost {xgb.__version__}")
print(f"storage: {ROOT}")

# %% [markdown]
# ## 1. Universe and price data
#
# * **Universe.** Current S&P 500 constituents (Wikipedia list, with GICS sectors) that have prices
#   on at least 99% of trading days from 2005 to 2025. Small gaps are forward-filled.
# * **Prices.** Daily split- and dividend-adjusted closes and volumes from Yahoo Finance (`yfinance`).
#
# *Survivorship bias.* Selecting today's constituents with a full history keeps only firms that
# survived and grew. This inflates absolute returns and the profitability of any long-only
# strategy. It affects all models in the same way, so the comparisons between models remain
# meaningful, but absolute portfolio numbers should not be read as achievable performance.

# %%
WIKI_SP500 = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def load_universe():
    path = os.path.join(DATA_DIR, "sp500_constituents.csv")
    if not os.path.exists(path):
        import requests
        html = requests.get(WIKI_SP500, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
        table = pd.read_html(io.StringIO(html))[0]
        table = table.rename(columns={"Symbol": "ticker", "GICS Sector": "sector"})[["ticker", "sector"]]
        table["ticker"] = table["ticker"].str.replace(".", "-", regex=False)   # Yahoo uses BRK-B
        table.to_csv(path, index=False)
    return pd.read_csv(path)


def download_prices(tickers):
    """Adjusted close and volume (trading days x tickers), cached in Drive."""
    path_c, path_v = (os.path.join(DATA_DIR, f"{k}.pkl") for k in ("close", "volume"))
    if os.path.exists(path_c) and os.path.exists(path_v):
        return pd.read_pickle(path_c), pd.read_pickle(path_v)
    import yfinance as yf
    closes, volumes = [], []
    for i in range(0, len(tickers), 100):
        df = yf.download(tickers[i:i + 100], start=CFG["START"], end=CFG["END"], auto_adjust=True,
                         progress=False, threads=True)
        closes.append(df["Close"]); volumes.append(df["Volume"])
    close, volume = pd.concat(closes, axis=1), pd.concat(volumes, axis=1)
    close.to_pickle(path_c); volume.to_pickle(path_v)
    return close, volume


def build_panel():
    uni = load_universe()
    close, volume = download_prices(uni["ticker"].tolist())
    close = close.dropna(how="all")
    coverage = close.notna().mean()
    keep = coverage[coverage >= CFG["MIN_COVERAGE"]].index
    keep = [t for t in uni["ticker"] if t in keep and t in volume.columns]
    close = close[keep].ffill().bfill()
    volume = volume[keep].reindex(close.index).fillna(0.0)
    sectors = uni.set_index("ticker").loc[keep, "sector"].to_numpy()
    return dict(dates=close.index, tickers=np.array(keep), sectors=sectors,
                close=close.to_numpy(np.float64), volume=volume.to_numpy(np.float64),
                n_listed=len(uni))

# %% [markdown]
# ## 2. Features and targets
#
# Features are computed at the close of the last trading day of each week (position *p* in the daily
# calendar) from data up to and including *p*. All returns are logarithmic.
#
# | Feature | Definition |
# |---|---|
# | r1, r5, r20, r60 | return over the past 1, 5, 20 and 60 trading days |
# | mom | return from *p*−252 to *p*−20 (12-1 momentum) |
# | rv5, rv20, rv60 | log annualised realised volatility over the past 5, 20 and 60 days |
# | maxret20 | largest daily return of the past 20 days |
# | beta60, idvol60 | beta and log idiosyncratic volatility against the equal-weighted market, 60 days |
# | dvol20 | log average dollar volume, 20 days |
# | vratio | log ratio of average volume over 5 and 60 days |
#
# Targets:
# * **Returns task:** return from *p* to *p*+5. Models are trained on its cross-sectional rank
#   (scaled to [−0.5, 0.5]); evaluation uses realised returns.
# * **Volatility task:** log annualised realised volatility over days *p*+1 … *p*+20.
#
# Normalisation: for the returns task each feature is rank-transformed across stocks on each date
# (only cross-sectional differences matter). For the volatility task the level matters, so features
# are standardised with the mean and standard deviation of the training window.

# %%
FEATURES = ["r1", "r5", "r20", "r60", "mom", "rv5", "rv20", "rv60", "maxret20", "beta60", "idvol60",
            "dvol20", "vratio"]


def window_sum(cs, p, k):
    """Sum over the k days ending at p, from cumulative sums cs (cs[0] = 0, cs[t+1] = sum up to t)."""
    return cs[p + 1] - cs[p + 1 - k]


def compute_features_targets(panel):
    logc = np.log(panel["close"])
    T, N = logc.shape
    dr = np.vstack([np.zeros((1, N)), np.diff(logc, axis=0)])          # daily log return, dr[0] = 0
    mkt = dr.mean(1)
    cum = lambda a: np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, 0)])
    cs_r2, cs_m, cs_m2, cs_rm, cs_r = cum(dr ** 2), cum(mkt), cum(mkt ** 2), cum(dr * mkt[:, None]), cum(dr)
    dollar = panel["close"] * panel["volume"]
    cs_dv, cs_v = cum(dollar), cum(panel["volume"])

    dates = panel["dates"]
    week = pd.Index(dates).isocalendar()
    week_key = week["year"].to_numpy() * 100 + week["week"].to_numpy()
    last_of_week = np.r_[week_key[1:] != week_key[:-1], True]
    h_max = max(CFG["HORIZON"].values())
    pos = np.where(last_of_week & (np.arange(T) >= 260) & (np.arange(T) + h_max <= T - 1))[0]

    X = np.zeros((len(pos), N, len(FEATURES)), dtype=np.float32)
    ann = np.sqrt(252.0)
    for i, p in enumerate(pos):
        rv = lambda k: np.log(np.sqrt(window_sum(cs_r2, p, k) / k) * ann + 1e-6)
        n = 60
        sm, smm, srm, sr = (window_sum(c, p, n) for c in (cs_m, cs_m2, cs_rm, cs_r))
        var_m = smm / n - (sm / n) ** 2
        beta = (srm / n - (sr / n) * (sm / n)) / (var_m + 1e-12)
        resid = dr[p - n + 1:p + 1] - beta[None, :] * mkt[p - n + 1:p + 1, None]
        X[i] = np.stack([
            dr[p], logc[p] - logc[p - 5], logc[p] - logc[p - 20], logc[p] - logc[p - 60],
            logc[p - 20] - logc[p - 252], rv(5), rv(20), rv(60), dr[p - 19:p + 1].max(0), beta,
            np.log(resid.std(0) * ann + 1e-6), np.log(window_sum(cs_dv, p, 20) / 20 + 1.0),
            np.log((window_sum(cs_v, p, 5) / 5 + 1.0) / (window_sum(cs_v, p, 60) / 60 + 1.0)),
        ], axis=1)

    h_r, h_v = CFG["HORIZON"]["returns"], CFG["HORIZON"]["volatility"]
    Y = {"returns": np.stack([logc[p + h_r] - logc[p] for p in pos]).astype(np.float32),
         "volatility": np.stack([np.log(np.sqrt((window_sum(cs_r2, p + h_v, h_v)) / h_v) * ann + 1e-6)
                                 for p in pos]).astype(np.float32)}
    return dict(pos=pos, dates=dates[pos], X=X, Y=Y, dr=dr, T=T, N=N)


def cross_sectional_rank(A):
    """Rank along the stock axis (axis 1), scaled to [-0.5, 0.5]."""
    r = rankdata(A, axis=1)
    return ((r - 1) / (A.shape[1] - 1) - 0.5).astype(np.float32)

# %% [markdown]
# ## 3. Stock graphs
#
# Graphs are rebuilt at the first weekly date of each month and used for all weekly dates of that
# month. Edges are undirected and unweighted.
#
# * **corr:** each stock is linked to the `K_NEIGHBOURS` stocks with the highest correlation of daily
#   returns over the past `CORR_WINDOW` trading days (up to and including the graph date).
# * **sector:** stocks in the same GICS sector are fully connected.
# * **random:** each stock is linked to `K_NEIGHBOURS` uniformly random stocks, redrawn each month;
#   the degree is comparable to the correlation graph but the links carry no information.

# %%
def build_graphs(panel, ft):
    dates = pd.Index(ft["dates"])
    month = dates.year * 12 + dates.month
    starts = np.r_[0, np.where(month[1:] != month[:-1])[0] + 1]
    graph_of_date = np.searchsorted(starts, np.arange(len(dates)), side="right") - 1
    N, k = ft["N"], CFG["K_NEIGHBOURS"]
    corr_g, random_g = [], []
    for gi, i in enumerate(starts):
        p = ft["pos"][i]
        R = ft["dr"][p - CFG["CORR_WINDOW"] + 1:p + 1]
        C = np.corrcoef(R.T)
        np.fill_diagonal(C, -np.inf)
        nbr = np.argsort(-C, axis=1)[:, :k]
        src = np.repeat(np.arange(N), k)
        corr_g.append(to_undirected(torch.tensor(np.stack([nbr.ravel(), src]), dtype=torch.long), num_nodes=N))
        rng = np.random.default_rng(10_000 + gi)
        rnd = np.stack([rng.choice(np.delete(np.arange(N), j), k, replace=False) for j in range(N)])
        random_g.append(to_undirected(torch.tensor(np.stack([rnd.ravel(), src]), dtype=torch.long), num_nodes=N))
    sec = panel["sectors"]
    same = (sec[:, None] == sec[None, :]) & ~np.eye(N, dtype=bool)
    sector_g = torch.tensor(np.stack(np.nonzero(same)), dtype=torch.long)
    return dict(graph_of_date=graph_of_date, corr=corr_g, random=random_g, sector=sector_g)


def edges_at(graphs, kind, date_index):
    if kind == "sector":
        return graphs["sector"]
    return graphs[kind][graphs["graph_of_date"][date_index]]

# %% [markdown]
# ## 4. Walk-forward folds
#
# Test periods are consecutive blocks of `FOLD_YEARS` years from 2014 to 2025. For each block:
# * **test:** weekly dates in the block;
# * **validation:** the `VAL_YEARS` years before the block (early stopping and hyperparameter choice);
# * **train:** all earlier dates (expanding window).
#
# **Purging.** A sample's target uses prices up to *p* + horizon. Training samples whose target
# window reaches into the validation period, and validation samples whose target reaches into the
# test period, are removed, so no target information crosses a boundary.

# %%
def make_folds(ft, task):
    h = CFG["HORIZON"][task]
    years = pd.Index(ft["dates"]).year.to_numpy()
    pos = ft["pos"]
    folds = []
    for y0 in range(CFG["TEST_START"], CFG["TEST_END"] + 1, CFG["FOLD_YEARS"]):
        y1 = min(y0 + CFG["FOLD_YEARS"] - 1, CFG["TEST_END"])
        test = np.where((years >= y0) & (years <= y1))[0]
        val_all = np.where((years >= y0 - CFG["VAL_YEARS"]) & (years < y0))[0]
        if len(test) == 0 or len(val_all) == 0:
            continue
        test_start, val_start = pos[test[0]], pos[val_all[0]]
        val = val_all[pos[val_all] + h < test_start]
        train = np.where(pos + h < val_start)[0]
        folds.append(dict(name=f"{y0}-{y1}", train=train, val=val, test=test))
    return folds

# %% [markdown]
# ## 5. Models
#
# All neural models share an encoder (linear map to `HIDDEN` dimensions), `LAYERS` layers with a
# residual connection, layer normalisation, ReLU and dropout, and a two-layer prediction head that
# outputs one number per stock. They differ only in the layer:
#
# | Model | Layer | Graph |
# |---|---|---|
# | MLP | linear (no message passing) | none |
# | MLP+nbr | linear; input = own features and the mean features of correlation neighbours | corr (fixed aggregation) |
# | GCN | `GCNConv` (Kipf & Welling, 2017) | corr |
# | SAGE | `SAGEConv`, mean aggregation (Hamilton et al., 2017) | corr, sector, random |
# | GAT | `GATConv`, 4 heads (Veličković et al., 2018) | corr, sector, random |
# | GraphTransformer | `TransformerConv`, 4 heads (Shi et al., 2021) | corr |
#
# Non-neural baselines, trained on the same features:
# * **Ridge:** linear regression with an L2 penalty chosen on validation.
# * **XGBoost:** gradient-boosted trees (depth 4, learning rate 0.05, subsample 0.8), early stopping
#   on validation.
# * Returns task, no training: **reversal** (−r5) and **momentum** (mom).
# * Volatility task: **persistence** (rv20 as the forecast) and **HAR-type** pooled OLS of the target
#   on rv5, rv20 and rv60 (Corsi, 2009, with 5/20/60-day components).

# %%
class NodeModel(nn.Module):
    def __init__(self, kind, in_dim):
        super().__init__()
        H, heads = CFG["HIDDEN"], CFG["HEADS"]
        self.kind = kind
        self.encoder = nn.Linear(in_dim, H)
        self.layers, self.norms = nn.ModuleList(), nn.ModuleList()
        for _ in range(CFG["LAYERS"]):
            if kind in ("MLP", "MLP+nbr"):
                layer = nn.Linear(H, H)
            elif kind == "GCN":
                layer = GCNConv(H, H)
            elif kind == "SAGE":
                layer = SAGEConv(H, H, aggr="mean")
            elif kind == "GAT":
                layer = GATConv(H, H // heads, heads=heads)
            elif kind == "GraphTransformer":
                layer = TransformerConv(H, H // heads, heads=heads, beta=True)
            else:
                raise ValueError(kind)
            self.layers.append(layer)
            self.norms.append(nn.LayerNorm(H))
        self.head = nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Linear(H, 1))

    def forward(self, x, edge_index):
        h = self.encoder(x)
        for layer, norm_ in zip(self.layers, self.norms):
            m = layer(h) if self.kind in ("MLP", "MLP+nbr") else layer(h, edge_index)
            h = h + F.dropout(F.relu(norm_(m)), CFG["DROPOUT"], self.training)
        return self.head(h).view(-1)


def neighbour_mean(x, edge_index):
    """Mean of neighbours' features (zeros for isolated nodes)."""
    out = torch.zeros_like(x)
    deg = torch.zeros(x.shape[0], 1)
    out.index_add_(0, edge_index[1], x[edge_index[0]])
    deg.index_add_(0, edge_index[1], torch.ones(edge_index.shape[1], 1))
    return out / deg.clamp(min=1.0)

# %% [markdown]
# ## 6. Training
#
# * Each weekly date is one graph whose nodes are the stocks. A batch holds `DATES_PER_BATCH` dates.
# * Loss: mean squared error on the training target (rank target for returns; standardised log
#   realised volatility for volatility).
# * Adam (learning rate 10⁻³, weight decay 10⁻⁵), at most 100 epochs. Training stops when the
#   validation score has not improved for 10 epochs and the best weights are restored. Validation
#   score: mean rank IC (returns) or negative MSE (volatility).

# %%
def prepare_inputs(ft, task, fold):
    """Normalised features and training targets for all dates (normalisation fitted on train)."""
    X, Y = ft["X"], ft["Y"][task]
    if task == "returns":
        Xn = np.stack([cross_sectional_rank(X[:, :, j]) for j in range(X.shape[2])], axis=2)
        Yt = cross_sectional_rank(Y)
        y_mu, y_sd = 0.0, 1.0
    else:
        tr = X[fold["train"]].reshape(-1, X.shape[2])
        mu, sd = tr.mean(0), tr.std(0) + 1e-8
        Xn = np.clip((X - mu) / sd, -5, 5).astype(np.float32)
        y_mu, y_sd = float(Y[fold["train"]].mean()), float(Y[fold["train"]].std() + 1e-8)
        Yt = ((Y - y_mu) / y_sd).astype(np.float32)
    return Xn, Yt, (y_mu, y_sd)


def date_score(task, pred, y_raw):
    """Per-date validation score: rank IC (returns) or negative MSE (volatility)."""
    if task == "returns":
        return np.mean([np.corrcoef(rankdata(p), rankdata(y))[0, 1] for p, y in zip(pred, y_raw)])
    return -float(np.mean((pred - y_raw) ** 2))


def train_neural(kind, graph, ft, graphs, task, fold, seed):
    Xn, Yt, (y_mu, y_sd) = prepare_inputs(ft, task, fold)
    Xn_t, Yt_t = torch.tensor(Xn), torch.tensor(Yt)

    def make_data(i):
        ei = edges_at(graphs, graph, i) if graph else torch.zeros((2, 0), dtype=torch.long)
        x = Xn_t[i]
        if kind == "MLP+nbr":
            x = torch.cat([x, neighbour_mean(x, ei)], dim=1)
        return Data(x=x, edge_index=ei, y=Yt_t[i])

    data = {i: make_data(i) for i in np.concatenate([fold["train"], fold["val"], fold["test"]])}
    set_seed(seed)
    model = NodeModel(kind, data[fold["train"][0]].x.shape[1]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["LR"], weight_decay=CFG["WEIGHT_DECAY"])
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def predict(idx):
        model.eval()
        out = []
        for k in range(0, len(idx), 32):
            b = Batch.from_data_list([data[i] for i in idx[k:k + 32]]).to(DEV)
            out.append(model(b.x, b.edge_index).view(-1, ft["N"]).cpu().numpy())
        return np.concatenate(out) * y_sd + y_mu

    best, best_state, wait = -np.inf, None, 0
    y_val = ft["Y"][task][fold["val"]]
    for epoch in range(CFG["MAX_EPOCHS"]):
        model.train()
        order = rng.permutation(fold["train"])
        for k in range(0, len(order), CFG["DATES_PER_BATCH"]):
            b = Batch.from_data_list([data[i] for i in order[k:k + CFG["DATES_PER_BATCH"]]]).to(DEV)
            loss = F.mse_loss(model(b.x, b.edge_index), b.y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        score = date_score(task, predict(fold["val"]), y_val)
        if score > best:
            best, best_state, wait = score, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= CFG["PATIENCE"]:
                break
    model.load_state_dict(best_state)
    return predict(fold["test"]), dict(epochs=epoch + 1, val_score=float(best))


def train_tabular(kind, ft, task, fold, seed):
    Xn, Yt, (y_mu, y_sd) = prepare_inputs(ft, task, fold)
    F_ = Xn.shape[2]
    flat = lambda idx: (Xn[idx].reshape(-1, F_), Yt[idx].reshape(-1))
    Xtr, ytr = flat(fold["train"])
    Xva, yva = flat(fold["val"])
    Xte = Xn[fold["test"]].reshape(-1, F_)
    y_val = ft["Y"][task][fold["val"]]
    shape = (len(fold["val"]), ft["N"])
    if kind == "Ridge":
        A = np.c_[np.ones(len(Xtr)), Xtr]
        best = None
        for alpha in CFG["RIDGE_ALPHAS"]:
            reg = alpha * np.eye(A.shape[1]); reg[0, 0] = 0.0
            w = np.linalg.solve(A.T @ A + reg, A.T @ ytr)
            score = date_score(task, (np.c_[np.ones(len(Xva)), Xva] @ w).reshape(shape) * y_sd + y_mu, y_val)
            if best is None or score > best[0]:
                best = (score, alpha, w)
        pred = np.c_[np.ones(len(Xte)), Xte] @ best[2]
        info = dict(alpha=best[1], val_score=float(best[0]))
    else:
        model = xgb.XGBRegressor(n_estimators=CFG["XGB_ROUNDS"], learning_rate=0.05, max_depth=4,
                                 subsample=0.8, colsample_bytree=0.8, tree_method="hist", device=DEV,
                                 random_state=seed, early_stopping_rounds=CFG["XGB_EARLY_STOP"])
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        pred = model.predict(Xte)
        info = dict(rounds=int(model.best_iteration) + 1)
    return pred.reshape(len(fold["test"]), ft["N"]) * y_sd + y_mu, info


def rule_baselines(ft, task, fold):
    """Baselines without training: test predictions by name."""
    X = ft["X"][fold["test"]]
    j = FEATURES.index
    if task == "returns":
        return {"Reversal": -X[:, :, j("r5")], "Momentum": X[:, :, j("mom")]}
    tr = fold["train"]
    A = np.c_[np.ones(len(tr) * ft["N"]), ft["X"][tr][:, :, [j("rv5"), j("rv20"), j("rv60")]].reshape(-1, 3)]
    w = np.linalg.lstsq(A, ft["Y"]["volatility"][tr].reshape(-1), rcond=None)[0]
    har = np.c_[np.ones(X.shape[0] * X.shape[1]), X[:, :, [j("rv5"), j("rv20"), j("rv60")]].reshape(-1, 3)] @ w
    return {"Persistence": X[:, :, j("rv20")], "HAR": har.reshape(X.shape[0], X.shape[1])}

# %% [markdown]
# ## 7. Evaluation and statistical tests
#
# All metrics are computed on the concatenated test periods 2014–2025 (one value per weekly date,
# then averaged). For neural models and XGBoost, the predictions of the seeds are averaged first.
#
# **Returns task.**
# * *Rank IC:* Spearman correlation between predictions and realised returns across stocks, per date.
#   Reported: mean IC, annualised information ratio (mean / s.d. × √52), Newey–West t-statistic.
# * *Long–short portfolio:* each week, equal-weighted long the top 10% and short the bottom 10% of
#   predictions, held for one week. Reported: annualised mean return, volatility and Sharpe ratio,
#   before and after costs of 10 bp per unit traded; weekly turnover.
#
# **Volatility task.** MSE of log realised volatility and QLIKE loss on variances,
# QLIKE = σ²/σ̂² − log(σ²/σ̂²) − 1, per date.
#
# **Paired tests.** For two models, the per-date difference (in IC or in loss) is averaged and tested
# with a Newey–West t-statistic (`NW_LAGS` weekly lags), which accounts for autocorrelation, including
# that created by the overlapping 20-day volatility targets.

# %%
def newey_west_t(x, lags=None):
    """Mean of x, its Newey–West t-statistic and two-sided p-value."""
    lags = CFG["NW_LAGS"] if lags is None else lags
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n, mu = len(x), x.mean()
    e = x - mu
    lrv = e @ e / n
    for l in range(1, lags + 1):
        lrv += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    t = mu / np.sqrt(lrv / n) if lrv > 0 else np.nan
    return float(mu), float(t), float(2 * (1 - norm.cdf(abs(t))))


def per_date_ic(pred, ret):
    return np.array([np.corrcoef(rankdata(p), rankdata(r))[0, 1] for p, r in zip(pred, ret)])


def long_short(pred, ret):
    """Weekly gross return of the decile long–short portfolio and its turnover."""
    n = pred.shape[1]
    q = max(1, int(round(CFG["DECILE"] * n)))
    simple = np.expm1(ret)
    gross, turnover, prev = [], [], None
    for p, r in zip(pred, simple):
        order = np.argsort(p)
        short, long_ = set(order[:q]), set(order[-q:])
        gross.append(r[list(long_)].mean() - r[list(short)].mean())
        if prev is not None:
            turnover.append((len(long_ - prev[0]) + len(short - prev[1])) / (2 * q))
        prev = (long_, short)
    gross = np.array(gross)
    turnover = np.r_[1.0, turnover]
    net = gross - 4 * turnover * CFG["COST_BPS"] * 1e-4   # each leg trades 2 x turnover of its weight
    return gross, net, turnover


def return_metrics(pred, ret):
    ic = per_date_ic(pred, ret)
    gross, net, to = long_short(pred, ret)
    ann = lambda s: (s.mean() * 52, s.std() * np.sqrt(52), s.mean() / s.std() * np.sqrt(52))
    g, n_ = ann(gross), ann(net)
    return dict(ic_mean=float(ic.mean()), ic_ir=float(ic.mean() / ic.std() * np.sqrt(52)),
                ic_t=newey_west_t(ic)[1], ls_ret=g[0], ls_vol=g[1], ls_sharpe=g[2],
                ls_sharpe_net=n_[2], turnover=float(to[1:].mean())), dict(ic=ic, gross=gross, net=net)


def vol_losses(pred, y):
    mse = ((pred - y) ** 2).mean(1)
    ratio = np.exp(2 * y) / np.exp(2 * pred)
    qlike = (ratio - np.log(ratio) - 1).mean(1)
    return mse, qlike


def vol_metrics(pred, y):
    mse, qlike = vol_losses(pred, y)
    return dict(mse=float(mse.mean()), qlike=float(qlike.mean())), dict(mse=mse, qlike=qlike)

# %% [markdown]
# ## 8. Sanity checks
#
# 1. **No look-ahead in features and graphs:** changing prices after a cut-off date leaves every
#    feature and graph dated on or before the cut-off unchanged.
# 2. **Purging:** for every fold and task, all training targets end before the validation period and
#    all validation targets end before the test period.
# 3. **Graph models are permutation equivariant:** reordering the stocks reorders the predictions.

# %%
def sanity_checks(panel, ft, graphs):
    # 1. look-ahead
    cut = ft["pos"][len(ft["pos"]) // 2]
    perturbed = dict(panel)
    perturbed["close"] = panel["close"].copy()
    perturbed["close"][cut + 1:] *= np.exp(np.random.default_rng(0).normal(0, 0.05, perturbed["close"][cut + 1:].shape))
    ft2 = compute_features_targets(perturbed)
    upto = np.where(ft["pos"] <= cut)[0]
    assert np.allclose(ft["X"][upto], ft2["X"][upto]), "features use future prices"
    g2 = build_graphs(perturbed, ft2)
    for i in upto[::4]:
        assert torch.equal(edges_at(graphs, "corr", i), edges_at(g2, "corr", i)), "graph uses future prices"
    # 2. purging
    for task in CFG["TASKS"]:
        h = CFG["HORIZON"][task]
        for f in make_folds(ft, task):
            p = ft["pos"]
            assert p[f["train"]].max() + h < p[f["val"]].min(), f"train/val overlap {task} {f['name']}"
            assert p[f["val"]].max() + h < p[f["test"]].min(), f"val/test overlap {task} {f['name']}"
    # 3. permutation equivariance
    N = 30
    x = torch.randn(N, len(FEATURES))
    ei = to_undirected(torch.randint(0, N, (2, 90)), num_nodes=N)
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(0))
    inv = torch.empty_like(perm); inv[perm] = torch.arange(N)
    for kind in ["GCN", "SAGE", "GAT", "GraphTransformer"]:
        torch.manual_seed(0)
        m = NodeModel(kind, len(FEATURES)).eval()
        with torch.no_grad():
            assert torch.allclose(m(x, ei)[perm], m(x[perm], inv[ei]), atol=1e-5), kind
    print("sanity checks passed: no look-ahead in features or graphs, purged folds, equivariant GNNs")

# %% [markdown]
# ## 9. Experiments
#
# ### 9.1 Data

# %%
PANEL = build_panel()
FT = compute_features_targets(PANEL)
GRAPHS = build_graphs(PANEL, FT)

corr_edges = np.mean([g.shape[1] / 2 for g in GRAPHS["corr"]])
print(f"universe: {len(PANEL['tickers'])} of {PANEL['n_listed']} listed stocks with full history | "
      f"{len(PANEL['dates'])} trading days {PANEL['dates'][0].date()} to {PANEL['dates'][-1].date()}")
print(f"weekly samples: {len(FT['pos'])} dates ({FT['dates'][0].date()} to {FT['dates'][-1].date()}) | "
      f"monthly graphs: {len(GRAPHS['corr'])}")
print(f"average undirected edges: corr {corr_edges:.0f}, random {np.mean([g.shape[1] / 2 for g in GRAPHS['random']]):.0f}, "
      f"sector {GRAPHS['sector'].shape[1] / 2:.0f}")
print(pd.Series(PANEL["sectors"]).value_counts().to_string())

# %%
sanity_checks(PANEL, FT, GRAPHS)

# %% [markdown]
# ### 9.2 Training
#
# Every (task, fold, model, graph, seed) is trained once; its test predictions are saved to
# `results/predictions_<VERSION>/`.

# %%
def pred_path(task, fold, model, graph, seed):
    return os.path.join(PRED_DIR, f"{task}__{fold}__{model}__{graph or 'none'}__{seed}.npy")


t0 = time.time()
for task in CFG["TASKS"]:
    folds = make_folds(FT, task)
    for fold in folds:
        for model, graph in MODEL_SPECS:
            for seed in ([0] if model in DETERMINISTIC else CFG["SEEDS"]):
                path = pred_path(task, fold["name"], model, graph, seed)
                if os.path.exists(path):
                    continue
                if model in ("Ridge", "XGBoost"):
                    pred, _ = train_tabular(model, FT, task, fold, seed)
                else:
                    pred, _ = train_neural(model, graph, FT, GRAPHS, task, fold, seed)
                np.save(path, pred.astype(np.float32))
        print(f"[{task}] fold {fold['name']} done ({(time.time() - t0) / 60:.1f} min)")

# %% [markdown]
# ## 10. Results
#
# ### 10.1 Main tables

# %%
def model_label(model, graph):
    """Corr-graph models keep their plain name; control graphs are named in brackets."""
    return model if graph in (None, "corr") else f"{model} ({graph})"


def assemble(task):
    """Seed-averaged test predictions for every model, concatenated over folds."""
    folds = make_folds(FT, task)
    test_idx = np.concatenate([f["test"] for f in folds])
    preds = {}
    for model, graph in MODEL_SPECS:
        parts, seed_parts = [], []
        for f in folds:
            seeds = [0] if model in DETERMINISTIC else CFG["SEEDS"]
            arr = np.stack([np.load(pred_path(task, f["name"], model, graph, s)) for s in seeds])
            parts.append(arr.mean(0)); seed_parts.append(arr)
        preds[model_label(model, graph)] = (np.concatenate(parts), np.concatenate(seed_parts, axis=1))
    rules = [rule_baselines(FT, task, f) for f in folds]
    for name in rules[0]:
        p = np.concatenate([r[name] for r in rules])
        preds[name] = (p, p[None])
    return test_idx, preds


RESULTS = {}
for task in CFG["TASKS"]:
    test_idx, preds = assemble(task)
    y = FT["Y"][task][test_idx]
    rows, series = [], {}
    for name, (p, per_seed) in preds.items():
        if task == "returns":
            m, s = return_metrics(p, y)
            seed_ic = [per_date_ic(ps, y).mean() for ps in per_seed]
            m["ic_seed_sd"] = float(np.std(seed_ic)) if len(seed_ic) > 1 else np.nan
        else:
            m, s = vol_metrics(p, y)
            seed_mse = [vol_losses(ps, y)[0].mean() for ps in per_seed]
            m["mse_seed_sd"] = float(np.std(seed_mse)) if len(seed_mse) > 1 else np.nan
        rows.append(dict(model=name, **m)); series[name] = s
    table = pd.DataFrame(rows).set_index("model")
    RESULTS[task] = dict(table=table, series=series, dates=FT["dates"][test_idx], y=y)
    table.round(4).to_csv(os.path.join(RES_DIR, f"main_{task}_{CFG['VERSION']}.csv"))

pd.set_option("display.width", 200)
print(f"Returns task, test {CFG['TEST_START']}-{CFG['TEST_END']} ({len(RESULTS['returns']['dates'])} weeks)")
print(RESULTS["returns"]["table"][["ic_mean", "ic_seed_sd", "ic_ir", "ic_t", "ls_ret", "ls_vol", "ls_sharpe",
                                   "ls_sharpe_net", "turnover"]].round(3).to_string())
print(f"\nVolatility task, test {CFG['TEST_START']}-{CFG['TEST_END']} ({len(RESULTS['volatility']['dates'])} weeks)")
print(RESULTS["volatility"]["table"][["mse", "mse_seed_sd", "qlike"]].round(4).to_string())

# %% [markdown]
# ### 10.2 Paired comparisons
#
# Mean per-date difference A − B with its Newey–West t-statistic and p-value. For the returns task the
# difference is in rank IC (positive favours A); for the volatility task it is in MSE and QLIKE
# (negative favours A).
#
# The comparisons answer three questions:
# * **Graph vs no graph:** each corr-graph GNN against the MLP, and MLP+nbr against the MLP.
# * **Structure vs capacity:** SAGE and GAT on the corr graph against the same models on the random
#   graph, and on the sector graph.
# * **Against strong baselines:** the GNNs against XGBoost (and against HAR for volatility).

# %%
PAIRS = ([(g, "MLP") for g in ["GCN", "SAGE", "GAT", "GraphTransformer", "MLP+nbr"]]
         + [("SAGE", "SAGE (random)"), ("GAT", "GAT (random)"), ("SAGE", "SAGE (sector)"), ("GAT", "GAT (sector)")]
         + [(g, "XGBoost") for g in ["GCN", "SAGE", "GAT", "GraphTransformer"]])
PAIRS_VOL = PAIRS + [(g, "HAR") for g in ["MLP", "SAGE", "GAT", "XGBoost"]]

paired = []
for task in CFG["TASKS"]:
    S = RESULTS[task]["series"]
    for a, b in (PAIRS if task == "returns" else PAIRS_VOL):
        for metric in (["ic"] if task == "returns" else ["mse", "qlike"]):
            mu, t, pval = newey_west_t(S[a][metric] - S[b][metric])
            paired.append(dict(task=task, metric=metric, comparison=f"{a} − {b}", diff=mu, nw_t=t, p=pval))
PAIRED = pd.DataFrame(paired)
PAIRED.to_csv(os.path.join(RES_DIR, f"paired_{CFG['VERSION']}.csv"), index=False)
print(PAIRED.round({"diff": 4, "nw_t": 2, "p": 3}).to_string(index=False))

# %% [markdown]
# ### 10.3 Figures

# %%
ret = RESULTS["returns"]
show = ["MLP", "XGBoost", "SAGE", "GAT", "SAGE (random)", "Reversal"]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for name in show:
    axes[0].plot(ret["dates"], np.cumsum(ret["series"][name]["net"]), label=name, lw=1.2)
axes[0].set(title="Long–short decile portfolio, after costs", ylabel="cumulative weekly return")
axes[0].legend(fontsize=7)
years = pd.Index(ret["dates"]).year
ic_by_year = pd.DataFrame({n: pd.Series(ret["series"][n]["ic"]).groupby(years).mean() for n in show[:5]})
ic_by_year.plot(kind="bar", ax=axes[1], width=0.8)
axes[1].axhline(0, color="black", lw=0.6)
axes[1].set(title="Mean rank IC by year", xlabel="", ylabel="rank IC")
axes[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, f"returns_{CFG['VERSION']}.png"), dpi=150, bbox_inches="tight")
plt.show()

# %%
vol = RESULTS["volatility"]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
tab = vol["table"].sort_values("mse")
axes[0].barh(tab.index, tab["mse"], color="#2a78d6")
axes[0].set(title="Volatility: test MSE of log realised volatility", xlabel="MSE")
axes[0].invert_yaxis()
years = pd.Index(vol["dates"]).year
for name in ["HAR", "MLP", "XGBoost", "SAGE", "GAT"]:
    rel = pd.Series(vol["series"][name]["mse"] / vol["series"]["Persistence"]["mse"]).groupby(years).mean()
    axes[1].plot(rel.index, rel.values, marker="o", ms=3, label=name)
axes[1].axhline(1, color="black", lw=0.6)
axes[1].set(title="MSE relative to persistence, by year", ylabel="ratio")
axes[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, f"volatility_{CFG['VERSION']}.png"), dpi=150, bbox_inches="tight")
plt.show()
