"""Neural networks (PyTorch) for daily French electricity demand.

1. A single ReLU neuron trained by hand-coded gradient descent recovers the heating threshold.
2. MLP (128-64, dropout, Adam, early stopping on 2017), 5 seeds and their ensemble.
3. Extrapolation outside the training temperature range: trees vs ReLU network vs linear degree-days.
4. Two training protocols (A: train 2012-2016, B: train 2012-2017) for GAM, LightGBM and MLP.

Needs data/pred_gam_these.csv from R/gam_these.R. Run from the repository root:
    python experiments/03_neural_networks.py
"""
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.figsize": (10, 4), "axes.grid": True, "grid.alpha": .3})
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
torch.set_num_threads(4)

df = pd.read_parquet("data/france_daily.parquet")
df = df[df.Date < "2020-01-01"].reset_index(drop=True)
gam = pd.read_csv("data/pred_gam_these.csv", parse_dates=["Date"])
df = df.merge(gam[["Date", "pred_gam", "pred_gam_cv"]], on="Date", how="left")
tr = (df.Date < "2017-01-01").values                                  # train 2012-2016
va = ((df.Date >= "2017-01-01") & (df.Date < "2018-01-01")).values    # validation 2017 (early stopping)
te = (df.Date >= "2018-01-01").values                                 # test 2018-2019


def mape(y, p):
    return 100 * mean_absolute_percentage_error(y, p)


# ---------------------------------------------------------------- 1. one ReLU neuron, gradient descent by hand
o = df[tr & (df.weekend == 0) & (df.holiday == 0) & df.rupture.isin([0, 1, 10])]   # working days, no holidays
T, yg = o.tas.values, o.load.values / 1e3
Tm, Ts, ym, ys = T.mean(), T.std(), yg.mean(), yg.std()
t, yy = (T - Tm) / Ts, (yg - ym) / ys

rng = np.random.default_rng(1)
w1, b1, w2, b2 = -abs(rng.normal()), rng.normal(), abs(rng.normal()), rng.normal()
eta, hist = 0.05, []
for it in range(3001):
    z = w1 * t + b1; a = np.maximum(0, z); p = b2 + w2 * a
    e = p - yy
    g = 2 * e                                   # dL/dp for L = mean(e^2)
    gz = g * w2 * (z > 0)                       # chain rule through the ReLU
    w1, b1, w2, b2 = (w1 - eta * (gz * t).mean(), b1 - eta * gz.mean(),
                      w2 - eta * (g * a).mean(), b2 - eta * g.mean())
    if it % 10 == 0:
        hist.append((it, (e ** 2).mean(), Tm + Ts * (-b1 / w1)))
h = pd.DataFrame(hist, columns=["iteration", "loss", "threshold"])

fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].plot(h.iteration, h.loss); ax[0].set_yscale("log"); ax[0].set_title("Loss")
ax[1].plot(h.iteration, h.threshold); ax[1].axhline(14.9, color="C3", ls="--", label="thesis threshold 14.9 °C")
ax[1].set_ylim(5, 25); ax[1].set_title("Learned threshold T* = -b1/w1 (°C)"); ax[1].legend()
grid = np.linspace(T.min(), T.max(), 200)
ax[2].scatter(T, yg, s=3, alpha=.3)
ax[2].plot(grid, ym + ys * (b2 + w2 * np.maximum(0, w1 * (grid - Tm) / Ts + b1)), "C3", lw=2)
ax[2].set_xlabel("temperature (°C)"); ax[2].set_ylabel("GW"); ax[2].set_title("Fitted neuron")
plt.tight_layout(); plt.savefig(FIG / "single_neuron.png", dpi=120); plt.close()
print(f"single neuron: threshold {h.threshold.iloc[-1]:.1f} °C, heating slope {ys * w2 * w1 / Ts * 1e3:.0f} MW/°C")

# ---------------------------------------------------------------- 2. MLP
num = ["tas", "tasmin", "tasmax", "Tliss", "Tliss_11", "trend", "hdd", "cdd"]


def season(posan):
    return np.c_[np.sin(2 * np.pi * posan), np.cos(2 * np.pi * posan),
                 np.sin(4 * np.pi * posan), np.cos(4 * np.pi * posan)]


X = np.c_[df[num].values, season(df.posan), np.eye(7)[df.dow], np.eye(11)[df.rupture],
          df[["holiday", "near_holiday"]].values].astype("float32")
y = df.load.values.astype("float32")
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6           # scaling fitted on the training period only
Xn = (X - mu) / sd
ym_, ys_ = y[tr].mean(), y[tr].std()
yn = (y - ym_) / ys_


def mlp(n_in, hidden=(128, 64), dropout=0.2):
    layers, i = [], n_in
    for hdim in hidden:
        layers += [nn.Linear(i, hdim), nn.ReLU(), nn.Dropout(dropout)]
        i = hdim
    return nn.Sequential(*layers, nn.Linear(i, 1))


def train_mlp(seed, epochs=300, lr=1e-3, wd=1e-4, batch=64):
    torch.manual_seed(seed)
    net = mlp(X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    Xt, yt, Xv = torch.tensor(Xn[tr]), torch.tensor(yn[tr]), torch.tensor(Xn[va])
    curve, best = [], (np.inf, None, 0)
    for ep in range(epochs):
        net.train()
        for idx in torch.randperm(len(Xt)).split(batch):
            opt.zero_grad()
            loss = ((net(Xt[idx]).squeeze(1) - yt[idx]) ** 2).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p_tr = net(Xt).squeeze(1).numpy() * ys_ + ym_
            p_va = net(Xv).squeeze(1).numpy() * ys_ + ym_
        curve.append((mape(y[tr], p_tr), mape(y[va], p_va)))
        if curve[-1][1] < best[0]:
            best = (curve[-1][1], {k: v.clone() for k, v in net.state_dict().items()}, ep)
    net.load_state_dict(best[1]); net.eval()
    return net, np.array(curve), best[2]


def predict(net, mask):
    with torch.no_grad():
        return net(torch.tensor(Xn[mask])).squeeze(1).numpy() * ys_ + ym_


nets, rows, curve0 = [], [], None
for s in range(5):
    net, curve, ep = train_mlp(s)
    curve0 = curve if s == 0 else curve0
    nets.append(net)
    rows.append({"seed": s, "best epoch": ep, "MAPE val 2017": mape(y[va], predict(net, va)),
                 "MAPE test": mape(y[te], predict(net, te))})
seeds = pd.DataFrame(rows).round(2)
p_ens = np.mean([predict(n, te) for n in nets], axis=0)
print(seeds.to_string(), f"\nensemble of 5 MLPs: test MAPE {mape(y[te], p_ens):.2f} %")

plt.plot(curve0[:, 0], label="train 2012-2016"); plt.plot(curve0[:, 1], label="validation 2017")
plt.axvline(seeds.loc[0, "best epoch"], color="k", ls="--", label="early stopping")
plt.ylim(0.5, 5); plt.xlabel("epoch"); plt.ylabel("MAPE (%)"); plt.legend(); plt.title("MLP learning curves")
plt.tight_layout(); plt.savefig(FIG / "mlp_learning_curves.png", dpi=120); plt.close()

# ---------------------------------------------------------------- 3. extrapolation outside the training range
feat_lgb = ["tas", "tasmin", "tasmax", "Tliss", "Tliss_11", "dow", "holiday", "near_holiday", "posan", "trend", "rupture"]
P_lgb = dict(learning_rate=0.02, num_leaves=31, min_child_samples=10, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, verbose=-1)
gbm = lgb.LGBMRegressor(n_estimators=600, random_state=0, **P_lgb).fit(df.loc[tr, feat_lgb], y[tr])

day = df[df.Date == "2019-01-15"].iloc[[0]]
Tgrid = np.linspace(-15, 40, 111)
scen = pd.concat([day] * len(Tgrid), ignore_index=True)
scen["tas"] = scen["Tliss_11"] = Tgrid
scen["tasmin"], scen["tasmax"] = Tgrid - 4, Tgrid + 4
scen["hdd"], scen["cdd"] = np.clip(14.9 - Tgrid, 0, None), np.clip(Tgrid - 19, 0, None)
Xs = (np.c_[scen[num].values, season(scen.posan), np.eye(7)[scen.dow], np.eye(11)[scen.rupture],
            scen[["holiday", "near_holiday"]].values].astype("float32") - mu) / sd
with torch.no_grad():
    p_nn = np.mean([n(torch.tensor(Xs)).squeeze(1).numpy() for n in nets], 0) * ys_ + ym_
cal = lambda d: np.c_[d[["hdd", "cdd"]], np.eye(7)[d.dow], np.eye(11)[d.rupture]]
lin = LinearRegression().fit(cal(df[tr]), y[tr])

plt.axvspan(df.tas[tr].min(), df.tas[tr].max(), color="0.9", label="temperatures seen in training")
plt.plot(Tgrid, gbm.predict(scen[feat_lgb]) / 1e3, lw=2, label="LightGBM (trees)")
plt.plot(Tgrid, p_nn / 1e3, lw=2, label="neural network (ReLU)")
plt.plot(Tgrid, lin.predict(cal(scen)) / 1e3, lw=2, ls="--", label="linear in degree-days")
plt.xlabel("imposed temperature (°C)"); plt.ylabel("predicted demand (GW)"); plt.legend(fontsize=8)
plt.title("Extrapolation outside the training data"); plt.tight_layout()
plt.savefig(FIG / "extrapolation.png", dpi=120); plt.close()

# ---------------------------------------------------------------- 4. protocols A (train 2012-2016) and B (2012-2017)
tv = tr | va
lgbA, lgbB = [], []
for s in range(5):
    pr = lgb.LGBMRegressor(n_estimators=5000, random_state=s, **P_lgb).fit(
        df.loc[tr, feat_lgb], y[tr], eval_X=(df.loc[va, feat_lgb],), eval_y=(y[va],), eval_metric="mape",
        callbacks=[lgb.early_stopping(200, verbose=False)])
    lgbA.append(pr.predict(df.loc[te, feat_lgb], num_iteration=pr.best_iteration_))
    lgbB.append(lgb.LGBMRegressor(n_estimators=pr.best_iteration_, random_state=s, **P_lgb)
                .fit(df.loc[tv, feat_lgb], y[tv]).predict(df.loc[te, feat_lgb]))


def mlp_refit(seed, epochs):
    """Refit on 2012-2017 with the number of epochs found by early stopping in protocol A."""
    m_, s_ = X[tv].mean(0), X[tv].std(0) + 1e-6
    ym2, ys2 = y[tv].mean(), y[tv].std()
    Xb, yb = torch.tensor((X - m_) / s_), torch.tensor((y - ym2) / ys2)
    torch.manual_seed(seed)
    net = mlp(X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    idx_tv = torch.tensor(np.where(tv)[0])
    for _ in range(epochs):
        net.train()
        for idx in idx_tv[torch.randperm(len(idx_tv))].split(64):
            opt.zero_grad(); ((net(Xb[idx]).squeeze(1) - yb[idx]) ** 2).mean().backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net(Xb[te]).squeeze(1).numpy() * ys2 + ym2


mlpB = [mlp_refit(s, int(seeds.loc[s, "best epoch"]) + 1) for s in range(5)]
pA = {"Thesis GAM": df.pred_gam_cv[te].values, "LightGBM (5 seeds)": np.mean(lgbA, 0), "MLP (ensemble of 5)": p_ens}
pB = {"Thesis GAM": df.pred_gam[te].values, "LightGBM (5 seeds)": np.mean(lgbB, 0), "MLP (ensemble of 5)": np.mean(mlpB, 0)}
summary = pd.DataFrame({"A: train 2012-2016": {k: mape(y[te], v) for k, v in pA.items()},
                        "B: train 2012-2017": {k: mape(y[te], v) for k, v in pB.items()}}).round(2)
print("\ntest MAPE 2018-2019 (%):\n", summary.to_string())

ax = summary.plot.bar(rot=0, color=["C7", "C0"]); ax.set_ylabel("test MAPE 2018-2019 (%)")
ax.set_title("The ranking depends on the training period"); ax.set_ylim(1, 2.4)
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "protocols.png", dpi=120); plt.close()

bias = pd.DataFrame({"Date": df.Date[te].values, "GAM A": pA["Thesis GAM"] - y[te], "MLP A": p_ens - y[te]})
print("\nquarterly bias, protocol A (GW, + = over-estimation):\n",
      (bias.groupby(bias.Date.dt.to_period("Q"))[["GAM A", "MLP A"]].mean() / 1e3).round(2).to_string())
