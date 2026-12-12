"""Thesis GAM vs tree ensembles (Random Forest, LightGBM), GAM + LightGBM hybrid, and SHAP explanations.

Train 2012-2017, test 2018-2019; 2017 is used as validation for early stopping.
Needs data/pred_gam_these.csv from R/gam_these.R. Run from the repository root:
    python experiments/02_trees_boosting_shap.py
"""
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.figsize": (10, 4), "axes.grid": True, "grid.alpha": .3})
FIG = Path("figures"); FIG.mkdir(exist_ok=True)

df = pd.read_csv("data/france_daily.csv", parse_dates=["Date"])
gam = pd.read_csv("data/pred_gam_these.csv", parse_dates=["Date"])
df = df.merge(gam[["Date", "pred_gam", "pred_gam_cv"]], on="Date")

# the ML models receive the same information as the GAM (temperatures, smoothings, calendar, breaks)
FEATURES = ["tas", "tasmin", "tasmax", "Tliss", "Tliss_11", "dow", "holiday", "near_holiday",
            "posan", "trend", "rupture"]
train, test = df[df.Date < "2018-01-01"], df[df.Date >= "2018-01-01"]
Xtr, ytr, Xte, yte = train[FEATURES], train.load, test[FEATURES], test.load
fit_, val_ = train[train.Date < "2017-01-01"], train[train.Date >= "2017-01-01"]

results = {}


def evaluate(name, p_tr, p_te):
    results[name] = {"MAPE train %": 100 * mean_absolute_percentage_error(ytr, p_tr),
                     "MAPE test %": 100 * mean_absolute_percentage_error(yte, p_te),
                     "RMSE test MW": root_mean_squared_error(yte, p_te)}


evaluate("Thesis GAM (mgcv)", train.pred_gam, test.pred_gam)

for depth in [3, 6, 10, None]:
    t = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(Xtr, ytr)
    evaluate(f"Single tree (depth {depth})", t.predict(Xtr), t.predict(Xte))

rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features=0.6,
                           n_jobs=-1, random_state=0).fit(Xtr, ytr)
evaluate("Random Forest", rf.predict(Xtr), rf.predict(Xte))

# LightGBM: number of trees chosen by early stopping on 2017, then refit on 2012-2017
params = dict(learning_rate=0.02, num_leaves=31, min_child_samples=10, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, verbose=-1, random_state=0)
probe = lgb.LGBMRegressor(n_estimators=5000, **params).fit(
    fit_[FEATURES], fit_.load, eval_X=(val_[FEATURES],), eval_y=(val_.load,), eval_metric="mape",
    callbacks=[lgb.early_stopping(200, verbose=False)])
n_best = probe.best_iteration_
plt.plot(100 * np.array(probe.evals_result_["valid_0"]["mape"]))
plt.axvline(n_best, color="k", ls="--", label=f"best: {n_best} trees")
plt.xlabel("number of trees"); plt.ylabel("validation MAPE 2017 (%)"); plt.ylim(1, 5); plt.legend()
plt.title("LightGBM early stopping"); plt.tight_layout(); plt.savefig(FIG / "early_stopping.png", dpi=120); plt.close()

gbm = lgb.LGBMRegressor(n_estimators=n_best, **params).fit(Xtr, ytr)
evaluate("LightGBM", gbm.predict(Xtr), gbm.predict(Xte))

# hybrid: LightGBM learns the GAM residuals; its size is chosen on out-of-sample 2017 residuals
probe_h = lgb.LGBMRegressor(n_estimators=3000, **params).fit(fit_[FEATURES], fit_.load - fit_.pred_gam_cv)
n_trees = [1, 10, 50, 100, 200, 500, 1000, 2000, 3000]
val_mape = [100 * mean_absolute_percentage_error(
    val_.load, val_.pred_gam_cv + probe_h.predict(val_[FEATURES], num_iteration=n)) for n in n_trees]
gam_val = 100 * mean_absolute_percentage_error(val_.load, val_.pred_gam_cv)
print(f"validation 2017 - GAM alone {gam_val:.2f} % | best hybrid {min(val_mape):.2f} %")
n_h = n_trees[int(np.argmin(val_mape))]
hyb = lgb.LGBMRegressor(n_estimators=n_h, **params).fit(Xtr, ytr - train.pred_gam)
evaluate("Hybrid GAM + LightGBM", train.pred_gam + hyb.predict(Xtr), test.pred_gam + hyb.predict(Xte))

res = pd.DataFrame(results).T.round(2)
print(res.to_string())

r = res.drop([i for i in res.index if i.startswith("Single tree")])["MAPE test %"].sort_values()
ax = r.plot.barh(color=["C2" if "Hybrid" in i else "C0" if "GAM" in i else "C7" for i in r.index])
ax.set_xlabel("test MAPE 2018-2019 (%)"); ax.set_title("French demand: thesis GAM vs machine learning")
for i, v in enumerate(r):
    ax.text(v + .01, i, f"{v:.2f} %", va="center")
plt.tight_layout(); plt.savefig(FIG / "gam_vs_ml.png", dpi=130); plt.close()

# quarterly bias on the test period
b = test.assign(GAM=test.pred_gam - yte, RF=rf.predict(Xte) - yte, LightGBM=gbm.predict(Xte) - yte)
(b.groupby(b.Date.dt.to_period("Q"))[["GAM", "RF", "LightGBM"]].mean() / 1e3).plot.bar(rot=0)
plt.axhline(0, color="k", lw=.6); plt.ylabel("mean bias (GW)"); plt.title("Quarterly bias, test 2018-2019")
plt.tight_layout(); plt.savefig(FIG / "quarterly_bias.png", dpi=120); plt.close()

# SHAP: which inputs drive the LightGBM predictions, and what temperature response did it learn?
expl = shap.TreeExplainer(gbm)
shap.plots.beeswarm(expl(Xte), max_display=11, show=False)
plt.title("SHAP values - LightGBM, test 2018-2019"); plt.tight_layout()
plt.savefig(FIG / "shap_beeswarm.png", dpi=120); plt.close()

sv_tr = expl(Xtr)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for a, var in zip(ax, ["Tliss_11", "tas"]):
    a.scatter(Xtr[var], sv_tr[:, var].values / 1e3, s=3, alpha=.35)
    a.axvline(14.9, color="C3", ls="--", label="thesis heating threshold 14.9 °C")
    a.set_xlabel(f"{var} (°C)"); a.set_ylabel("SHAP contribution (GW)"); a.legend()
ax[0].set_title("Temperature sensitivity learned by LightGBM")
plt.tight_layout(); plt.savefig(FIG / "shap_thermosensitivity.png", dpi=120); plt.close()

# slope of the summed temperature contribution, per degree of smoothed temperature
tvars = ["tas", "tasmin", "tasmax", "Tliss", "Tliss_11"]
prof = (pd.DataFrame({"T": Xtr["Tliss_11"].values, "c": sv_tr[:, tvars].values.sum(1)})
        .assign(bin=lambda x: x["T"].round()).groupby("bin")["c"].mean())
print("\nslope of the temperature effect (MW/°C):\n", prof.diff().round(0).loc[5:22].to_string())
