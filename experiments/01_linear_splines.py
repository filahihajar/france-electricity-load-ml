"""Baselines for daily French electricity demand: climatology, linear regression, GAM-like splines + Ridge.

Train 2012-2017, test 2018-2019. Run from the repository root after src/prepare_data.py:
    python experiments/01_linear_splines.py
"""
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.figsize": (10, 4), "axes.grid": True, "grid.alpha": .3})
FIG = Path("figures"); FIG.mkdir(exist_ok=True)

df = pd.read_parquet("data/france_daily.parquet")
df = df[df.Date < "2020-01-01"].reset_index(drop=True)

FEATURES = ["tas", "tasmin", "tasmax", "Tliss", "Tliss_11", "hdd", "cdd",
            "dow", "weekend", "holiday", "near_holiday", "posan", "trend"]
train, test = df[df.Date < "2018-01-01"], df[df.Date >= "2018-01-01"]
Xtr, ytr, Xte, yte = train[FEATURES], train.load, test[FEATURES], test.load

results = {}


def evaluate(name, p_tr, p_te):
    results[name] = {"MAPE train %": 100 * mean_absolute_percentage_error(ytr, p_tr),
                     "MAPE test %": 100 * mean_absolute_percentage_error(yte, p_te),
                     "RMSE test MW": root_mean_squared_error(yte, p_te)}


# 0. climatology baseline: mean load per (month, day of week)
clim = train.groupby(["month", "dow"]).load.mean()
evaluate("Baseline month x weekday",
         clim.loc[list(zip(train.month, train.dow))].values, clim.loc[list(zip(test.month, test.dow))].values)

# 1. linear regression
lin = make_pipeline(
    ColumnTransformer([("num", StandardScaler(), ["tas", "Tliss", "Tliss_11", "hdd", "cdd", "trend"]),
                       ("cat", OneHotEncoder(drop="first"), ["dow"]),
                       ("bin", "passthrough", ["holiday", "near_holiday"])]),
    LinearRegression()).fit(Xtr, ytr)
evaluate("Linear regression", lin.predict(Xtr), lin.predict(Xte))


# 2. GAM-like model: cubic splines (cyclic for the position in the year) + Ridge penalty
def spline_ridge(n_knots=8, alpha=1e-6):
    return make_pipeline(
        ColumnTransformer([
            ("spl", SplineTransformer(n_knots=n_knots, degree=3), ["tas", "Tliss", "Tliss_11", "trend"]),
            ("cyc", SplineTransformer(n_knots=max(n_knots, 4), degree=3, extrapolation="periodic"), ["posan"]),
            ("cat", OneHotEncoder(drop="first"), ["dow"]),
            ("bin", "passthrough", ["holiday", "near_holiday"])]),
        Ridge(alpha=alpha))


# bias-variance trade-off as a function of spline flexibility
knots = [2, 3, 4, 6, 8, 12, 20, 35, 60, 100]
curve = []
for k in knots:
    m = spline_ridge(k).fit(Xtr, ytr)
    curve.append((100 * mean_absolute_percentage_error(ytr, m.predict(Xtr)),
                  100 * mean_absolute_percentage_error(yte, m.predict(Xte))))
curve = np.array(curve)
plt.plot(knots, curve[:, 0], "o-", label="train")
plt.plot(knots, curve[:, 1], "o-", label="test")
plt.xscale("log"); plt.yscale("log"); plt.xlabel("number of spline knots"); plt.ylabel("MAPE (%)")
plt.title("Bias-variance trade-off"); plt.legend(); plt.tight_layout()
plt.savefig(FIG / "bias_variance.png", dpi=120); plt.close()

# hyper-parameters chosen by time-series cross-validation on the training period only
grid = GridSearchCV(spline_ridge(), cv=TimeSeriesSplit(n_splits=5), n_jobs=-1,
                    scoring="neg_mean_absolute_percentage_error",
                    param_grid={"columntransformer__spl__n_knots": [4, 6, 8, 12, 20, 35],
                                "ridge__alpha": [1e-3, 1e-1, 1, 10, 100]}).fit(Xtr, ytr)
best = grid.best_estimator_
evaluate("Splines + Ridge (CV)", best.predict(Xtr), best.predict(Xte))
print("best hyper-parameters:", grid.best_params_)

print(pd.DataFrame(results).T.round(2).to_string())

pred = best.predict(Xte)
worst = test.assign(abs_pct=100 * np.abs(pred - yte) / yte).nlargest(10, "abs_pct")
print("\nworst test days:\n", worst[["Date", "load", "tas", "holiday", "near_holiday", "abs_pct"]].round(2).to_string())
