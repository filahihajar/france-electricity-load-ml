# Machine learning vs a physically-informed GAM for French electricity demand

**Question:** do machine-learning models (Random Forest, gradient boosting, neural networks) beat the generalized additive model (GAM)
I built during my PhD (EDF R&D / École polytechnique) to model daily French electricity consumption from temperature?

Everything runs on **public data**: RTE éCO2mix consumption + ERA5 temperature at 32 French weather stations.

## Main results (test 2018–2019)

Fair comparison under two protocols (LightGBM and MLP: mean of 5 seeds; hyper-parameters tuned on 2017):

| Model | A: trained 2012–2016 | B: trained 2012–2017 |
|---|---|---|
| Thesis GAM (mgcv) | 2.15 % | **1.57 %** |
| LightGBM | 1.73 % | 1.97 % |
| **MLP (ensemble of 5, PyTorch)** | **1.71 %** | **1.57 %** |

MAPE on the 2018–2019 test. Simpler references (protocol B): baseline 5.71 %, linear regression 4.38 %,
splines + Ridge 2.39 %, Random Forest 1.97 %, hybrid GAM + LightGBM 1.63 %.

![protocols](figures/protocols.png)

Key findings:
- A small **neural network matches the physically-informed thesis GAM** without any hand-written threshold or trend,
  and is the **most stable** model across training windows. The GAM is excellent when its trend term is well anchored
  (B) but under-predicts the whole test period when the last training year is removed (A).
- Tree ensembles cannot **extrapolate**: flat predictions beyond the coldest day seen, drift with the demand trend.
  ![extrapolation](figures/extrapolation.png)
- A hybrid GAM + LightGBM (boosting on GAM residuals) brings **no robust gain** once its complexity is selected on a
  held-out year — a gain seen only on the test set would be test-set peeking.
- **SHAP** and a single hand-trained ReLU neuron both rediscover the physical heating threshold (~15 °C).
  ![SHAP](figures/shap_thermosensitivity.png)
- Differences of 0.1–0.2 points are of the order of seed-to-seed variability: compare with several seeds and protocols.

## Calendar break periods for any country

Demand models need "break" periods (Christmas shutdown, August holidays, daylight-saving time).
`src/breaks.py` rebuilds the 11 classes used in French utility models from **open rules** (they match the original
classification on 99.98 % of days, 2006–2019), works for any time zone, and includes a **data-driven method** to
discover the break weeks of a new country from its demand data (`notebooks/03_ruptures_calendaires.ipynb`).

## Repository

```
src/download_public.py   RTE éCO2mix (Licence Ouverte) + ERA5 via Open-Meteo (CC-BY 4.0)
src/prepare_data.py      daily features: smoothed temperatures, heating/cooling degrees, calendar, breaks
src/breaks.py            calendar break periods (rules + data-driven discovery)
R/gam_these.R            thesis GAM formula, estimated with mgcv
experiments/01_linear_splines.py        baselines, linear regression, GAM-like splines + Ridge (time-series CV)
experiments/02_trees_boosting_shap.py   thesis GAM vs Random Forest, LightGBM, GAM+LightGBM hybrid, SHAP
experiments/03_neural_networks.py       PyTorch: hand-coded neuron, MLP ensemble, extrapolation, protocols A/B
notebooks/03_ruptures_calendaires.ipynb calendar-break analysis
figures/                 generated figures
```

## Reproduce

```bash
conda env create -f environment.yml && conda activate ml-climat
python src/download_public.py      # ~10-30 min (free ERA5 API, cached per city)
python src/prepare_data.py
Rscript R/gam_these.R              # needs R + mgcv
python experiments/01_linear_splines.py
python experiments/02_trees_boosting_shap.py
python experiments/03_neural_networks.py   # ~5 min on CPU
jupyter lab notebooks/03_ruptures_calendaires.ipynb
```

## Data & licences
- Electricity consumption: RTE, éCO2mix national consolidated/definitive data, via ODRÉ — Licence Ouverte v2.0.
- Temperature: Copernicus Climate Change Service, ERA5 hourly 2 m temperature (Hersbach et al., 2020), accessed via the
  Open-Meteo historical weather API — CC-BY 4.0.
- No proprietary data is included or required.

## Reference
Filahi, H. et al. *Rising power system strains despite decreasing heating demand in a warming climate.*
Scientific Reports 15, 12470 (2025).
