# Predictive Maintenance — Remaining Useful Life (RUL) Prediction

Predicting how many operational cycles remain before an aircraft engine fails, from its sensor readings — using the **NASA C-MAPSS Turbofan Engine Degradation** dataset (subset FD001).

Predictive maintenance means acting *before* a failure instead of after it. The core task here — detecting degradation and estimating time-to-failure from multivariate sensor data — is the same workflow used in industrial quality monitoring, anomaly detection, and defect analysis.

## Results

| Model | RMSE (cycles) | MAE (cycles) | R² |
|-------|:---:|:---:|:---:|
| Linear baseline | 20.58 | 16.36 | 0.736 |
| **Random Forest** | **17.37** | **12.28** | **0.812** |

On 100 held-out test engines, the Random Forest predicts remaining life to within ~12 cycles on average and explains 81% of the variance — a ~16% RMSE improvement over the linear baseline.

![Predicted vs actual](predicted_vs_actual.png)

The model relies most on **sensor 11**, which shows a clear drift as engines approach failure — the degradation signal the model learns:

![Sensor degradation](sensor_degradation.png)

## Approach

1. **Label creation** — training engines run to failure, so `RUL = final_cycle − current_cycle` for each row.
2. **RUL clipping (cap 125)** — healthy engines carry no degradation signal, so the target is capped to focus the model on the degradation phase.
3. **Feature selection** — six zero-variance sensors are dropped; 15 informative sensors remain.
4. **Scaling** — standardized, fit on training data only (no leakage).
5. **Modeling** — Random Forest vs. linear baseline; evaluated on the official held-out test engines with provided true RUL.

## Run it

**Option A — notebook (recommended, explains each step):**
```bash
pip install -r requirements.txt
jupyter notebook predictive_maintenance_RUL.ipynb
```

**Option B — script (reproduces the results table):**
```bash
pip install -r requirements.txt
python train_pipeline.py
```

Runs on CPU in under a minute. Also works out-of-the-box on Google Colab (upload the `data/` folder).

## Data

NASA C-MAPSS FD001: 100 run-to-failure engines (train) + 100 truncated engines with known true RUL (test). 21 sensors, 3 operational settings. The dataset originates from the NASA Prognostics Center of Excellence.

## Limitations & next steps

- FD001 is the simplest subset (one operating condition, one fault mode); FD002–FD004 are harder.
- Uses single-cycle snapshots — rolling-window/trend features typically improve accuracy.
- Natural extensions: gradient boosting (XGBoost), an LSTM over the time series, and evaluation on the harder subsets.

---
*Built with Python, pandas, scikit-learn, and matplotlib.*
