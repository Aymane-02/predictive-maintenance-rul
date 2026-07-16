"""
Predictive Maintenance — Remaining Useful Life (RUL) prediction
NASA C-MAPSS Turbofan Engine Degradation, subset FD001.

Pipeline: load -> label (RUL) -> clip -> select features -> scale ->
train/compare models -> evaluate on held-out test engines.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

RUL_CAP = 125  # cap healthy-phase RUL; model focuses on the degradation phase

# ----------------------------------------------------------------------
# 1. Load
# ----------------------------------------------------------------------
col_names = (['engine', 'cycle']
             + [f'op_setting_{i}' for i in range(1, 4)]
             + [f'sensor_{i}' for i in range(1, 22)])

train = pd.read_csv('data/train_FD001.txt', sep=r'\s+', header=None, names=col_names)
test = pd.read_csv('data/test_FD001.txt', sep=r'\s+', header=None, names=col_names)
rul_true = pd.read_csv('data/RUL_FD001.txt', sep=r'\s+', header=None, names=['RUL'])

# ----------------------------------------------------------------------
# 2. Build RUL labels for training (run-to-failure -> cycles remaining)
# ----------------------------------------------------------------------
train['RUL'] = train.groupby('engine')['cycle'].transform('max') - train['cycle']

# 3. Clip RUL: healthy engines look identical, so cap the target
train['RUL'] = train['RUL'].clip(upper=RUL_CAP)

# ----------------------------------------------------------------------
# 4. Feature selection: drop flat (zero-variance) sensors
# ----------------------------------------------------------------------
sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
stds = train[sensor_cols].std()
drop_sensors = stds[stds < 1e-6].index.tolist()
feature_cols = [c for c in sensor_cols if c not in drop_sensors]
print(f"Dropped {len(drop_sensors)} flat sensors: {drop_sensors}")
print(f"Using {len(feature_cols)} sensor features.\n")

# ----------------------------------------------------------------------
# 5. Prepare train matrix
# ----------------------------------------------------------------------
X_train = train[feature_cols].values
y_train = train['RUL'].values

# For test: C-MAPSS gives sensor history but we predict at the LAST cycle
# of each test engine, then compare to the provided true RUL.
test_last = test.groupby('engine').last().reset_index()
X_test = test_last[feature_cols].values
y_test = rul_true['RUL'].clip(upper=RUL_CAP).values

# 6. Scale (fit on train only — no leakage)
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

# ----------------------------------------------------------------------
# 7. Train & compare models
# ----------------------------------------------------------------------
def evaluate(name, model):
    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)
    pred = np.clip(pred, 0, RUL_CAP)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)
    print(f"{name:20s} RMSE={rmse:6.2f}  MAE={mae:6.2f}  R2={r2:5.3f}")
    return model, pred, rmse

print("Model comparison (lower RMSE/MAE is better, higher R2 is better):")
print("-" * 60)
lin, lin_pred, lin_rmse = evaluate("Linear baseline", LinearRegression())
rf, rf_pred, rf_rmse = evaluate(
    "Random Forest",
    RandomForestRegressor(n_estimators=200, max_depth=12,
                          min_samples_leaf=5, random_state=42, n_jobs=-1)
)
print("-" * 60)
improvement = (lin_rmse - rf_rmse) / lin_rmse * 100
print(f"Random Forest improves RMSE by {improvement:.1f}% over the linear baseline.\n")

# ----------------------------------------------------------------------
# 8. Feature importance (which sensors signal degradation)
# ----------------------------------------------------------------------
imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("Top 5 most predictive sensors:")
for s, v in imp.head(5).items():
    print(f"  {s:12s} {v:.3f}")

# Save artifacts for plotting / notebook
np.save('data/_rf_pred.npy', rf_pred)
np.save('data/_y_test.npy', y_test)
imp.to_csv('data/_importances.csv')
print("\nDone.")
