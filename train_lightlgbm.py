import numpy as np
import pandas as pd
import lightgbm as lgb

h = pd.read_csv("hourly_clean2.csv", index_col=0, parse_dates=True)
h.loc[h["load"] < 0.02, "load"] = np.nan

h["hour"] = h.index.hour
h["weekday"] = h.index.day_of_week
h["month"] = h.index.month
h["lag24"] = h["load"].shift(24)
h["lag48"] = h["load"].shift(48)
h["lag168"] = h["load"].shift(168)
lags7 = pd.concat([h["load"].shift(24 * d) for d in range(1, 8)], axis=1)
h["avg7"] = lags7.mean(axis=1).where(lags7.notna().sum(axis=1) >= 3)

features = ["hour", "weekday", "month", "lag24", "lag48", "lag168", "avg7",
            "Temp_C", "Humidity_Pct", "Rain_mm", "Cloud_Cover_Pct",
            "Wind_Speed_kmh", "Solar_Rad_Wm2", "Pressure_hPa", "Holiday_Type"]

n = len(h)
a = int(n * 0.70)
b = int(n * 0.85)
train = h.iloc[:a].dropna(subset=["load", "avg7"])
val = h.iloc[a:b].dropna(subset=["load", "avg7"])
test = h.iloc[b:].dropna(subset=["load", "avg7"])

params = dict(learning_rate=0.03, num_leaves=31, min_child_samples=20, verbose=-1)

# 1. train-only model, early stopping on validation
m1 = lgb.LGBMRegressor(n_estimators=3000, **params)
m1.fit(train[features], train["load"] - train["avg7"],
       eval_set=[(val[features], val["load"] - val["avg7"])],
       callbacks=[lgb.early_stopping(100, verbose=False)])
best = m1.best_iteration_
val_pred = m1.predict(val[features]) + val["avg7"]
print("trees:", best)
print("validation MAE:", round((val["load"] - val_pred).abs().mean(), 5), "(should be about 0.01047)")

# 2. refit on train + validation with the same number of trees
full = pd.concat([train, val])
m2 = lgb.LGBMRegressor(n_estimators=best, **params)
m2.fit(full[features], full["load"] - full["avg7"])

# 3. score the test set once
test_pred = m2.predict(test[features]) + test["avg7"]
print("\ntest period:", test.index.min().date(), "to", test.index.max().date())
print("test rows:", len(test))
print("TEST LightGBM MAE:", round((test["load"] - test_pred).abs().mean(), 5))
print("TEST avg7 MAE:    ", round((test["load"] - test["avg7"]).abs().mean(), 5))

t = pd.DataFrame({"signed": test["load"] - test_pred,
                  "err": (test["load"] - test_pred).abs(),
                  "err7": (test["load"] - test["avg7"]).abs()})
print("\nTest error by month:")
print(t.groupby(t.index.to_period("M")).mean().round(4))

# 4. save predictions for the ensemble
pd.DataFrame({"load": val["load"], "lgbm": val_pred, "avg7": val["avg7"]}).to_csv("val_lgbm.csv")
pd.DataFrame({"load": test["load"], "lgbm": test_pred, "avg7": test["avg7"]}).to_csv("test_lgbm.csv")
print("\nsaved val_lgbm.csv and test_lgbm.csv")