# Day-ahead LightGBM forecast on the SYNTHETIC GridFlex load
import json
import pandas as pd
import lightgbm as lgb

d = pd.read_csv("gridflex_load.csv", parse_dates=["time"])

# Add 24 empty rows for tomorrow (the day after the data ends)
nxt = pd.date_range(d.time.max() + pd.Timedelta(hours=1), periods=24, freq="h")
d = pd.concat([d, pd.DataFrame({"time": nxt})], ignore_index=True)

# Features: only things known one day ahead
d["hour"] = d.time.dt.hour
d["weekday"] = d.time.dt.dayofweek
d["month"] = d.time.dt.month
d["lag24"] = d.load_kW.shift(24)    # same hour yesterday
d["lag168"] = d.load_kW.shift(168)  # same hour last week
d["avg7"] = sum(d.load_kW.shift(24 * k) for k in range(1, 8)) / 7
features = ["hour", "weekday", "month", "lag24", "lag168", "avg7"]
d = d.dropna(subset=features)
# Split by time: train, validation, test
train = d[d.time < "2026-04-01"]
val = d[(d.time >= "2026-04-01") & (d.time < "2026-07-01")]
test = d[d.time >= "2026-07-01"].copy()

# The model predicts the difference from the 7-day average
model = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03,
                          num_leaves=31, objective="mae", verbose=-1)
model.fit(train[features], train.load_kW - train.avg7,
          eval_set=[(val[features], val.load_kW - val.avg7)],
          callbacks=[lgb.early_stopping(100, verbose=False)])

test["forecast"] = test.avg7 + model.predict(test[features])
print("LightGBM error (kW):", round((test.forecast - test.load_kW).abs().mean(), 2))
print("7-day average (kW): ", round((test.avg7 - test.load_kW).abs().mean(), 2))

# Save one entry per day for the website
days = {}
for day, g in test.groupby(test.time.dt.strftime("%Y-%m-%d")):
    actual = [None if pd.isna(v) else v for v in g.load_kW.round(2)]
    days[day] = {"actual": actual,
                 "forecast": g.forecast.round(2).tolist()}
with open("gridflex_forecast.json", "w") as f:
    json.dump(days, f)
print("Saved gridflex_forecast.json with", len(days), "days")

# Tomorrow's forecast as its own CSV
last = test.tail(24)
last[["time", "forecast"]].round(2).to_csv("tomorrow_load.csv", index=False)
print("Tomorrow is", last.time.iloc[0].date(), "| peak", round(last.forecast.max(), 1), "kW")