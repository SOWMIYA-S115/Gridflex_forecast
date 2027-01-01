# Day-ahead solar forecast for Mangalam, then PV power for an ASSUMED 150 kWp
import json, urllib.request
import numpy as np
import pandas as pd
import lightgbm as lgb

# 1. Download hourly NASA POWER data (satellite estimates, local solar time)
data = {"ALLSKY_SFC_SW_DWN": {}, "T2M": {}}
for year in range(2023, 2027):
    print("Downloading", year)
    url = ("https://power.larc.nasa.gov/api/temporal/hourly/point"
           "?parameters=ALLSKY_SFC_SW_DWN,T2M&community=RE"
           "&latitude=11.10&longitude=77.27&format=JSON&time-standard=LST"
           f"&start={year}0101&end={year}1231")
    with urllib.request.urlopen(url, timeout=120) as r:
        part = json.load(r)["properties"]["parameter"]
    for name in data:
        data[name].update(part[name])

d = pd.DataFrame(data).rename(columns={"ALLSKY_SFC_SW_DWN": "G", "T2M": "T"})
d.index = pd.to_datetime(d.index, format="%Y%m%d%H")
d = d.sort_index().replace(-999, np.nan).asfreq("h")

# 2. Features known one day ahead
d["hour"] = d.index.hour
d["day_of_year"] = d.index.dayofyear
d["lag24"] = d.G.shift(24)
d["lag48"] = d.G.shift(48)
d["avg7"] = pd.concat([d.G.shift(24 * k) for k in range(1, 8)], axis=1).mean(axis=1)
d["T_yesterday"] = d["T"].shift(24)
features = ["hour", "day_of_year", "lag24", "lag48", "avg7", "T_yesterday"]

use = d.dropna(subset=["G", "avg7"])
n = len(use)
train = use.iloc[:int(n * 0.70)]
val = use.iloc[int(n * 0.70):int(n * 0.85)]
test = use.iloc[int(n * 0.85):].copy()

# 3. LightGBM predicts the difference from the 7-day average
model = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.02,
                          num_leaves=31, objective="mae", verbose=-1)
model.fit(train[features], train.G - train.avg7,
          eval_set=[(val[features], val.G - val.avg7)],
          callbacks=[lgb.early_stopping(100, verbose=False)])
test["G_forecast"] = (test.avg7 + model.predict(test[features])).clip(lower=0)
test.loc[test.avg7 == 0, "G_forecast"] = 0   # night

# 4. Score daytime hours only
day = test[test.avg7 > 0]
print("Test period:", test.index[0].date(), "to", test.index[-1].date())
print("LightGBM error (W/m2):", round((day.G_forecast - day.G).abs().mean(), 1))
print("7-day average (W/m2): ", round((day.avg7 - day.G).abs().mean(), 1))

# 5. Convert to PV power (assumed panel values)
def pv_kw(G, T):
    T_cell = T + 0.031 * G
    return 150 * (G / 1000) * 0.80 * (1 - 0.004 * (T_cell - 25))

test["pv_forecast_kW"] = pv_kw(test.G_forecast, test.T_yesterday.fillna(28))
test[["G", "G_forecast", "pv_forecast_kW"]].round(2).to_csv(
    "solar_forecast.csv", index_label="time")
print("Saved solar_forecast.csv with", len(test), "rows")