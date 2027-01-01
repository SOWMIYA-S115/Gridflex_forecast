# Makes SYNTHETIC hourly load for GridFlex, up to the end of today (India time)
import numpy as np
import pandas as pd

base = np.array([27.9,25.6,23.9,23.9,30.3,64.7,84.5,72.5,71,81.3,79,79,
                 81.5,81.5,80,81.5,85,106.5,108.5,120,120,95.5,58,38])

today = pd.Timestamp.now(tz="Asia/Kolkata").date()
time = pd.date_range("2025-01-01 00:00", f"{today} 23:00", freq="h")
hour, month = time.hour.to_numpy(), time.month.to_numpy()

# Separate random streams, so old days stay the same when new days are added
daily = np.random.default_rng(42).normal(1, 0.05, len(time) // 24)
noise = np.random.default_rng(7).normal(1, 0.04, len(time))

season = np.where(np.isin(month, [3, 4, 5]), 1.10,
         np.where(np.isin(month, [12, 1]), 0.95, 1.00))
sunday_day = (time.dayofweek == 6) & (hour >= 9) & (hour <= 17)

load = base[hour] * season * np.repeat(daily, 24) * noise
load = load * np.where(sunday_day, 0.75, 1.0)
pd.DataFrame({"time": time, "load_kW": load.round(2)}).to_csv(
    "gridflex_load.csv", index=False)
print("Saved gridflex_load.csv up to", today)