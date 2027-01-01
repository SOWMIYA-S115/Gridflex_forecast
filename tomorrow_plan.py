# Tomorrow: solar forecast -> net load -> demand response plan
import json, os, urllib.request
import pandas as pd

CAP, BATTERY, POWER, EFF = 69.3, 180.0, 125.0, 0.95
MAX_SHIFT, MAX_DAY = 10.5, 43.0    # assumed user response (kW, kWh)

# 1. Tomorrow's load forecast (last day in the file)
with open("gridflex_forecast.json") as f:
    days = json.load(f)
date = max(days)
load = days[date]["forecast"]

# 2. Solar: weather forecast from Open-Meteo, converted for an ASSUMED 150 kWp
url = ("https://api.open-meteo.com/v1/forecast?latitude=11.10&longitude=77.27"
       "&hourly=shortwave_radiation,temperature_2m&timezone=Asia%2FKolkata"
       f"&start_date={date}&end_date={date}")
with urllib.request.urlopen(url, timeout=60) as r:
    w = json.load(r)["hourly"]
G, T = w["shortwave_radiation"], w["temperature_2m"]
if len(G) != 24 or None in G or None in T:
    raise SystemExit("Weather forecast is incomplete for " + date)
pv = [150 * g / 1000 * 0.80 * (1 - 0.004 * (t + 0.031 * g - 25))
      for g, t in zip(G, T)]

# 3. Net load
net = [l - p for l, p in zip(load, pv)]

# 4. Demand response first, then battery
ask, left = [0.0] * 24, MAX_DAY
for h in range(17, 23):
    ask[h] = max(0, min(net[h] - CAP, MAX_SHIFT, left))
    left -= ask[h]
moved = sum(ask)                   # used later between 10:00 and 15:59

rows, soc = [], BATTERY            # assumes the battery starts full
for h in range(24):
    after = net[h] - ask[h] + (moved / 6 if 10 <= h <= 15 else 0)
    out = charge = 0.0
    if after > CAP:
        out = min(after - CAP, POWER, soc * EFF)
        soc -= out / EFF
    else:
        charge = min(CAP - after, POWER, (BATTERY - soc) / EFF)
        soc += charge * EFF
    grid = after - out + charge
    rows.append({"time": f"{date} {h:02d}:00:00", "load_kW": load[h],
                 "solar_kW": pv[h], "net_kW": net[h], "ask_users_kW": ask[h],
                 "battery_out_kW": out, "battery_in_kW": charge,
                 "battery_kWh": soc, "grid_kW": grid,
                 "still_above_cap_kW": max(0, grid - CAP)})
new = pd.DataFrame(rows).round(2)

# 5. Add to dr_plan.csv (keeps earlier days)
if os.path.exists("dr_plan.csv"):
    old = pd.read_csv("dr_plan.csv")
    new = pd.concat([old[~old.time.str.startswith(date)], new])
new.to_csv("dr_plan.csv", index=False)

hours = [h for h in range(24) if ask[h] > 0.05]
print("Plan for", date)
print("Solar energy (kWh):", round(sum(pv)), "| users asked (kWh):", round(moved, 1))
print("Ask users during hours:", hours)
print("Highest grid import (kW):", round(max(r["grid_kW"] for r in rows), 1))