# Tomorrow: solar forecast -> net load -> demand response plan
import json, os, urllib.request
import pandas as pd

CAP, BATTERY, POWER, EFF = 69.3, 180.0, 125.0, 0.95
MAX_SHIFT, MAX_DAY = 10.5, 43.0    # assumed user response (kW, kWh)
RESERVE = 30.0                     # kWh kept at midnight (assumed)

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

after = [net[h] - ask[h] + (moved / 6 if 10 <= h <= 15 else 0) for h in range(24)]

# Battery level needed at the start of each hour (work backwards from midnight)
need = [0.0] * 24 + [RESERVE]
for h in range(23, -1, -1):
    if after[h] > CAP:
        need[h] = need[h + 1] + min(after[h] - CAP, POWER) / EFF
    else:
        need[h] = max(0, need[h + 1] - min(CAP - after[h], POWER) * EFF)
    need[h] = min(need[h], BATTERY)

# Start with what yesterday's plan left in the battery
soc = BATTERY / 2                  # assumed if yesterday is not in the file
if os.path.exists("dr_plan.csv"):
    yesterday = str((pd.Timestamp(date) - pd.Timedelta(days=1)).date())
    prev = pd.read_csv("dr_plan.csv")
    prev = prev[prev.time.str.startswith(yesterday)]
    if len(prev):
        soc = float(prev.battery_kWh.iloc[-1])

rows = []
for h in range(24):
    out = charge = 0.0
    if after[h] > CAP:             # battery covers what is above the cap
        out = min(after[h] - CAP, POWER, soc * EFF)
        soc -= out / EFF
    else:
        solar = max(0, -after[h])  # free surplus: always store it
        from_grid = max(0, (need[h + 1] - soc) / EFF - solar)  # only if needed
        charge = min(solar + from_grid, CAP - after[h], POWER,
                     (BATTERY - soc) / EFF)
        soc += charge * EFF
    grid = after[h] - out + charge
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
print("Unused surplus solar (kWh):", round(sum(max(0, -r["grid_kW"]) for r in rows), 1))
print("Battery at midnight (kWh):", round(soc, 1))
print("Highest grid import (kW):", round(max(r["grid_kW"] for r in rows), 1))
