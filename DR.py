# Turns the load and solar forecasts into an hour-by-hour plan
import json
import pandas as pd

CAP = 69.3          # kW, grid import limit
BATTERY = 180.0     # kWh usable
POWER = 125.0       # kW, battery inverter limit
EFF = 0.95          # charge and discharge efficiency (assumed)
MAX_SHIFT = 10.5    # kW users can shift in one hour (assumed)
MAX_DAY = 43.0      # kWh users can shift in one day (assumed)

with open("gridflex_forecast.json") as f:
    days = json.load(f)
s = pd.read_csv("solar_forecast.csv", parse_dates=["time"]).set_index("time")

rows, soc = [], BATTERY
for date in sorted(days):
    hours = pd.date_range(date, periods=24, freq="h")
    load = days[date]["forecast"]
    if len(load) != 24 or not hours.isin(s.index).all():
        continue                       # skip days without both forecasts
    pv = s.loc[hours, "pv_forecast_kW"].tolist()
    net = [l - p for l, p in zip(load, pv)]

    # Step 1: ask users (evening hours first need it most)
    ask, left = [0.0] * 24, MAX_DAY
    for h in range(17, 23):
        ask[h] = max(0, min(net[h] - CAP, MAX_SHIFT, left))
        left -= ask[h]
    moved = sum(ask)                   # this energy is used at 10:00-15:59

    for h in range(24):
        after = net[h] - ask[h] + (moved / 6 if 10 <= h <= 15 else 0)
        out = charge = 0.0
        if after > CAP:                # Step 2: battery second
            out = min(after - CAP, POWER, soc * EFF)
            soc -= out / EFF
        else:                          # recharge without crossing the cap
            charge = min(CAP - after, POWER, (BATTERY - soc) / EFF)
            soc += charge * EFF
        grid = after - out + charge
        rows.append([hours[h], load[h], pv[h], net[h], ask[h], out, charge,
                     soc, grid, max(0, grid - CAP)])

cols = ["time", "load_kW", "solar_kW", "net_kW", "ask_users_kW",
        "battery_out_kW", "battery_in_kW", "battery_kWh", "grid_kW",
        "still_above_cap_kW"]
p = pd.DataFrame(rows, columns=cols)
p.round(2).to_csv("dr_plan.csv", index=False)

n = len(p) // 24
short = (p.still_above_cap_kW > 0.05).groupby(p.time.dt.date).any().sum()
print("Days planned:", n)
print("Average kWh asked from users per day:", round(p.ask_users_kW.sum() / n, 1))
print("Days still above the cap:", short)
first = p.iloc[:24]
print("\nPlan for", first.time.iloc[0].date())
view = first[["load_kW", "solar_kW", "ask_users_kW", "battery_out_kW", "grid_kW"]]
print(view.round(1).to_string())