import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn

# Run in the load_forecast folder. Rebuilds the models exactly as n17.py and n18.py,
# then predicts EVERY hour (also hours with no recorded load) and writes forecast.json.

torch.manual_seed(42)
np.random.seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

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
idx_all = np.arange(n)
has_load = h["load"].notna().values
has_avg = h["avg7"].notna().values
ok = has_load & has_avg & (idx_all >= 191)
train_ids = idx_all[(idx_all < a) & ok]
val_ids = idx_all[(idx_all >= a) & (idx_all < b) & ok]          # hours with a recorded load (scoring)
test_ids = idx_all[(idx_all >= b) & ok]
val_all = idx_all[(idx_all >= a) & (idx_all < b) & has_avg & (idx_all >= 191)]   # every hour we can forecast
test_all = idx_all[(idx_all >= b) & has_avg & (idx_all >= 191)]
print("scored rows  train:", len(train_ids), " val:", len(val_ids), " test:", len(test_ids))
print("forecast rows  val:", len(val_all), " test:", len(test_all))

# ---------------- LightGBM (as n17.py) ----------------
params = dict(learning_rate=0.03, num_leaves=31, min_child_samples=20, verbose=-1)
tr_df, va_df = h.iloc[train_ids], h.iloc[val_ids]
g1 = lgb.LGBMRegressor(n_estimators=3000, **params)
g1.fit(tr_df[features], tr_df["load"] - tr_df["avg7"],
       eval_set=[(va_df[features], va_df["load"] - va_df["avg7"])],
       callbacks=[lgb.early_stopping(100, verbose=False)])
best_trees = g1.best_iteration_
full_df = pd.concat([tr_df, va_df])
g2 = lgb.LGBMRegressor(n_estimators=best_trees, **params)
g2.fit(full_df[features], full_df["load"] - full_df["avg7"])
lg_val = g1.predict(h.iloc[val_all][features]) + h["avg7"].values[val_all]
lg_test = g2.predict(h.iloc[test_all][features]) + h["avg7"].values[test_all]
print("LightGBM trees:", best_trees)

# ---------------- LSTM (as n18.py) ----------------
weather = ["Temp_C", "Humidity_Pct", "Rain_mm", "Cloud_Cover_Pct",
           "Wind_Speed_kmh", "Solar_Rad_Wm2", "Pressure_hPa"]
tr = h.iloc[:a]
mu = tr[weather + ["load"]].mean()
sd = tr[weather + ["load"]].std().replace(0, 1)

def z(col):
    return (h[col] - mu[col]) / sd[col]

hr = np.asarray(h.index.hour)
wd = np.asarray(h.index.day_of_week)
mo = np.asarray(h.index.month)

seq = pd.DataFrame(index=h.index)
seq["load"] = z("load").where(h["load"].notna(), np.nan).ffill().fillna(0)
seq["miss"] = h["load"].isna().astype(float)
for c in weather:
    seq[c] = z(c).fillna(0)
seq["hs"] = np.sin(2 * np.pi * hr / 24)
seq["hc"] = np.cos(2 * np.pi * hr / 24)
seq_arr = seq.values.astype(np.float32)

st = pd.DataFrame(index=h.index)
for c in weather:
    st[c] = z(c).fillna(0)
st["avg7"] = ((h["avg7"] - mu["load"]) / sd["load"]).fillna(0)
st["lag24"] = ((h["lag24"].fillna(h["avg7"]) - mu["load"]) / sd["load"]).fillna(0)
st["hs"] = np.sin(2 * np.pi * hr / 24)
st["hc"] = np.cos(2 * np.pi * hr / 24)
st["ws"] = np.sin(2 * np.pi * wd / 7)
st["wc"] = np.cos(2 * np.pi * wd / 7)
st["ms"] = np.sin(2 * np.pi * (mo - 1) / 12)
st["mc"] = np.cos(2 * np.pi * (mo - 1) / 12)
st["off"] = (h["Holiday_Type"] > 0).astype(float)
st["hol"] = (h["Holiday_Type"] >= 2).astype(float)
stat_arr = st.values.astype(np.float32)

resid = (h["load"] - h["avg7"]).values.astype(np.float32)
res_std = float(np.nanstd(resid[train_ids]))
y_all = torch.from_numpy(np.nan_to_num(resid / res_std))
offs = np.arange(-191, -23)

def batch(ids):
    sx = torch.from_numpy(seq_arr[ids[:, None] + offs[None, :]]).to(device)
    s = torch.from_numpy(stat_arr[ids]).to(device)
    return sx, s

class Net(nn.Module):
    def __init__(self, n_seq, n_stat, hid=64):
        super().__init__()
        self.lstm = nn.LSTM(n_seq, hid, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hid + n_stat, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, sx, s):
        _, (hn, _) = self.lstm(sx)
        return self.head(torch.cat([hn[-1], s], dim=1)).squeeze(1)

def predict(model, ids):
    model.eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(ids), 1024):
            sx, s = batch(ids[k:k + 1024])
            out.append(model(sx, s).cpu().numpy())
    return np.concatenate(out) * res_std + h["avg7"].values[ids]

def fit(ids, epochs, check_ids=None, patience=4):
    model = Net(seq_arr.shape[1], stat_arr.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.L1Loss()
    best, best_ep, best_state, bad = 1e9, epochs, None, 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(ids)
        for k in range(0, len(perm), 256):
            bid = perm[k:k + 256]
            sx, s = batch(bid)
            loss = loss_fn(model(sx, s), y_all[torch.from_numpy(bid)].to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if check_ids is not None:
            p = predict(model, check_ids)
            mae = np.abs(h["load"].values[check_ids] - p).mean()
            print(f"epoch {ep}: val MAE {mae:.5f}  ({time.time() - t0:.0f}s)")
            if mae < best:
                best, best_ep, bad = mae, ep, 0
                best_state = {kk: v.clone() for kk, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        else:
            print(f"refit epoch {ep}/{epochs}  ({time.time() - t0:.0f}s)")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ep, best

m1, best_ep, best = fit(train_ids, 30, check_ids=val_ids)
m2, _, _ = fit(np.concatenate([train_ids, val_ids]), best_ep)
ls_val = predict(m1, val_all)
ls_test = predict(m2, test_all)

# ---------------- checks: should match the earlier scores ----------------
def mae_on(ids_all, ids_scored, pred):
    pos = pd.Series(np.arange(len(ids_all)), index=ids_all)[ids_scored].values
    return np.abs(h["load"].values[ids_scored] - pred[pos]).mean()

print("\nCHECK (earlier values in brackets)")
print("LightGBM validation MAE:", round(mae_on(val_all, val_ids, lg_val), 5), "(0.01047)")
print("LSTM validation MAE:    ", round(mae_on(val_all, val_ids, ls_val), 5), "(0.00955)")
print("LightGBM test MAE:      ", round(mae_on(test_all, test_ids, lg_test), 5), "(0.01061)")
print("LSTM test MAE:          ", round(mae_on(test_all, test_ids, ls_test), 5), "(0.01022)")
print("Ensemble test MAE:      ", round(mae_on(test_all, test_ids, 0.3 * lg_test + 0.7 * ls_test), 5), "(0.01001)")

# ---------------- write forecast.json ----------------
def frame(ids, lg, ls, period):
    return pd.DataFrame({"load": h["load"].values[ids], "lgbm": lg, "lstm": ls,
                         "avg7": h["avg7"].values[ids], "period": period}, index=h.index[ids])

d = pd.concat([frame(val_all, lg_val, ls_val, "validation"),
               frame(test_all, lg_test, ls_test, "test")]).sort_index()

days = {}
for day, g in d.groupby(d.index.date):
    row = {"period": "test" if (g["period"] == "test").any() else "validation"}
    for c in ["load", "lgbm", "lstm", "avg7"]:
        arr = [None] * 24
        for ts, v in g[c].items():
            if pd.notna(v):
                arr[ts.hour] = round(float(v), 5)
        row[c] = arr
    days[str(day)] = row

with open("forecast.json", "w") as fh:
    json.dump({"weights": {"lgbm": 0.30, "lstm": 0.70}, "days": days}, fh)
print("\ndays:", len(days), " saved forecast.json")
