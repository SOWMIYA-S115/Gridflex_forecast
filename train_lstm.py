import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

torch.manual_seed(42)
np.random.seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

# ---------- data (same as the LightGBM script) ----------
h = pd.read_csv("hourly_clean2.csv", index_col=0, parse_dates=True)
h.loc[h["load"] < 0.02, "load"] = np.nan

lags7 = pd.concat([h["load"].shift(24 * d) for d in range(1, 8)], axis=1)
h["avg7"] = lags7.mean(axis=1).where(lags7.notna().sum(axis=1) >= 3)
h["lag24"] = h["load"].shift(24)

n = len(h)
a = int(n * 0.70)
b = int(n * 0.85)
weather = ["Temp_C", "Humidity_Pct", "Rain_mm", "Cloud_Cover_Pct",
           "Wind_Speed_kmh", "Solar_Rad_Wm2", "Pressure_hPa"]

# scaling numbers come from the training part only
tr = h.iloc[:a]
mu = tr[weather + ["load"]].mean()
sd = tr[weather + ["load"]].std().replace(0, 1)

def z(col):
    return (h[col] - mu[col]) / sd[col]

hr = np.asarray(h.index.hour)
wd = np.asarray(h.index.day_of_week)
mo = np.asarray(h.index.month)

# one row per past hour: load, "was missing" flag, weather, hour of day
seq = pd.DataFrame(index=h.index)
seq["load"] = z("load").where(h["load"].notna(), np.nan).ffill().fillna(0)
seq["miss"] = h["load"].isna().astype(float)
for c in weather:
    seq[c] = z(c).fillna(0)
seq["hs"] = np.sin(2 * np.pi * hr / 24)
seq["hc"] = np.cos(2 * np.pi * hr / 24)
seq_arr = seq.values.astype(np.float32)

# features of the hour being predicted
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

# target = load minus 7-day average, scaled
resid = (h["load"] - h["avg7"]).values.astype(np.float32)
idx_all = np.arange(n)
ok = (h["load"].notna() & h["avg7"].notna()).values & (idx_all >= 191)
train_ids = idx_all[(idx_all < a) & ok]
val_ids = idx_all[(idx_all >= a) & (idx_all < b) & ok]
test_ids = idx_all[(idx_all >= b) & ok]
res_std = float(np.std(resid[train_ids]))
y_all = torch.from_numpy(resid / res_std)
print("rows  train:", len(train_ids), " val:", len(val_ids), " test:", len(test_ids))

offs = np.arange(-191, -23)          # the 168 hours ending 24 h before the target hour

def batch(ids):
    sx = torch.from_numpy(seq_arr[ids[:, None] + offs[None, :]]).to(device)
    s = torch.from_numpy(stat_arr[ids]).to(device)
    return sx, s

# ---------- model ----------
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

def fit(ids, epochs, val_ids=None, patience=4):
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
        if val_ids is not None:
            p = predict(model, val_ids)
            mae = np.abs(h["load"].values[val_ids] - p).mean()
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

# ---------- 1. train on train, stop early on validation ----------
m1, best_ep, best = fit(train_ids, epochs=30, val_ids=val_ids)
val_pred = predict(m1, val_ids)
print("\nbest epoch:", best_ep)
print("LSTM validation MAE:", round(best, 5))
print("avg7 validation MAE:", round(np.abs(h["load"].values[val_ids] - h["avg7"].values[val_ids]).mean(), 5))
print("(LightGBM validation MAE was 0.01047)")

# ---------- 2. refit on train + validation, score test once ----------
m2, _, _ = fit(np.concatenate([train_ids, val_ids]), epochs=best_ep)
test_pred = predict(m2, test_ids)
y_test = h["load"].values[test_ids]
print("\nTEST LSTM MAE:    ", round(np.abs(y_test - test_pred).mean(), 5))
print("TEST avg7 MAE:    ", round(np.abs(y_test - h["avg7"].values[test_ids]).mean(), 5))
print("(LightGBM test MAE was 0.01061)")

# ---------- 3. save for the ensemble ----------
pd.DataFrame({"load": h["load"].values[val_ids], "lstm": val_pred,
              "avg7": h["avg7"].values[val_ids]}, index=h.index[val_ids]).to_csv("val_lstm.csv")
pd.DataFrame({"load": y_test, "lstm": test_pred,
              "avg7": h["avg7"].values[test_ids]}, index=h.index[test_ids]).to_csv("test_lstm.csv")
print("\nsaved val_lstm.csv and test_lstm.csv")