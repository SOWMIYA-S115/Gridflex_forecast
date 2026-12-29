import numpy as np
import pandas as pd

def load_pair(f1, f2):
    a = pd.read_csv(f1, index_col=0, parse_dates=True)
    b = pd.read_csv(f2, index_col=0, parse_dates=True)
    return a[["load", "lgbm", "avg7"]].join(b[["lstm"]], how="inner")

val = load_pair("val_lgbm.csv", "val_lstm.csv")
test = load_pair("test_lgbm.csv", "test_lstm.csv")
print("rows  val:", len(val), " test:", len(test))

def mae(d, p):
    return (d["load"] - p).abs().mean()

# search weights on validation only (steps of 0.05, weights add up to 1)
best = None
for i in range(21):
    for j in range(21 - i):
        w1, w2, w3 = i / 20, j / 20, (20 - i - j) / 20
        p = w1 * val["lgbm"] + w2 * val["lstm"] + w3 * val["avg7"]
        m = mae(val, p)
        if best is None or m < best[0]:
            best = (m, w1, w2, w3)

m, w1, w2, w3 = best
print(f"\nbest weights from validation: LightGBM {w1:.2f}, LSTM {w2:.2f}, avg7 {w3:.2f}")
print("ensemble validation MAE:", round(m, 5))

ens = w1 * test["lgbm"] + w2 * test["lstm"] + w3 * test["avg7"]
half = 0.5 * test["lgbm"] + 0.5 * test["lstm"]

print("\nTEST results")
print("avg7 only:          ", round(mae(test, test["avg7"]), 5))
print("LightGBM only:      ", round(mae(test, test["lgbm"]), 5))
print("LSTM only:          ", round(mae(test, test["lstm"]), 5))
print("50/50 LightGBM+LSTM:", round(mae(test, half), 5))
print("ENSEMBLE (val weights):", round(mae(test, ens), 5))

t = pd.DataFrame({"ensemble": (test["load"] - ens).abs(),
                  "lgbm": (test["load"] - test["lgbm"]).abs(),
                  "lstm": (test["load"] - test["lstm"]).abs(),
                  "avg7": (test["load"] - test["avg7"]).abs()})
print("\nTest MAE by month:")
print(t.groupby(t.index.to_period("M")).mean().round(4))

pd.DataFrame({"load": test["load"], "ensemble": ens}).to_csv("test_ensemble.csv")
print("\nsaved test_ensemble.csv")