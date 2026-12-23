"""Clean NASA POWER daily RH2M data and build features to predict next-day humidity.
Usage: python humidity_pipeline.py input.csv"""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def load(path):
    with open(path) as f:
        skip = next((i + 1 for i, l in enumerate(f) if "END HEADER" in l), 0)
    return pd.read_csv(path, skiprows=skip)

def clean(df):
    df = df.replace(-999, np.nan).drop_duplicates(["LAT", "LON", "YEAR", "DOY"]).copy()
    df.loc[~df.RH2M.between(0, 100), "RH2M"] = np.nan
    df["DATE"] = pd.to_datetime(df.YEAR.astype(str) + df.DOY.astype(str).str.zfill(3), format="%Y%j")
    # one row per day per location, so lags are true calendar days
    days = pd.date_range(df.DATE.min(), df.DATE.max(), name="DATE")
    parts = []
    for (lat, lon), g in df.groupby(["LAT", "LON"]):
        g = g.set_index("DATE").reindex(days)[["RH2M"]].assign(LAT=lat, LON=lon)
        parts.append(g.reset_index())
    return pd.concat(parts, ignore_index=True)

def features(df):
    g = df.groupby(["LAT", "LON"])["RH2M"]
    for k in (1, 2, 7):
        df[f"RH_lag{k}"] = g.shift(k)
    df["RH_mean7"] = g.transform(lambda s: s.rolling(7).mean())
    angle = 2 * np.pi * df.DATE.dt.dayofyear / 365.25
    df["DOY_sin"], df["DOY_cos"] = np.sin(angle), np.cos(angle)
    df["TARGET_DATE"] = df.DATE + pd.Timedelta(days=1)
    df["TARGET_RH_next"] = g.shift(-1)
    df = df.dropna(subset=["TARGET_RH_next", "RH_lag7", "RH_mean7"]).copy()
    m = df.TARGET_DATE.dt.month
    df["SPLIT"] = np.select([m <= 8, m <= 10], ["train", "val"], "test")
    return df

COLS = ["LAT", "LON", "RH2M", "RH_lag1", "RH_lag2", "RH_lag7", "RH_mean7", "DOY_sin", "DOY_cos"]

if __name__ == "__main__":
    data = features(clean(load(sys.argv[1])))
    data.to_csv("processed_humidity.csv", index=False)
    tr = data[data.SPLIT == "train"]
    model = Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler()), ("model", Ridge())])
    model.fit(tr[COLS], tr.TARGET_RH_next)  # fitted on train only
    print(data.SPLIT.value_counts().to_dict(), data.shape, int(data[COLS].isna().sum().sum()))
    for s in ("val", "test"):
        d = data[data.SPLIT == s]
        print(s, "model MAE", mean_absolute_error(d.TARGET_RH_next, model.predict(d[COLS])),
              "baseline MAE", mean_absolute_error(d.TARGET_RH_next, d.RH2M))
