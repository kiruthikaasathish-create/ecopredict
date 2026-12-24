"""Clean NASA POWER daily wind speed data and build features to predict next-day wind speed.
Usage: python temperature_pipeline.py input.csv"""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

KEYS = ["LAT", "LON", "YEAR", "DOY"]

def load(path):
    with open(path) as f:
        skip = next((i + 1 for i, l in enumerate(f) if "END HEADER" in l), 0)
    return pd.read_csv(path, skiprows=skip)

def clean(df):
    temp = [c for c in df.columns if c.startswith("T2M")]
    if len(temp) != 1:
        raise ValueError(f"expected one temperature column, found {temp}")
    name = temp[0]
    df = df.replace(-999, np.nan).drop_duplicates(KEYS).copy()
    df.loc[~df[name].between(-90, 60), name] = np.nan
    df["DATE"] = pd.to_datetime(df.YEAR.astype(str) + df.DOY.astype(str).str.zfill(3), format="%Y%j")
    days = pd.date_range(df.DATE.min(), df.DATE.max(), name="DATE")
    parts = []
    for (lat, lon), g in df.groupby(["LAT", "LON"]):
        g = g.set_index("DATE").reindex(days)[[name]].assign(LAT=lat, LON=lon)
        parts.append(g.reset_index())
    return pd.concat(parts, ignore_index=True), name

def features(df, name):
    g = df.groupby(["LAT", "LON"])[name]
    for k in (1, 2, 7):
        df[f"{name}_lag{k}"] = g.shift(k)
    df[f"{name}_mean7"] = g.transform(lambda s: s.rolling(7).mean())
    angle = 2 * np.pi * df.DATE.dt.dayofyear / 365.25
    df["DOY_sin"], df["DOY_cos"] = np.sin(angle), np.cos(angle)
    df["TARGET_DATE"] = df.DATE + pd.Timedelta(days=1)
    df["TARGET_next"] = g.shift(-1)
    df = df.dropna(subset=["TARGET_next", f"{name}_lag7", f"{name}_mean7"]).copy()
    m = df.TARGET_DATE.dt.month
    df["SPLIT"] = np.select([m <= 8, m <= 10], ["train", "val"], "test")
    return df

if __name__ == "__main__":
    cleaned, name = clean(load(sys.argv[1]))
    data = features(cleaned, name)
    data.to_csv("processed_temperature.csv", index=False)
    cols = ["LAT", "LON", name, f"{name}_lag1", f"{name}_lag2", f"{name}_lag7",
            f"{name}_mean7", "DOY_sin", "DOY_cos"]
    tr = data[data.SPLIT == "train"]
    model = Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler()), ("model", Ridge())])
    model.fit(tr[cols], tr.TARGET_next)
    print(name, data.shape, data.SPLIT.value_counts().to_dict())
    for s in ("val", "test"):
        d = data[data.SPLIT == s]
        print(s, "model MAE", mean_absolute_error(d.TARGET_next, model.predict(d[cols])),
              "baseline MAE", mean_absolute_error(d.TARGET_next, d[name]))
