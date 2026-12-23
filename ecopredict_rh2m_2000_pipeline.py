"""
EcoPredict: NASA POWER RH2M cleaning and preprocessing pipeline.
Usage:
    python ecopredict_rh2m_2000_pipeline.py input.csv output.csv

Requires:
    pip install pandas
This script processes the year contained in the input data. It does not
invent missing measurements or interpolate long-term gaps.
"""
import sys
import pandas as pd

input_path, output_path = sys.argv[1], sys.argv[2]
df = pd.read_csv(input_path)

required = ["DATE", "LAT", "LON", "RH2M"]
missing_cols = [c for c in required if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
for c in ["LAT", "LON", "RH2M"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

missing_flag = (
    df["RH2M_MISSING"].fillna(False).astype(bool)
    if "RH2M_MISSING" in df else df["RH2M"].isna()
)
invalid_flag = (
    df["RH2M_INVALID_RANGE"].fillna(False).astype(bool)
    if "RH2M_INVALID_RANGE" in df else pd.Series(False, index=df.index)
)
invalid_range = df["RH2M"].notna() & ~df["RH2M"].between(0, 100)
df.loc[missing_flag | invalid_flag | invalid_range, "RH2M"] = pd.NA

df = df.dropna(subset=["DATE", "LAT", "LON"])
df = (
    df.groupby(["DATE", "LAT", "LON"], as_index=False)
      .agg(RH2M=("RH2M", "mean"))
      .sort_values(["LAT", "LON", "DATE"])
)
years = sorted(df["DATE"].dt.year.dropna().unique())
if len(years) != 1:
    raise ValueError(f"Expected one source year; found {years}")
df = df[df["DATE"].dt.year == years[0]].copy()

df["YEAR"] = df["DATE"].dt.year
df["DOY"] = df["DATE"].dt.dayofyear
df["MONTH"] = df["DATE"].dt.month
df["DAY"] = df["DATE"].dt.day
df["RH2M"] = df["RH2M"].round(2)
df["RH2M_MISSING_AFTER_CLEANING"] = df["RH2M"].isna()
df = df[[
    "DATE", "YEAR", "DOY", "MONTH", "DAY",
    "LAT", "LON", "RH2M", "RH2M_MISSING_AFTER_CLEANING"
]].sort_values(["DATE", "LAT", "LON"]).reset_index(drop=True)

df.to_csv(output_path, index=False)
print(f"Saved {len(df):,} processed rows to {output_path}")
