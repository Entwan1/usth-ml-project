import sys

import pandas as pd

path = "data/raw/bbc-text.csv"
if len(sys.argv) > 1:
    path = sys.argv[1]

df = pd.read_csv(path)
print(f"v1: {len(df)} rows")

df["category"] = df["category"].str.strip()
df["text"] = df["text"].fillna("").str.strip()

empty = df["text"] == ""
print("Empty texts removed : ", empty.sum())
df = df[~empty]

duplicated = df["text"].duplicated()
conflicts = df.groupby("text")["category"].nunique().gt(1).sum()
print(f"Duplicated articles removed: {duplicated.sum()} ({conflicts} of them had different labels)")
df = df[~duplicated]

df.to_csv(path, index=False, lineterminator="\n")
print("v2: ", len(df)," rows")
print(df["category"].value_counts())