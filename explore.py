import pandas as pd

df = pd.read_csv("data/clean/superstore.csv", encoding="latin-1")
df = df.dropna().reset_index(drop=True)

df["Order Date"] = pd.to_datetime(df["Order Date"], format="%d/%m/%Y")
df["Ship Date"]  = pd.to_datetime(df["Ship Date"],  format="%d/%m/%Y")

print(df.shape)
print(df[["Order Date", "Ship Date"]].dtypes)
print(df[["Order Date", "Ship Date"]].head())