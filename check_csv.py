import pandas as pd

path = "datasets/fuzzy_sim_2.csv"  # đổi cho đúng
df = pd.read_csv(path, engine="python")

df.columns = [c.strip().lower() for c in df.columns]
for c in ["service","weather","crowd"]:
    if df[c].dtype == object:
        df[c] = (df[c].astype(str)
                   .str.replace(",", ".", regex=False)
                   .str.replace(r"[^\d\.\-eE]", "", regex=True))
    df[c] = pd.to_numeric(df[c], errors="coerce")

bad = df[df[["service","weather","crowd"]].isna().any(axis=1)]
print("Số dòng lỗi:", len(bad))
print(bad.head())
