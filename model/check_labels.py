import pandas as pd

df = pd.read_csv("C:/hallucination_project/data/wiki_hades.csv")

print(df["label"].value_counts())
print(df.head())