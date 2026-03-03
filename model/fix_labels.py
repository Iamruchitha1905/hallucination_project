import pandas as pd

df = pd.read_csv("C:/hallucination_project/data/wiki_hades.csv")

# Fix invalid labels: -1 → 1 (hallucinated)
df["label"] = df["label"].apply(lambda x: 1 if x == -1 else x)

# Save clean dataset
df.to_csv("C:/hallucination_project/data/wiki_hades_clean.csv", index=False)

print(df["label"].value_counts())
print("Clean dataset saved.")