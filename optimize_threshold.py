import numpy as np
import pandas as pd
from detector.similarity_detector import compute_similarity
from retriever.wiki_retriever import retrieve_wikipedia_sentences

df = pd.read_csv("data/wiki_hades_clean.csv")

# --- STEP 1: compute ALL similarities ONCE ---
similarities = []
for text in df["text"]:
    retrieved = retrieve_wikipedia_sentences(text)
    sim = compute_similarity(text, retrieved)
    similarities.append(sim)

df["sim"] = similarities

# --- STEP 2: Try different thresholds ---
thresholds = np.arange(0.1, 0.95, 0.05)
results = []

for th in thresholds:
    preds = (df["sim"] < th).astype(int)
    acc = (preds == df["label"]).mean()
    results.append((th, acc))

best = max(results, key=lambda x: x[1])
print("Best threshold:", best)