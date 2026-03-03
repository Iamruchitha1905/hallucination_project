import pandas as pd
from retriever.wiki_retriever import retrieve_wikipedia_sentences
from detector.similarity_detector import detect_hallucination

from tqdm import tqdm
tqdm.pandas()

df = pd.read_csv("C:/hallucination_project/data/wiki_hades_clean.csv")

# We'll test only the first 300 rows (to avoid long Wikipedia API calls)
df = df.head(300)

y_true = []
y_pred = []

print("Running evaluation...")

for _, row in tqdm(df.iterrows(), total=len(df)):
    text = row["text"]
    label = row["label"]   # 0 or 1

    # Retrieve evidence from Wikipedia
    evidence = retrieve_wikipedia_sentences(text, max_sentences=3)

    # Run hallucination detector
    result = detect_hallucination(text, evidence, threshold=0.70)

    y_true.append(label)
    y_pred.append(1 if result["hallucination"] else 0)

# Evaluate
from sklearn.metrics import accuracy_score, classification_report

print("Accuracy:", accuracy_score(y_true, y_pred))
print(classification_report(y_true, y_pred))