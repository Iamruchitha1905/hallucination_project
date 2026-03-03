from datasets import load_dataset
import pandas as pd

# Load Wiki-HADES from HuggingFace
dataset = load_dataset("tasksource/wiki-hades")

# Combine train + validation + test
all_data = []
for split in ["train", "validation", "test"]:
    for item in dataset[split]:
        text = item["replaced"]                # Wikipedia modified sentence
        label = int(item["hallucination"])     # 0 or 1
        all_data.append([text, label])

# Create DataFrame
df = pd.DataFrame(all_data, columns=["text", "label"])

# Save as CSV
df.to_csv("C:/hallucination_project/data/wiki_hades.csv", index=False)

print("Saved dataset to data/wiki_hades.csv")
print("Total samples:", len(df))
print(df.head())