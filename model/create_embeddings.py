import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import numpy as np

# Load dataset
df = pd.read_csv("C:/hallucination_project/data/wiki_hades_clean.csv")


# Load DeBERTa encoder
tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-base")
model = AutoModel.from_pretrained("microsoft/deberta-base")
model.eval()

embeddings = []

print("Creating embeddings... This may take a few minutes.")

for text in tqdm(df["text"]):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=128
    )
    with torch.no_grad():
        output = model(**inputs).last_hidden_state
        cls_emb = output[:, 0, :].numpy()  # CLS token — shape (1, 768)

    embeddings.append(cls_emb[0])

# Convert list → numpy array
embeddings = np.array(embeddings)

# Save embeddings
np.save("C:/hallucination_project/data/wiki_embeddings.npy", embeddings)

print("Embeddings saved at data/wiki_embeddings.npy")
print("Shape:", embeddings.shape)