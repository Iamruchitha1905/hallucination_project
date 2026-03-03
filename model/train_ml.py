import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load data
X = np.load("C:/hallucination_project/data/wiki_embeddings.npy")
df = pd.read_csv("C:/hallucination_project/data/wiki_hades_clean.csv")
y = df["label"].values

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train SVM
model = LinearSVC(class_weight="balanced")
model.fit(X_train, y_train)

# Predict
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# Save
joblib.dump(model, "C:/hallucination_project/model/hallucination_model.pkl")

print("Model saved!")