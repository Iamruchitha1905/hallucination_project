from retriever.wiki_retriever import retrieve_wikipedia_sentences
from detector.similarity_detector import compute_similarity
import joblib

THRESHOLD = 0.75   # change if needed

# Load classifier
model = joblib.load("model/hallucination_model.pkl")

def detect_hallucination_pipeline(answer):
    retrieved = retrieve_wikipedia_sentences(answer)
    sim = compute_similarity(answer, retrieved)
    
    # Rule-based part
    if sim < THRESHOLD:
        return "Hallucination (low similarity)", sim
    
    # ML classifier prediction
    pred = model.predict([[sim]])[0]
    label = "Hallucination" if pred == 0 else "Not Hallucination"
    
    return label, sim