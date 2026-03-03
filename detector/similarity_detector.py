from sentence_transformers import SentenceTransformer, util

MODEL_PATH = "models/all-mpnet-base-v2"
embedder = SentenceTransformer(MODEL_PATH)

THRESHOLD = 0.60

def compute_similarity(a, b):
    a_emb = embedder.encode(a, convert_to_tensor=True)
    b_emb = embedder.encode(b, convert_to_tensor=True)
    return util.cos_sim(a_emb, b_emb).item()

def detect_hallucination(answer, reference):
    sim = compute_similarity(answer, reference)
    return (1 if sim < THRESHOLD else 0, sim)