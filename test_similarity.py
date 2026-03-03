from detector.similarity_detector import detect_hallucination

answer = "The Eiffel Tower is located in Paris."
retrieved = "The Eiffel Tower is in France."

label, sim = detect_hallucination(answer, retrieved)
print("Similarity:", sim)
print("Hallucination?" , "YES" if label == 1 else "NO")