import sys

sys.path.append(r"C:\hallucination_project")

from retriever.wiki_retriever import retrieve_wikipedia_sentences

sentences = retrieve_wikipedia_sentences("Eiffel Tower", 3)
print(sentences)