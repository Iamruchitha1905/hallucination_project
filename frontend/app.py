import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/ask"

st.title("Hallucination Detection System (FREE - Using Groq)")

question = st.text_input("Enter your question:")

if st.button("Get Answer"):
    if not question.strip():
        st.error("Please enter a question")
    else:
        try:
            response = requests.post(API_URL, json={"question": question})
            data = response.json()

            st.subheader("LLM Answer:")
            st.write(data["answer"])

            st.subheader("Similarity Score:")
            st.write(data["similarity_score"])

            st.subheader("Hallucination Detected:")
            if data["hallucination"] == 1:
                st.error("⚠️ Yes, hallucination detected")
            else:
                st.success("✅ No hallucination detected")

        except Exception as e:
            st.error(f"Error: {e}")