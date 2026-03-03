import sys
from pathlib import Path

# Ensure project root is on sys.path so sibling packages (e.g. `detector`) import correctly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI
from pydantic import BaseModel
from groq import Groq
from detector.similarity_detector import detect_hallucination

# 🔑 Your Groq API key
import os

# Load Groq API key from environment to avoid committing secrets
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

app = FastAPI()

class Question(BaseModel):
    question: str

@app.post("/ask")
async def ask_question(data: Question):

    # ✅ Updated to a working Groq model
    chat_completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": data.question}
        ]
    )

    # Correct extraction of content
    llm_answer = chat_completion.choices[0].message.content

    # Run similarity detector (pass LLM answer first, then reference/question)
    is_hallu, score = detect_hallucination(llm_answer, data.question)

    return {
        "question": data.question,
        "llm_answer": llm_answer,
        "hallucination": is_hallu,
        "similarity_score": score
    }