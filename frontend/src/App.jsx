import React, { useState } from "react";
import axios from "axios";
import "./App.css";

function App() {
  const [question, setQuestion] = useState("");
  const [response, setResponse] = useState(null);
  const [loading, setLoading] = useState(false);

  const askBackend = async () => {
    if (!question.trim()) {
      alert("Please enter a question");
      return;
    }

    setLoading(true);
    setResponse(null);

    try {
      const res = await axios.post("http://127.0.0.1:8000/ask", {
        question: question,
      });

      setResponse(res.data);
    } catch (err) {
      console.error(err);
      alert("Error connecting to backend");
    }

    setLoading(false);
  };

  return (
    <div className="container">
      <h1>Hallucination Detection System</h1>

      <textarea
        className="input-box"
        placeholder="Enter your question..."
        value={question}
        onChange={(e) => setQuestion(e.target.value)}
      />

      <button className="btn" onClick={askBackend} disabled={loading}>
        {loading ? "Checking..." : "Ask"}
      </button>

      {response && (
        <div className="results">
          <h2>Answer</h2>
          <p>{response.llm_answer}</p>

          <h2>Similarity Score: {response.similarity_score}</h2>

          <h2>
            Hallucination:
            {response.hallucination === 1 ? (
              <span className="bad"> ❌ Likely Hallucinated</span>
            ) : (
              <span className="good"> ✅ Looks Accurate</span>
            )}
          </h2>
        </div>
      )}
    </div>
  );
}

export default App;
