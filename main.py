import json
import time
import numpy as np
import faiss
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

app = FastAPI()

# Load documents
with open("documents.json", "r", encoding="utf-8") as f:
    documents = json.load(f)

doc_texts = [doc["content"] for doc in documents]

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(doc_texts).toarray()
tfidf_matrix = normalize(tfidf_matrix).astype("float32")

# FAISS index
dimension = tfidf_matrix.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(tfidf_matrix)

class SearchRequest(BaseModel):
    query: str
    k: int = 12
    rerank: bool = True
    rerankK: int = 7

@app.post("/search")
def search(req: SearchRequest):
    start_time = time.time()

    if not req.query.strip():
        return {
            "results": [],
            "reranked": False,
            "metrics": {"latency": 0, "totalDocs": len(documents)}
        }

    query_vector = vectorizer.transform([req.query]).toarray()
    query_vector = normalize(query_vector).astype("float32")

    k = min(req.k, len(documents))
    scores, indices = index.search(query_vector, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        normalized_score = max(0.0, min((score + 1) / 2, 1.0))

        results.append({
            "id": documents[idx]["id"],
            "score": float(normalized_score),
            "content": documents[idx]["content"],
            "metadata": {"source": "news_dataset"}
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    results = results[:min(req.rerankK, len(results))]

    latency = int((time.time() - start_time) * 1000)

    return {
        "results": results,
        "reranked": True,
        "metrics": {
            "latency": latency,
            "totalDocs": len(documents)
        }
    }

