import json
import os
import pickle
import requests
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
RAW_PATH = os.path.join("data", "squad_dev_v1.1.json")
EMBEDDINGS_PATH = os.path.join("data", "embeddings.npz")
METADATA_PATH = os.path.join("data", "metadata.json")
QUERIES_PATH = os.path.join("data", "queries.json")
ENCODER_PATH = os.path.join("data", "text_encoder.pkl")


def download_squad():
    if os.path.exists(RAW_PATH):
        return
    print("Downloading SQuAD v1.1 dev dataset...")
    response = requests.get(SQUAD_URL, timeout=60)
    response.raise_for_status()
    with open(RAW_PATH, "w", encoding="utf-8") as f:
        f.write(response.text)


def load_passages_and_queries(max_memories=5000, max_queries=100):
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        squad = json.load(f)

    memories = []
    queries = []
    seen_texts = set()

    for article in squad["data"]:
        title = article.get("title", "General")
        for para in article["paragraphs"]:
            context = para["context"].strip()
            for qa in para["qas"]:
                question = qa["question"].strip()
                answer = ""
                if qa.get("answers"):
                    answer = qa["answers"][0]["text"].strip()

                text = f"[{title}] Q: {question} A: {answer} | Context: {context}"
                if text in seen_texts:
                    continue
                seen_texts.add(text)

                if len(memories) < max_memories:
                    importance = (len(memories) % 10) + 1
                    memories.append({
                        "id": len(memories),
                        "title": title,
                        "question": question,
                        "answer": answer,
                        "context": context,
                        "text": text,
                        "importance": importance,
                    })
                elif len(queries) < max_queries:
                    queries.append({
                        "id": len(queries),
                        "question": question,
                        "answer": answer,
                        "title": title,
                    })

            if len(memories) >= max_memories and len(queries) >= max_queries:
                return memories, queries

    return memories, queries


def normalize_rows(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


def build():
    os.makedirs("data", exist_ok=True)
    download_squad()

    memories, queries = load_passages_and_queries(max_memories=5000, max_queries=100)
    if len(queries) == 0:
        queries = [
            {
                "id": i,
                "question": memories[i]["question"],
                "answer": memories[i]["answer"],
                "title": memories[i]["title"],
            }
            for i in range(min(100, len(memories)))
        ]

    print(f"Loaded {len(memories)} memories and {len(queries)} queries.")

    memory_texts = [m["text"] for m in memories]
    query_texts = [q["question"] for q in queries]

    print("Building TF-IDF + SVD 384D embeddings...")
    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
    mem_tfidf = vectorizer.fit_transform(memory_texts)
    qry_tfidf = vectorizer.transform(query_texts)

    svd_384 = TruncatedSVD(n_components=384, random_state=42)
    mem_384 = normalize_rows(svd_384.fit_transform(mem_tfidf))
    qry_384 = normalize_rows(svd_384.transform(qry_tfidf))

    saved_arrays = {
        "mem_384": mem_384,
        "qry_384": qry_384,
    }

    for dim in [8, 32, 64, 128]:
        print(f"Creating {dim}D embeddings...")
        saved_arrays[f"mem_{dim}"] = normalize_rows(mem_384[:, :dim])
        saved_arrays[f"qry_{dim}"] = normalize_rows(qry_384[:, :dim])

    np.savez_compressed(EMBEDDINGS_PATH, **saved_arrays)

    with open(ENCODER_PATH, "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "svd": svd_384}, f)

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(memories, f, indent=2)

    with open(QUERIES_PATH, "w", encoding="utf-8") as f:
        json.dump(queries, f, indent=2)

    print("Saved embeddings, encoder, and metadata successfully.")


if __name__ == "__main__":
    build()
