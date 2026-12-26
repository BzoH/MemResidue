from typing import Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def tfidf_rank(query: str, memories: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    if not memories:
        return []
    corpus = [str(query)] + [str(memory.get("text") or "") for memory in memories]
    try:
        matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(corpus)
    except ValueError:
        matrix = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(corpus)
    similarities = cosine_similarity(matrix[1:], matrix[0]).ravel()
    ranked = sorted(
        zip(memories, similarities),
        key=lambda pair: (-float(pair[1]), str(pair[0].get("id", ""))),
    )
    return [dict(memory, retrieval_score=float(score)) for memory, score in ranked[:top_k]]
