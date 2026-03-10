class RerankClient:
    def rerank(self, query: str, chunks: list[dict]) -> list[dict]:
        query_tokens = set(query.lower().split())
        reranked = []
        for chunk in chunks:
            content = chunk["content"].lower()
            keyword_hits = sum(1 for token in query_tokens if token and token in content)
            rerank_score = min(0.99, chunk["score"] + keyword_hits * 0.08)
            reranked.append({**chunk, "rerank_score": rerank_score})
        return sorted(reranked, key=lambda item: item["rerank_score"], reverse=True)
