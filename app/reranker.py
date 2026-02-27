# app/reranker.py

from sentence_transformers import CrossEncoder

# ---------------------------------------------------------
# Step 1: Load reranker model (singleton style)
# ---------------------------------------------------------

_reranker_model = None


def get_reranker():
    """
    Lazy-load the cross-encoder reranker.
    Loaded only once for performance.
    """
    global _reranker_model

    if _reranker_model is None:
        _reranker_model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    return _reranker_model


# ---------------------------------------------------------
# Step 2: Rerank documents
# ---------------------------------------------------------
def rerank_documents(query, docs, top_n: int = 4):
    """
    Rerank retrieved documents using cross-encoder.

    Steps:
    1. Create (query, doc) pairs
    2. Get relevance scores
    3. Sort by score
    4. Return top_n documents
    """

    if not docs:
        return docs

    reranker = get_reranker()

    # Create query-doc pairs
    pairs = [(query, doc.page_content) for doc in docs]

    # Predict relevance scores
    scores = reranker.predict(pairs)

    # Attach scores to docs
    scored_docs = list(zip(docs, scores))

    # Sort by score descending
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    # Return top documents
    reranked_docs = [doc for doc, _ in scored_docs[:top_n]]

    return reranked_docs