# app/retriever.py

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.retrievers import BM25Retriever
from langchain.schema import Document

from app.config import DB_FAISS_PATH, EMBEDDING_MODEL_NAME


# ---------------------------------------------------------
# Step 1: Load embedding model
# ---------------------------------------------------------
def get_embedding_model():
    """
    Initialize embedding model used for retrieval.
    Must be SAME as ingestion model.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME
    )


# ---------------------------------------------------------
# Step 2: Load FAISS vector store
# ---------------------------------------------------------
def load_vectorstore():
    """
    Load FAISS index from local storage.
    """
    embedding_model = get_embedding_model()

    db = FAISS.load_local(
        DB_FAISS_PATH,
        embedding_model,
        allow_dangerous_deserialization=True
    )

    return db


# ---------------------------------------------------------
# Step 3: Get retriever
# ---------------------------------------------------------
def get_retriever(k: int = 20):
    """
    Return a configured retriever.
    
    k = number of candidate documents to fetch.
    """
    db = load_vectorstore()

    retriever = db.as_retriever(
        search_kwargs={"k": k}
    )

    return retriever

# ---------------------------------------------------------
# Step 4: Hybrid Retriever (BM25 + Vector)
# ---------------------------------------------------------
def get_hybrid_retriever(k_vector: int = 20, k_bm25: int = 20):
    """
    Create hybrid retriever combining:
    - Vector similarity search
    - BM25 keyword search
    """

    # ---- load vector DB ----
    db = load_vectorstore()

    # ---- vector retriever ----
    vector_retriever = db.as_retriever(
        search_kwargs={"k": k_vector}
    )

    # ---- get all docs for BM25 ----
    all_docs = db.docstore._dict.values()
    all_docs = [doc for doc in all_docs if isinstance(doc, Document)]

    # ---- BM25 retriever ----
    bm25_retriever = BM25Retriever.from_documents(all_docs)
    bm25_retriever.k = k_bm25

    return vector_retriever, bm25_retriever