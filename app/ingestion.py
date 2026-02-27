# app/ingestion.py

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from app.config import DATA_PATH, DB_FAISS_PATH, EMBEDDING_MODEL_NAME


# ---------------------------------------------------------
# Step 1: Load PDF documents
# ---------------------------------------------------------
def load_documents(data_path: str):
    """
    Load all PDF documents from the given directory.
    """
    loader = DirectoryLoader(
        data_path,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )
    documents = loader.load()
    return documents


# ---------------------------------------------------------
# Step 2: Split documents into chunks
# ---------------------------------------------------------
def split_documents(documents):
    """
    Split documents into smaller chunks for better retrieval.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    return chunks


# ---------------------------------------------------------
# Step 3: Create embedding model
# ---------------------------------------------------------
def get_embedding_model():
    """
    Initialize embedding model.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME
    )


# ---------------------------------------------------------
# Step 4: Build and save FAISS index
# ---------------------------------------------------------
def build_vectorstore(chunks):
    """
    Create FAISS vector store from chunks and save locally.
    """
    embedding_model = get_embedding_model()

    db = FAISS.from_documents(
        chunks,
        embedding_model
    )

    db.save_local(DB_FAISS_PATH)
    return db


# ---------------------------------------------------------
# Step 5: Full ingestion pipeline (main entry)
# ---------------------------------------------------------
def run_ingestion():
    """
    Full pipeline to create vector database.
    """
    print("🔹 Loading documents...")
    documents = load_documents(DATA_PATH)
    print(f"Loaded {len(documents)} documents")

    print("🔹 Splitting into chunks...")
    chunks = split_documents(documents)
    print(f"Created {len(chunks)} chunks")

    print("🔹 Building FAISS index...")
    build_vectorstore(chunks)

    print("Ingestion pipeline completed!")


# Allow standalone execution
if __name__ == "__main__":
    run_ingestion()