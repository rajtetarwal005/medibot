# app/rag_chain.py

# from langchain_groq import ChatGroq
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

from app.retriever import get_hybrid_retriever
from app.reranker import rerank_documents
from app.llm import get_llm


# ---------------------------------------------------------
# Step 1: Prompt template
# ---------------------------------------------------------
CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer the user's question.
If you don’t know the answer, say you don’t know.
Do NOT make up answers.

Context:
{context}

Question:
{question}

Start the answer directly. No small talk.
"""


def get_prompt():
    return PromptTemplate(
        template=CUSTOM_PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )


# # ---------------------------------------------------------
# # Step 2: Initialize LLM
# # ---------------------------------------------------------
# def get_llm():
#     return ChatGroq(
#         model_name="meta-llama/llama-4-maverick-17b-128e-instruct",
#         temperature=0.0,
#         groq_api_key=os.environ.get("GROQ_API_KEY")
    # )


# ---------------------------------------------------------
# Step 3: Memory (chat history)
# ---------------------------------------------------------
def get_memory():
    return ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

# ---------------------------------------------------------
# Step X: Rewrite follow-up question using chat history
# ---------------------------------------------------------
def rewrite_query_with_history(query: str, memory):
    """
    Convert follow-up question into standalone question.
    """

    if memory is None:
        return query

    chat_history = memory.chat_memory.messages

    if not chat_history:
        return query

    llm = get_llm()

    history_text = ""
    for msg in chat_history:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        history_text += f"{role}: {msg.content}\n"

    rewrite_prompt = f"""
Given the conversation below and the latest user question,
rewrite the question into a standalone question.

Conversation:
{history_text}

User question:
{query}

Standalone question:
"""

    try:
        rewritten = llm.invoke(rewrite_prompt).content
        if not rewritten:
            return query

        rewritten = rewritten.strip()
        if not rewritten:
            return query

        return rewritten

    except Exception:
        return query

# ---------------------------------------------------------
# Step 4: Main RAG pipeline
# ---------------------------------------------------------
def run_rag_pipeline(query: str, memory=None):
    """
    Full RAG flow:
    1. Retrieve candidates
    2. Rerank them
    3. Build context
    4. Generate answer
    """

    # ---- rewrite query using memory ----
    standalone_query = rewrite_query_with_history(query, memory)
    standalone_query = standalone_query or query


# ---- hybrid retrieval ----
    vector_ret, bm25_ret = get_hybrid_retriever()

    vector_docs = vector_ret.get_relevant_documents(standalone_query)
    bm25_docs = bm25_ret.get_relevant_documents(standalone_query)

# ---- merge + deduplicate ----
    seen = set()
    initial_docs = []

    for doc in vector_docs + bm25_docs:
        content = doc.page_content
        if content not in seen:
            seen.add(content)
            initial_docs.append(doc)

    # ---- reranking ----
    reranked_docs = rerank_documents(standalone_query, initial_docs, top_n=4)

    if not reranked_docs:
        return (
            "I could not find relevant medical information in the knowledge base.", []
        )
    # ---- build context ----
    context = "\n\n".join([doc.page_content for doc in reranked_docs])

    # ---- prompt ----
    prompt = get_prompt().format(context=context, question=standalone_query)

    # ---- LLM ----
    llm = get_llm()
    response = llm.invoke(prompt)

    if memory is not None:
        memory.chat_memory.add_user_message(query)
        memory.chat_memory.add_ai_message(response.content)

    return response.content, reranked_docs