import streamlit as st
from dotenv import load_dotenv

from app.rag_chain import run_rag_pipeline, get_memory

# ---------------------------------------------------------
# Load environment variables
# ---------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------
# Streamlit page config
# ---------------------------------------------------------
st.set_page_config(
    page_title="MediBot - Medical Assistant",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 MediBot - AI Medical Assistant")

# ---------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------
if "memory" not in st.session_state:
    st.session_state.memory = get_memory()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------
# Display previous messages
# ---------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------------------------------------------------
# User input
# ---------------------------------------------------------
user_query = st.chat_input("Ask your medical question...")

# ---------------------------------------------------------
# IMPORTANT: Only run when user enters something
# ---------------------------------------------------------
if user_query:
    # Show user message
    with st.chat_message("user"):
        st.markdown(user_query)

    st.session_state.messages.append(
        {"role": "user", "content": user_query}
    )

    # Generate assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer, source_docs = run_rag_pipeline(
                    user_query,
                    memory=st.session_state.memory
                )

                # Safety fallback
                if not answer:
                    answer = "I could not generate a proper medical answer."

                st.markdown(answer)

                # Optional: show sources
                with st.expander("📚 Source Chunks"):
                    for i, doc in enumerate(source_docs, 1):
                        st.markdown(f"**Source {i}:**")
                        st.write(doc.page_content[:500] + "...")

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )

            except Exception as e:
                st.error(f"Error: {str(e)}")