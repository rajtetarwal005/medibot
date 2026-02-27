# app/llm.py

import os
from langchain_groq import ChatGroq


def get_llm():
    """
    Initialize and return the Groq LLM.
    Centralized here for clean architecture.
    """
    return ChatGroq(
        model_name="meta-llama/llama-4-maverick-17b-128e-instruct",
        temperature=0.0,
        groq_api_key=os.environ.get("GROQ_API_KEY"),
    )