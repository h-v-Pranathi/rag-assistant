# Pranathi's RAG Assistant

A production-grade RAG (Retrieval Augmented Generation) system built from scratch.

## Features
- Smart document chunking with overlap
- Semantic search using embeddings
- ChromaDB vector database
- Long term memory across sessions
- Multi-document support (txt + PDF)
- Streamlit web UI

## Tech Stack
- Python, Groq API, ChromaDB
- SentenceTransformers, LangChain
- Streamlit, PyMuPDF

## Setup
1. Clone the repo
2. pip install -r requirements.txt
3. Create .env file with GROQ_API_KEY=your_key
4. Run: streamlit run app.py