# AI Resume Assistant (RAG Chatbot)

This project is a Retrieval-Augmented Generation (RAG) based chatbot that answers questions from resume data.

## Tech Stack
- FastAPI
- LangChain
- ChromaDB
- HuggingFace Embeddings
- Ollama (Local LLM)
- HTML, CSS, JavaScript

## Features
- Semantic search using embeddings
- Context-based answer generation
- Chat-style UI
- Structured responses (sentence + bullet points)

## How it works
1. Load document
2. Split into chunks
3. Convert to embeddings
4. Store in vector database
5. Retrieve relevant chunks
6. Generate answer using LLM

## Run Locally
```bash
uvicorn test:app --reload
