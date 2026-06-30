# Agentic Fraud RAG API

A production-style Agentic RAG API for fraud-policy question answering. The system uses a router agent to decide whether retrieval is needed, answers either through RAG or a direct LLM path, and verifies the final answer before returning a structured API response.

## Features
- Router agent for retrieval decisions
- RAG path for domain-specific fraud-policy answers
- Direct LLM path for general questions
- Verification agent for grounding and hallucination checks
- FastAPI backend with trace, confidence, request ID, and latency

## Architecture
```text
User Query → Router Agent → Retrieval Agent / Direct Agent → Verification Agent → API Response
```

## Tech Stack
Python, FastAPI, LangGraph, LangChain, OpenAI, FAISS/Chroma/Qdrant, Uvicorn

## Setup
```bash
conda create -n fraud-rag python=3.11 -y
conda activate fraud-rag
pip install -r requirements.txt
cp .env.example .env
```

Add your API key to `.env`:
```text
OPENAI_API_KEY=your_api_key_here
```

## Run
```bash
uvicorn main:app --reload
```

## Disclaimer
Educational portfolio project only. Not legal, compliance, or financial advice.
