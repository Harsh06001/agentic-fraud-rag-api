from fastapi import FastAPI
from pydantic import BaseModel
from agent import course_agent_ask

app = FastAPI(title="Agentic Fraud RAG API", version="1.0.0")

class Query(BaseModel):
    question: str

@app.get("/")
async def root():
    return {"message": "Agentic Fraud RAG API running"}

@app.post("/agent")
async def agent_endpoint(query: Query):
    result = course_agent_ask(query.question)
    return {"status": "success", "question": query.question, **result}
