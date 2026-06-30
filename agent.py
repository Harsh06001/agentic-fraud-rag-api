import json
import time
import uuid
from typing import TypedDict, Literal

from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

load_dotenv()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

class AgentState(TypedDict):
    question: str
    answer: str
    retrieved: bool
    confidence: float
    reasoning: str
    verified: bool
    trace: dict

def safe_json_parse(text: str, fallback: dict) -> dict:
    try:
        return json.loads(text)
    except Exception:
        return fallback

def router(state: AgentState) -> AgentState:
    state.setdefault("trace", {})
    prompt = f'''
Return valid JSON only.
Decide if the question requires fraud-policy document lookup.

JSON schema:
{{"requires_retrieval": true/false, "confidence": 0.0-1.0, "reason": "short reason"}}

Question: {state["question"]}
'''
    response = llm.invoke(prompt)
    decision = safe_json_parse(response.content, {
        "requires_retrieval": "policy" in state["question"].lower(),
        "confidence": 0.4,
        "reason": "Heuristic fallback"
    })
    state["retrieved"] = bool(decision.get("requires_retrieval", False))
    state["confidence"] = float(decision.get("confidence", 0.4))
    state["reasoning"] = decision.get("reason", "")
    state["trace"]["route"] = decision
    return state

def retrieve_and_answer(state: AgentState) -> AgentState:
    # TODO: Replace this placeholder with your FraudRAGPipeline.
    state.setdefault("trace", {})
    response = llm.invoke(f"Answer using fraud-policy knowledge when possible. Question: {state['question']}")
    state["answer"] = response.content
    state["trace"]["used_rag"] = True
    return state

def direct_answer(state: AgentState) -> AgentState:
    state.setdefault("trace", {})
    response = llm.invoke(state["question"])
    state["answer"] = response.content
    state["trace"]["used_rag"] = False
    return state

def verifier(state: AgentState) -> AgentState:
    state.setdefault("trace", {})
    prompt = f'''
Return valid JSON only.
Verify whether the answer is appropriate, grounded, and not hallucinated.
JSON schema: {{"verified": true/false, "reason": "short reason"}}
Question: {state["question"]}
Answer: {state["answer"]}
'''
    response = llm.invoke(prompt)
    verdict = safe_json_parse(response.content, {"verified": False, "reason": "Malformed verifier output"})
    state["verified"] = bool(verdict.get("verified", False))
    state["trace"]["verification"] = verdict
    if not state["verified"]:
        state["answer"] = "I cannot provide a confident answer based on verified policy information."
    return state

def should_retrieve(state: AgentState) -> Literal["retrieve", "direct"]:
    return "retrieve" if state["retrieved"] and state["confidence"] >= 0.6 else "direct"

workflow = StateGraph(AgentState)
workflow.add_node("router", router)
workflow.add_node("retrieve", retrieve_and_answer)
workflow.add_node("direct", direct_answer)
workflow.add_node("verify", verifier)
workflow.set_entry_point("router")
workflow.add_conditional_edges("router", should_retrieve, {"retrieve": "retrieve", "direct": "direct"})
workflow.add_edge("retrieve", "verify")
workflow.add_edge("direct", "verify")
workflow.add_edge("verify", END)
agent_graph = workflow.compile()

def course_agent_ask(question: str) -> dict:
    request_id = str(uuid.uuid4())
    start = time.time()
    result = agent_graph.invoke({
        "question": question,
        "answer": "",
        "retrieved": False,
        "confidence": 0.0,
        "reasoning": "",
        "verified": False,
        "trace": {"request_id": request_id},
    })
    return {
        "request_id": request_id,
        "answer": result["answer"],
        "retrieved": result["retrieved"],
        "confidence": result["confidence"],
        "reasoning": result["reasoning"],
        "verified": result["verified"],
        "latency_ms": int((time.time() - start) * 1000),
        "agent_trace": result["trace"],
    }
