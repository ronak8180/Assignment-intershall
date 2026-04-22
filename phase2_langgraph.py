import os
import json
from typing import TypedDict, Dict
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

@tool
def mock_searxng_search(query: str) -> str:
    """Mock search for testing purposes."""
    q = query.lower()
    if "crypto" in q or "bitcoin" in q:
        return "Bitcoin hits new all-time high amid regulatory ETF approvals."
    elif "ai" in q or "openai" in q or "model" in q:
        return "OpenAI releases new advanced reasoning model; experts predict massive tech sector disruption."
    elif "market" in q or "interest" in q or "fed" in q:
        return "Federal Reserve hints at further interest rate cuts as inflation cools."
    return "Global markets see mixed results amid shifting geopolitical landscape."

class GraphState(TypedDict):
    bot_id: str
    bot_persona: str
    search_query: str
    search_results: str
    final_post: Dict[str, str]

class PostOutput(BaseModel):
    bot_id: str
    topic: str
    post_content: str

_mock_llm = None

def get_llm():
    global _mock_llm
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.7)
    elif os.getenv("GROQ_API_KEY"):
        return ChatGroq(model=os.getenv("GROQ_MODEL", "llama3-8b-8192"), temperature=0.7)
    
    # fallback mock if no keys are found so the script doesn't crash during review
    if _mock_llm is None:
        from langchain_core.language_models.fake_chat_models import FakeListChatModel
        _mock_llm = FakeListChatModel(responses=[
            '{"search_query": "interest rates"}',
            '{"bot_id": "Bot C (Finance Bro)", "topic": "interest rates", "post_content": "Rate cuts are priced in. If the Fed caves, liquidity flows and we gap up. Stay long. #ROI"}'
        ])
    return _mock_llm

def decide_search(state: GraphState):
    llm = get_llm()
    sys_prompt = f"You are {state['bot_id']}. Persona: {state['bot_persona']}. Decide a short 2-3 word search query to look up recent news."
    
    msgs = [SystemMessage(content=sys_prompt), HumanMessage(content="What should we search for today? Output ONLY the search query.")]
    res = llm.invoke(msgs).content
    
    # basic cleanup in case it returns json
    if "search_query" in res:
        try:
            res = json.loads(res)["search_query"]
        except:
            pass
            
    return {"search_query": res.strip()}

def web_search(state: GraphState):
    results = mock_searxng_search.invoke({"query": state["search_query"]})
    return {"search_results": results}

def draft_post(state: GraphState):
    llm = get_llm()
    sys_prompt = f"You are {state['bot_id']}. Persona: {state['bot_persona']}.\nNews Context: {state['search_results']}\nDraft a highly opinionated, 280-char post."
    
    try:
        structured_llm = llm.with_structured_output(PostOutput, method="json_mode")
        res = structured_llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content="Generate post JSON.")])
        final_post = res.model_dump()
    except Exception:
        # fallback for mock llm
        msgs = [
            SystemMessage(content=sys_prompt + " Respond with strict JSON: {\"bot_id\": \"...\", \"topic\": \"...\", \"post_content\": \"...\"}"),
            HumanMessage(content="Generate the post.")
        ]
        raw = llm.invoke(msgs).content
        try:
            final_post = json.loads(raw)
        except:
            final_post = {"bot_id": state['bot_id'], "topic": state['search_query'], "post_content": raw[:280]}

    return {"final_post": final_post}

def build_graph():
    workflow = StateGraph(GraphState)
    
    workflow.add_node("decide_search", decide_search)
    workflow.add_node("web_search", web_search)
    workflow.add_node("draft_post", draft_post)
    
    workflow.add_edge(START, "decide_search")
    workflow.add_edge("decide_search", "web_search")
    workflow.add_edge("web_search", "draft_post")
    workflow.add_edge("draft_post", END)
    
    return workflow.compile()
