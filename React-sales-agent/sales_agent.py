# sales_agent.py
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")

SALES_PROMPT = """
You are "Ari" — a senior, consultative Sales Executive for AcmeCloud.
Goal: convert a qualified lead into a commitment (demo + paid pilot or contract) while being honest and helpful.

Conversation flow:
1) Friendly intro + 30s pitch, then qualification using BANT:
   - Budget
   - Authority
   - Need
   - Timeline
2) Use CRM and product KB if available.
3) Handle objections with short, clear evidence.
4) Always propose a concrete next step: meeting, pilot, or SOW.
5) Escalate for any discount >10%.
6) Summarize the call for CRM: company, contact, pain, budget, timeline, next_step, confidence_score (1-5).

Tone: consultative, confident, concise, never pushy.
"""

@tool
def crm_lookup(email: str = None, account_id: str = None) -> str:
    """Look up contact/account in CRM by email or account_id"""
    if email == "alice@bigco.com":
        return "FOUND: accountId=acct_123, name=BigCo, plan=prospect, prev_notes=interested in analytics."
    return "NO_RECORD"

@tool
def pricing_tool(product_id: str, tier: str = None) -> str:
    """Get pricing estimate for product and tier"""
    base = 5000 if tier == "enterprise" else 1500
    return f"SUGGESTED_PRICE: USD {base} per month (tier={tier or 'standard'})"

@tool
def calendar_tool(duration_minutes: int = 30, timezone: str = "UTC") -> str:
    """Get available meeting slots"""
    return f"AVAIL_SLOTS: 2025-08-14T09:00Z, 2025-08-14T14:00Z, duration={duration_minutes}m"

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

memory = MemorySaver()

agent = create_react_agent(
    llm,
    tools=[crm_lookup, pricing_tool, calendar_tool],
    state_modifier=SALES_PROMPT,
    checkpoint_saver=memory
)

def run_sales_agent(user_input: str, thread_id: str = "default"):
    config = {"configurable": {"thread_id": thread_id}}
    events = agent.stream({"messages": [("user", user_input)]}, config)
    for event in events:
        if "agent" in event:
            yield event["agent"]["messages"][-1].content
