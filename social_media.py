import asyncio
from typing import Dict, Any

from langchain.prompts import PromptTemplate
from langchain.schema import HumanMessage, AIMessage
from langchain_community.llms import Ollama  # you can replace with OpenAI, Groq, Gemini
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent
from langchain.agents import Tool

# --- Define Tools ---
def hashtag_generator(topic: str) -> str:
    """Generate hashtags for a given topic"""
    hashtags = {
        "AI": "#AI #MachineLearning #FutureTech",
        "Productivity": "#Productivity #WorkSmart #Efficiency",
        "Motivation": "#Motivation #Inspiration #Growth"
    }
    return hashtags.get(topic, f"#{topic.replace(' ', '')} #Trending")

def sentiment_analyzer(text: str) -> str:
    """Dummy sentiment analysis"""
    if any(word in text.lower() for word in ["good", "great", "love", "amazing"]):
        return "Positive"
    elif any(word in text.lower() for word in ["bad", "hate", "terrible"]):
        return "Negative"
    else:
        return "Neutral"

tools = [
    Tool(
        name="Hashtag Generator",
        func=hashtag_generator,
        description="Use this to create trending hashtags for a given topic."
    ),
    Tool(
        name="Sentiment Analyzer",
        func=sentiment_analyzer,
        description="Analyzes the sentiment of generated content."
    )
]

# --- Define LLM ---
llm = Ollama(model="llama3")  # or "mistral" / "gemma"

# --- Create ReAct Agent ---
agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt="You are a Social Media Content Creator Agent. "
           "Generate engaging posts (tweets, LinkedIn updates, Instagram captions) "
           "based on user requests. Use the tools when needed."
)

# --- Graph Execution ---
async def run_agent(user_query: str):
    result = await agent.ainvoke({"messages": [HumanMessage(content=user_query)]})
    return result["messages"][-1].content

# --- Test Run ---
if __name__ == "__main__":
    query = "Write me a tweet about AI and productivity"
    final_response = asyncio.run(run_agent(query))
    print("🤖 Agent Output:\n", final_response)