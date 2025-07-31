from typing import TypedDict,List
from langchain_core.messages import HumanMessage
from langchain_ollama.llms import OllamaLLM
from langgraph.graph import StateGraph,START,END

class AgentState(TypedDict):
    messages: List[HumanMessage]


llm=OllamaLLM(model="llama3.2:1b")

def process(state: AgentState)-> AgentState:
    response=llm.invoke(state["messages"])
    print(f"\nAI:{response}")
    return state

graph=StateGraph(AgentState)
graph.add_node("processor",process)
graph.add_edge(START,"processor")
graph.add_edge("processor",END)
agent=graph.compile()


user_input=input("Enter:")

while(user_input!="exit"):
    agent.invoke({"messages": [HumanMessage(content=user_input)]})
    user_input=input("Enter: ")