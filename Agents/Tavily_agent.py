from typing import TypedDict, List, Dict
from langchain_ollama import OllamaLLM
from langgraph.graph import StateGraph, START, END
from langchain_tavily import TavilySearch
from langchain_core.messages import SystemMessage
from dotenv import load_dotenv
load_dotenv()

class SimpleResearchState(TypedDict):
    query: str
    search_results: List[Dict]
    analysis: str
    final_report: str

class SimpleTavilyAgent:

    def __init__(self, tavily_api_key: str):
        self.llm = OllamaLLM(model="llama3.2:1b")
        self.search_tool = TavilySearch(
            api_key=tavily_api_key,
            max_results=8,
            search_depth="advanced"
        )
        self.graph = self.build_graph()

    def build_graph(self):
        workflow = StateGraph(SimpleResearchState)

        workflow.add_node("search", self.search_node)
        workflow.add_node("analyze", self.analyze_node)
        workflow.add_node("synthesize", self.synthesize_node)
        workflow.add_edge(START, "search")
        workflow.add_edge("search", "analyze")
        workflow.add_edge("analyze", "synthesize")
        workflow.add_edge("synthesize", END)

        return workflow.compile()
    
    def search_node(self, state: SimpleResearchState) -> SimpleResearchState:
        """Search for information using Tavily"""
        query = state["query"]
        response = self.search_tool.invoke({"query": query})
        # Handle different possible response formats
        if isinstance(response, list):
            state["search_results"] = response
        elif isinstance(response, dict) and "results" in response:
            state["search_results"] = response["results"]
        else:
            # Fallback if response format is unexpected
            state["search_results"] = []
            print(f"Unexpected Tavily response format: {type(response)}")
        return state

    def analyze_node(self, state: SimpleResearchState) -> SimpleResearchState:
        """Analyze search results"""
        results = state["search_results"]
        
        if not results:
            state["analysis"] = "No search results available for analysis."
            return state
            
        content = "\n\n".join([
            f"Title: {r.get('title', 'No title')}\nContent: {r.get('content', 'No content')}" 
            for r in results
        ])
        
        prompt = f"""
        Analyze these search results for the query: "{state['query']}"
        
        {content}
        
        Provide key insights, themes, and important findings.
        """
        
        response = self.llm.invoke([SystemMessage(content=prompt)])
        # Fix: OllamaLLM returns a string directly, not an object with .content
        state["analysis"] = response
        return state

    def synthesize_node(self, state: SimpleResearchState) -> SimpleResearchState:
        """Create final report"""
        prompt = f"""
        Create a comprehensive research report for: "{state['query']}"
        
        Analysis: {state['analysis']}
        
        Include:
        1. Executive Summary
        2. Key Findings
        3. Conclusions
        4. Recommendations
        """
        
        response = self.llm.invoke([SystemMessage(content=prompt)])
        # Fix: OllamaLLM returns a string directly, not an object with .content
        state["final_report"] = response
        return state

    def research(self, query: str) -> str:
        """Execute research and return final report"""
        initial_state = {
            "query": query,
            "search_results": [],
            "analysis": "",
            "final_report": ""
        }
        
        final_state = self.graph.invoke(initial_state)
        return final_state["final_report"]

if __name__ == "__main__":
    agent = SimpleTavilyAgent(
        tavily_api_key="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"
    )
    
    try:
        report = agent.research("What are the benefits of renewable energy?")
        print("=" * 50)
        print("RESEARCH REPORT")
        print("=" * 50)
        print(report)
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()