# Real Estate Advisory Agent using LangGraph and LangChain
import os
from typing import Dict, List, Any, Optional, TypedDict
from dataclasses import dataclass
from enum import Enum
import json
import asyncio
from datetime import datetime

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import SerpAPIWrapper

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor, ToolInvocation
from langgraph.checkpoint.sqlite import SqliteSaver

# Data Models
class InvestmentGoal(str, Enum):
    CASH_FLOW = "cash_flow"
    APPRECIATION = "appreciation"
    MIXED = "mixed"
    FLIP = "flip"
    COMMERCIAL = "commercial"

class RiskTolerance(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class PropertyType(str, Enum):
    SINGLE_FAMILY = "single_family"
    MULTI_FAMILY = "multi_family"
    COMMERCIAL = "commercial"
    CONDO = "condo"
    LAND = "land"

@dataclass
class UserProfile:
    investment_goal: InvestmentGoal
    budget_min: float
    budget_max: float
    risk_tolerance: RiskTolerance
    preferred_locations: List[str]
    property_types: List[PropertyType]
    experience_level: str  # beginner, intermediate, advanced
    timeline: str  # short_term, medium_term, long_term
    current_properties: int = 0

class PropertyAnalysis(BaseModel):
    address: str = Field(description="Property address")
    price: float = Field(description="Property price")
    estimated_rental_income: float = Field(description="Monthly rental income estimate")
    cap_rate: float = Field(description="Capitalization rate")
    cash_on_cash_return: float = Field(description="Cash on cash return percentage")
    roi_projection: float = Field(description="5-year ROI projection")
    risk_score: int = Field(description="Risk score 1-10 (10 being highest risk)")
    pros: List[str] = Field(description="Property advantages")
    cons: List[str] = Field(description="Property disadvantages")

class MarketInsight(BaseModel):
    location: str = Field(description="Market location")
    median_price: float = Field(description="Median property price")
    price_trend: str = Field(description="Price trend (increasing/decreasing/stable)")
    rental_yield: float = Field(description="Average rental yield")
    vacancy_rate: float = Field(description="Vacancy rate percentage")
    growth_factors: List[str] = Field(description="Key growth drivers")
    risks: List[str] = Field(description="Market risks")

class InvestmentRecommendation(BaseModel):
    strategy: str = Field(description="Recommended investment strategy")
    rationale: str = Field(description="Why this strategy is recommended")
    expected_returns: Dict[str, float] = Field(description="Expected returns breakdown")
    action_steps: List[str] = Field(description="Next steps to take")
    timeline: str = Field(description="Recommended timeline")

# State Management
class AgentState(TypedDict):
    user_profile: Optional[UserProfile]
    user_query: str
    messages: List[BaseMessage]
    market_data: Optional[Dict[str, Any]]
    property_analysis: Optional[PropertyAnalysis]
    market_insights: Optional[List[MarketInsight]]
    recommendations: Optional[List[InvestmentRecommendation]]
    next_action: str

# Real Estate Advisory Agent Class
class RealEstateAdvisoryAgent:
    def __init__(self, openai_api_key: str, serpapi_key: Optional[str] = None):
        self.llm = ChatOpenAI(
            model="gpt-4-turbo-preview",
            temperature=0.1,
            openai_api_key=openai_api_key
        )
        
        # Initialize search tools
        self.search_tool = DuckDuckGoSearchRun()
        if serpapi_key:
            self.serp_search = SerpAPIWrapper(serpapi_api_key=serpapi_key)
        
        # Initialize parsers
        self.property_parser = PydanticOutputParser(pydantic_object=PropertyAnalysis)
        self.market_parser = PydanticOutputParser(pydantic_object=MarketInsight)
        self.recommendation_parser = PydanticOutputParser(pydantic_object=InvestmentRecommendation)
        
        # Create the workflow graph
        self.graph = self._create_graph()
        
    def _create_graph(self) -> StateGraph:
        """Create the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("profile_analyzer", self.analyze_user_profile)
        workflow.add_node("market_researcher", self.research_market_data)
        workflow.add_node("property_analyzer", self.analyze_properties)
        workflow.add_node("recommendation_engine", self.generate_recommendations)
        workflow.add_node("response_synthesizer", self.synthesize_response)
        
        # Define the workflow
        workflow.set_entry_point("profile_analyzer")
        workflow.add_edge("profile_analyzer", "market_researcher")
        workflow.add_edge("market_researcher", "property_analyzer")
        workflow.add_edge("property_analyzer", "recommendation_engine")
        workflow.add_edge("recommendation_engine", "response_synthesizer")
        workflow.add_edge("response_synthesizer", END)
        
        return workflow.compile()
    
    async def analyze_user_profile(self, state: AgentState) -> Dict[str, Any]:
        """Analyze user requirements and extract profile information"""
        profile_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a real estate investment advisor. Analyze the user's query and extract their investment profile.
            
            Extract the following information:
            - Investment goals (cash_flow, appreciation, mixed, flip, commercial)
            - Budget range (min and max)
            - Risk tolerance (low, medium, high)
            - Preferred locations
            - Property types of interest
            - Experience level
            - Investment timeline
            
            If information is missing, make reasonable assumptions based on the context.
            Respond in JSON format matching the UserProfile structure."""),
            ("human", "{query}")
        ])
        
        chain = profile_prompt | self.llm
        result = await chain.ainvoke({"query": state["user_query"]})
        
        # Parse the profile (simplified for demo)
        # In production, you'd use proper JSON parsing with error handling
        try:
            profile_data = json.loads(result.content)
            user_profile = UserProfile(**profile_data)
        except:
            # Fallback to default profile
            user_profile = UserProfile(
                investment_goal=InvestmentGoal.MIXED,
                budget_min=100000,
                budget_max=500000,
                risk_tolerance=RiskTolerance.MEDIUM,
                preferred_locations=["general"],
                property_types=[PropertyType.SINGLE_FAMILY],
                experience_level="beginner",
                timeline="medium_term"
            )
        
        return {
            **state,
            "user_profile": user_profile,
            "next_action": "market_research"
        }
    
    async def research_market_data(self, state: AgentState) -> Dict[str, Any]:
        """Research current market conditions"""
        profile = state["user_profile"]
        locations = profile.preferred_locations
        
        market_insights = []
        
        for location in locations[:3]:  # Limit to 3 locations
            search_query = f"real estate market trends {location} 2024 investment opportunities"
            search_results = self.search_tool.run(search_query)
            
            market_prompt = ChatPromptTemplate.from_messages([
                ("system", f"""Analyze the real estate market data and provide insights.
                
                {self.market_parser.get_format_instructions()}
                
                Focus on:
                - Current market conditions
                - Price trends and forecasts
                - Rental market dynamics
                - Investment opportunities and risks
                """),
                ("human", f"Location: {location}\n\nMarket Data:\n{search_results}")
            ])
            
            chain = market_prompt | self.llm | self.market_parser
            try:
                market_insight = await chain.ainvoke({})
                market_insights.append(market_insight)
            except Exception as e:
                print(f"Error analyzing market for {location}: {e}")
                continue
        
        return {
            **state,
            "market_insights": market_insights,
            "next_action": "property_analysis"
        }
    
    async def analyze_properties(self, state: AgentState) -> Dict[str, Any]:
        """Analyze specific properties or property types"""
        profile = state["user_profile"]
        market_insights = state.get("market_insights", [])
        
        # For demo, we'll analyze a hypothetical property
        # In production, this would connect to MLS APIs, Zillow, etc.
        
        property_prompt = ChatPromptTemplate.from_messages([
            ("system", f"""You are a real estate investment analyzer. Based on the user profile and market data, 
            analyze investment properties and provide detailed financial analysis.
            
            {self.property_parser.get_format_instructions()}
            
            User Profile:
            - Investment Goal: {profile.investment_goal}
            - Budget: ${profile.budget_min:,} - ${profile.budget_max:,}
            - Risk Tolerance: {profile.risk_tolerance}
            - Preferred Locations: {', '.join(profile.preferred_locations)}
            - Property Types: {', '.join([pt.value for pt in profile.property_types])}
            
            Market Context: {json.dumps([insight.dict() for insight in market_insights], indent=2)}
            """),
            ("human", "Analyze a suitable investment property based on the user profile and market conditions.")
        ])
        
        chain = property_prompt | self.llm | self.property_parser
        try:
            property_analysis = await chain.ainvoke({})
        except Exception as e:
            print(f"Error in property analysis: {e}")
            property_analysis = None
        
        return {
            **state,
            "property_analysis": property_analysis,
            "next_action": "generate_recommendations"
        }
    
    async def generate_recommendations(self, state: AgentState) -> Dict[str, Any]:
        """Generate personalized investment recommendations"""
        profile = state["user_profile"]
        market_insights = state.get("market_insights", [])
        property_analysis = state.get("property_analysis")
        
        recommendation_prompt = ChatPromptTemplate.from_messages([
            ("system", f"""You are a senior real estate investment advisor. Generate comprehensive, 
            personalized investment recommendations based on the user's profile, market analysis, and property data.
            
            {self.recommendation_parser.get_format_instructions()}
            
            Provide specific, actionable recommendations that align with the user's:
            - Investment goals and timeline
            - Risk tolerance and budget
            - Experience level
            - Market conditions
            
            Include multiple strategies if appropriate.
            """),
            ("human", f"""
            User Profile: {profile.__dict__ if profile else "Not available"}
            
            Market Insights: {json.dumps([insight.dict() for insight in market_insights], indent=2) if market_insights else "Not available"}
            
            Property Analysis: {property_analysis.dict() if property_analysis else "Not available"}
            
            Generate personalized investment recommendations.
            """)
        ])
        
        chain = recommendation_prompt | self.llm | self.recommendation_parser
        try:
            recommendation = await chain.ainvoke({})
            recommendations = [recommendation]
        except Exception as e:
            print(f"Error generating recommendations: {e}")
            recommendations = []
        
        return {
            **state,
            "recommendations": recommendations,
            "next_action": "synthesize_response"
        }
    
    async def synthesize_response(self, state: AgentState) -> Dict[str, Any]:
        """Synthesize final response for the user"""
        profile = state.get("user_profile")
        market_insights = state.get("market_insights", [])
        property_analysis = state.get("property_analysis")
        recommendations = state.get("recommendations", [])
        
        synthesis_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a professional real estate investment advisor. Create a comprehensive, 
            easy-to-understand response that synthesizes all the analysis into actionable advice.
            
            Structure your response as:
            1. Executive Summary
            2. Market Analysis Summary
            3. Investment Recommendations
            4. Risk Assessment
            5. Next Steps
            
            Be specific, professional, and provide clear action items.
            """),
            ("human", f"""
            User Query: {state["user_query"]}
            
            Analysis Results:
            - User Profile: {profile.__dict__ if profile else "Not analyzed"}
            - Market Insights: {len(market_insights)} markets analyzed
            - Property Analysis: {"Completed" if property_analysis else "Not available"}
            - Recommendations: {len(recommendations)} strategies generated
            
            Create a comprehensive advisory response.
            """)
        ])
        
        chain = synthesis_prompt | self.llm
        response = await chain.ainvoke({})
        
        state["messages"].append(AIMessage(content=response.content))
        
        return {
            **state,
            "next_action": "complete"
        }
    
    async def get_advice(self, user_query: str) -> str:
        """Main method to get real estate investment advice"""
        initial_state = {
            "user_query": user_query,
            "messages": [HumanMessage(content=user_query)],
            "user_profile": None,
            "market_data": None,
            "property_analysis": None,
            "market_insights": None,
            "recommendations": None,
            "next_action": "start"
        }
        
        try:
            final_state = await self.graph.ainvoke(initial_state)
            return final_state["messages"][-1].content
        except Exception as e:
            return f"I encountered an error while analyzing your request: {str(e)}. Please try rephrasing your question."

# Usage Example and Testing
async def main():
    # Initialize the agent (you'll need to provide your API keys)
    agent = RealEstateAdvisoryAgent(
        openai_api_key="your-openai-api-key",
        serpapi_key="your-serpapi-key"  # Optional
    )
    
    # Example user queries
    test_queries = [
        "I'm looking to invest in rental properties in Austin, Texas. I have $300K to invest and want steady cash flow. I'm a beginner investor.",
        
        "I want to flip houses in Miami. My budget is $500K-800K and I'm willing to take moderate risks. What should I look for?",
        
        "I'm interested in commercial real estate investment in Denver. I have $1M budget and 5 years experience. What are the best opportunities?",
        
        "I want to invest in real estate for long-term appreciation. Budget is $200K-400K in Phoenix area. Low risk tolerance."
    ]
    
    # Test the agent
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*50}")
        print(f"TEST QUERY {i}: {query}")
        print(f"{'='*50}")
        
        try:
            advice = await agent.get_advice(query)
            print(f"\nADVICE:\n{advice}")
        except Exception as e:
            print(f"Error: {e}")
        
        print("\n" + "-"*50)

# Additional Utilities
class RealEstateCalculators:
    """Utility class for real estate calculations"""
    
    @staticmethod
    def calculate_cap_rate(net_operating_income: float, property_value: float) -> float:
        """Calculate capitalization rate"""
        return (net_operating_income / property_value) * 100
    
    @staticmethod
    def calculate_cash_on_cash_return(annual_cash_flow: float, initial_investment: float) -> float:
        """Calculate cash-on-cash return"""
        return (annual_cash_flow / initial_investment) * 100
    
    @staticmethod
    def calculate_1_percent_rule(monthly_rent: float, purchase_price: float) -> bool:
        """Check if property meets the 1% rule"""
        return monthly_rent >= (purchase_price * 0.01)
    
    @staticmethod
    def calculate_debt_service_coverage_ratio(net_operating_income: float, debt_service: float) -> float:
        """Calculate debt service coverage ratio"""
        return net_operating_income / debt_service

# Enhanced Features for Production
class EnhancedRealEstateAgent(RealEstateAdvisoryAgent):
    """Enhanced version with additional features"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calculators = RealEstateCalculators()
        self.user_sessions = {}  # In production, use a proper database
    
    def save_user_session(self, user_id: str, session_data: Dict[str, Any]):
        """Save user session for continuity"""
        self.user_sessions[user_id] = {
            "timestamp": datetime.now().isoformat(),
            "data": session_data
        }
    
    def load_user_session(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Load previous user session"""
        return self.user_sessions.get(user_id, {}).get("data")
    
    async def get_personalized_advice(self, user_id: str, query: str) -> str:
        """Get advice with user session continuity"""
        previous_session = self.load_user_session(user_id)
        
        if previous_session:
            # Incorporate previous context
            enhanced_query = f"Previous context: {previous_session.get('user_profile', {})}\n\nCurrent query: {query}"
            advice = await self.get_advice(enhanced_query)
        else:
            advice = await self.get_advice(query)
        
        # Save session for next time
        # In production, you'd save more comprehensive session data
        self.save_user_session(user_id, {"last_query": query, "timestamp": datetime.now().isoformat()})
        
        return advice

if __name__ == "__main__":
    # Run the example
    asyncio.run(main())