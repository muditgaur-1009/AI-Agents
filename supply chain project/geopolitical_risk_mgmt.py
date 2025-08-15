from typing import TypedDict, List, Dict, Any, Optional
import json
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from enum import Enum

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool

# Data Models
class RiskLevel(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

@dataclass
class GeopoliticalEvent:
    event_id: str
    title: str
    description: str
    country: str
    region: str
    event_type: str  # trade_war, sanctions, political_instability, etc.
    severity: RiskLevel
    confidence: float
    impact_categories: List[str]
    timeline: str
    source: str
    timestamp: datetime

@dataclass
class SupplyChainImpact:
    affected_regions: List[str]
    affected_industries: List[str]
    risk_factors: List[str]
    mitigation_recommendations: List[str]
    estimated_impact_duration: str
    financial_impact_estimate: str

@dataclass
class RiskAssessment:
    overall_risk_level: RiskLevel
    confidence_score: float
    key_events: List[GeopoliticalEvent]
    supply_chain_impact: SupplyChainImpact
    trending_risks: List[str]
    recommended_actions: List[str]
    monitoring_priorities: List[str]

# State Management
class GeopoliticalRiskState(TypedDict):
    query: str
    news_data: List[Dict[str, Any]]
    processed_events: List[GeopoliticalEvent]
    risk_analysis: Optional[Dict[str, Any]]
    supply_chain_assessment: Optional[SupplyChainImpact]
    final_assessment: Optional[RiskAssessment]
    error_messages: List[str]
    iteration_count: int

# Tools
@tool
def search_geopolitical_news(query: str, days_back: int = 7) -> str:
    """Search for recent geopolitical news and events"""
    search = DuckDuckGoSearchRun()
    
    # Enhanced search queries for different risk categories
    risk_queries = [
        f"{query} trade war sanctions {days_back} days",
        f"{query} political instability protests {days_back} days", 
        f"{query} diplomatic tensions military {days_back} days",
        f"{query} economic sanctions embargo {days_back} days",
        f"{query} supply chain disruption geopolitical {days_back} days"
    ]
    
    results = []
    for search_query in risk_queries:
        try:
            result = search.run(search_query)
            results.append({
                "query": search_query,
                "results": result,
                "timestamp": datetime.now().isoformat()
            })
        except Exception as e:
            results.append({
                "query": search_query,
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            })
    
    return json.dumps(results, indent=2)

@tool
def get_historical_patterns(country: str, event_type: str) -> str:
    """Retrieve historical patterns for similar geopolitical events"""
    # This would typically connect to a historical database
    # For demo purposes, returning structured historical context
    
    historical_patterns = {
        "trade_war": {
            "average_duration": "18-24 months",
            "escalation_patterns": ["tariff_announcements", "retaliation", "negotiation", "resolution"],
            "supply_chain_impacts": ["increased_costs", "supplier_diversification", "inventory_buildup"],
            "recovery_timeline": "6-12 months post-resolution"
        },
        "sanctions": {
            "average_duration": "2-5 years",
            "escalation_patterns": ["initial_sanctions", "expanded_scope", "secondary_sanctions"],
            "supply_chain_impacts": ["supplier_replacement", "compliance_costs", "market_exit"],
            "recovery_timeline": "12-24 months post-lifting"
        },
        "political_instability": {
            "average_duration": "3-18 months",
            "escalation_patterns": ["protests", "government_response", "international_intervention"],
            "supply_chain_impacts": ["production_delays", "logistics_disruption", "security_costs"],
            "recovery_timeline": "3-9 months post-stabilization"
        }
    }
    
    pattern = historical_patterns.get(event_type, {})
    pattern["country"] = country
    pattern["analysis_date"] = datetime.now().isoformat()
    
    return json.dumps(pattern, indent=2)

# Agent Nodes
class GeopoliticalRiskAgent:
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4", temperature=0.1)
        self.search_tool = search_geopolitical_news
        self.historical_tool = get_historical_patterns
    
    def news_collector_node(self, state: GeopoliticalRiskState) -> GeopoliticalRiskState:
        """Collect and initial processing of geopolitical news"""
        
        try:
            # Search for geopolitical news
            news_results = self.search_tool.invoke({
                "query": state["query"],
                "days_back": 14
            })
            
            # Parse and structure the news data
            news_data = json.loads(news_results)
            
            state["news_data"] = news_data
            state["iteration_count"] = state.get("iteration_count", 0) + 1
            
        except Exception as e:
            state["error_messages"].append(f"News collection error: {str(e)}")
        
        return state
    
    def event_analyzer_node(self, state: GeopoliticalRiskState) -> GeopoliticalRiskState:
        """Analyze news data and extract structured geopolitical events"""
        
        analysis_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a geopolitical risk analyst. Analyze the provided news data and extract structured geopolitical events that could impact supply chains.

For each significant event, provide:
1. Event title and description
2. Countries/regions involved
3. Event type (trade_war, sanctions, political_instability, military_conflict, diplomatic_tension, economic_crisis)
4. Severity level (LOW, MEDIUM, HIGH, CRITICAL)
5. Confidence in assessment (0.0-1.0)
6. Potential supply chain impact categories
7. Estimated timeline/duration

Focus on events that could disrupt international trade, supply chains, or business operations.

Return your analysis as a JSON array of events."""),
            ("human", "Analyze this geopolitical news data: {news_data}")
        ])
        
        try:
            response = self.llm.invoke(
                analysis_prompt.format_messages(
                    news_data=json.dumps(state["news_data"], indent=2)
                )
            )
            
            # Parse the LLM response to extract events
            events_data = json.loads(response.content)
            
            processed_events = []
            for event_data in events_data:
                event = GeopoliticalEvent(
                    event_id=f"event_{len(processed_events)}_{datetime.now().timestamp()}",
                    title=event_data.get("title", ""),
                    description=event_data.get("description", ""),
                    country=event_data.get("country", ""),
                    region=event_data.get("region", ""),
                    event_type=event_data.get("event_type", ""),
                    severity=RiskLevel[event_data.get("severity", "MEDIUM")],
                    confidence=event_data.get("confidence", 0.5),
                    impact_categories=event_data.get("impact_categories", []),
                    timeline=event_data.get("timeline", ""),
                    source="news_analysis",
                    timestamp=datetime.now()
                )
                processed_events.append(event)
            
            state["processed_events"] = processed_events
            
        except Exception as e:
            state["error_messages"].append(f"Event analysis error: {str(e)}")
        
        return state
    
    def risk_assessor_node(self, state: GeopoliticalRiskState) -> GeopoliticalRiskState:
        """Assess overall risk levels and patterns"""
        
        risk_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a supply chain risk assessment specialist. Analyze the processed geopolitical events and provide:

1. Overall risk level assessment (LOW, MEDIUM, HIGH, CRITICAL)
2. Confidence score for the assessment
3. Key risk factors and their interactions
4. Trending risk patterns
5. Risk escalation indicators
6. Geographic risk distribution
7. Industry-specific impacts

Consider factors like:
- Event severity and frequency
- Geographic concentration of risks
- Historical patterns and precedents
- Cascading effect potential
- Timeline and duration estimates

Return your assessment as structured JSON."""),
            ("human", "Assess risks based on these events: {events}")
        ])
        
        try:
            events_summary = [asdict(event) for event in state["processed_events"]]
            
            response = self.llm.invoke(
                risk_prompt.format_messages(
                    events=json.dumps(events_summary, default=str, indent=2)
                )
            )
            
            state["risk_analysis"] = json.loads(response.content)
            
        except Exception as e:
            state["error_messages"].append(f"Risk assessment error: {str(e)}")
        
        return state
    
    def supply_chain_impact_node(self, state: GeopoliticalRiskState) -> GeopoliticalRiskState:
        """Analyze specific supply chain impacts and mitigation strategies"""
        
        impact_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a supply chain impact analyst. Based on the geopolitical events and risk analysis, provide:

1. Affected regions and trade routes
2. Impacted industries and sectors
3. Specific risk factors for supply chains
4. Mitigation recommendations
5. Estimated impact duration
6. Financial impact estimates
7. Alternative sourcing recommendations
8. Timeline for implementing mitigations

Focus on actionable insights that supply chain managers can use to prepare for and respond to these geopolitical risks.

Return as structured JSON with clear categorization."""),
            ("human", """Events: {events}
Risk Analysis: {risk_analysis}

Provide supply chain impact assessment.""")
        ])
        
        try:
            response = self.llm.invoke(
                impact_prompt.format_messages(
                    events=json.dumps([asdict(e) for e in state["processed_events"]], default=str),
                    risk_analysis=json.dumps(state.get("risk_analysis", {}))
                )
            )
            
            impact_data = json.loads(response.content)
            
            supply_chain_impact = SupplyChainImpact(
                affected_regions=impact_data.get("affected_regions", []),
                affected_industries=impact_data.get("affected_industries", []),
                risk_factors=impact_data.get("risk_factors", []),
                mitigation_recommendations=impact_data.get("mitigation_recommendations", []),
                estimated_impact_duration=impact_data.get("estimated_impact_duration", "Unknown"),
                financial_impact_estimate=impact_data.get("financial_impact_estimate", "Not specified")
            )
            
            state["supply_chain_assessment"] = supply_chain_impact
            
        except Exception as e:
            state["error_messages"].append(f"Supply chain impact analysis error: {str(e)}")
        
        return state
    
    def synthesis_node(self, state: GeopoliticalRiskState) -> GeopoliticalRiskState:
        """Synthesize all analysis into final risk assessment"""
        
        try:
            # Determine overall risk level
            event_severities = [event.severity.value for event in state["processed_events"]]
            if event_severities:
                max_severity = max(event_severities)
                overall_risk = RiskLevel(max_severity)
            else:
                overall_risk = RiskLevel.LOW
            
            # Calculate confidence score
            confidences = [event.confidence for event in state["processed_events"]]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.5
            
            # Extract trending risks
            risk_analysis = state.get("risk_analysis", {})
            trending_risks = risk_analysis.get("trending_patterns", [])
            
            # Generate recommendations
            recommendations = []
            if state["supply_chain_assessment"]:
                recommendations.extend(state["supply_chain_assessment"].mitigation_recommendations)
            
            # Set monitoring priorities
            monitoring_priorities = [event.country for event in state["processed_events"] 
                                   if event.severity.value >= RiskLevel.MEDIUM.value]
            
            final_assessment = RiskAssessment(
                overall_risk_level=overall_risk,
                confidence_score=avg_confidence,
                key_events=state["processed_events"][:5],  # Top 5 events
                supply_chain_impact=state["supply_chain_assessment"],
                trending_risks=trending_risks,
                recommended_actions=recommendations,
                monitoring_priorities=list(set(monitoring_priorities))
            )
            
            state["final_assessment"] = final_assessment
            
        except Exception as e:
            state["error_messages"].append(f"Synthesis error: {str(e)}")
        
        return state

# Graph Construction
def create_geopolitical_risk_graph():
    """Create the LangGraph workflow for geopolitical risk prediction"""
    
    # Initialize the agent
    agent = GeopoliticalRiskAgent()
    
    # Create the graph
    workflow = StateGraph(GeopoliticalRiskState)
    
    # Add nodes
    workflow.add_node("news_collector", agent.news_collector_node)
    workflow.add_node("event_analyzer", agent.event_analyzer_node)
    workflow.add_node("risk_assessor", agent.risk_assessor_node)
    workflow.add_node("supply_chain_impact", agent.supply_chain_impact_node)
    workflow.add_node("synthesis", agent.synthesis_node)
    
    # Define the flow
    workflow.set_entry_point("news_collector")
    workflow.add_edge("news_collector", "event_analyzer")
    workflow.add_edge("event_analyzer", "risk_assessor")
    workflow.add_edge("risk_assessor", "supply_chain_impact")
    workflow.add_edge("supply_chain_impact", "synthesis")
    workflow.add_edge("synthesis", END)
    
    return workflow.compile()

# Usage Example
def run_geopolitical_risk_analysis(query: str):
    """Run the geopolitical risk analysis for a given query"""
    
    # Create the graph
    app = create_geopolitical_risk_graph()
    
    # Initial state
    initial_state = GeopoliticalRiskState(
        query=query,
        news_data=[],
        processed_events=[],
        risk_analysis=None,
        supply_chain_assessment=None,
        final_assessment=None,
        error_messages=[],
        iteration_count=0
    )
    
    # Run the analysis
    result = app.invoke(initial_state)
    
    return result

# Example usage and testing
if __name__ == "__main__":
    # Example query
    query = "China US trade tensions semiconductor supply chain 2024"
    
    print(f"Running geopolitical risk analysis for: {query}")
    result = run_geopolitical_risk_analysis(query)
    
    # Display results
    if result["final_assessment"]:
        assessment = result["final_assessment"]
        print(f"\n=== GEOPOLITICAL RISK ASSESSMENT ===")
        print(f"Overall Risk Level: {assessment.overall_risk_level.name}")
        print(f"Confidence Score: {assessment.confidence_score:.2f}")
        print(f"Key Events Found: {len(assessment.key_events)}")
        
        if assessment.supply_chain_impact:
            print(f"\nSupply Chain Impact:")
            print(f"- Affected Regions: {', '.join(assessment.supply_chain_impact.affected_regions)}")
            print(f"- Affected Industries: {', '.join(assessment.supply_chain_impact.affected_industries)}")
            print(f"- Impact Duration: {assessment.supply_chain_impact.estimated_impact_duration}")
        
        print(f"\nRecommended Actions:")
        for action in assessment.recommended_actions[:3]:
            print(f"- {action}")
            
        print(f"\nMonitoring Priorities: {', '.join(assessment.monitoring_priorities)}")
    
    if result["error_messages"]:
        print(f"\nErrors encountered: {result['error_messages']}")