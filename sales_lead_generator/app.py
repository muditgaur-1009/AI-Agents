from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_ollama.llms import OllamaLLM
from pydantic import BaseModel, Field
from typing import TypedDict, List, Optional, Dict, Any
import asyncio
import aiohttp
from datetime import datetime
import logging

# State Management
class LeadGenState(TypedDict):
    messages: List[BaseMessage]
    search_query: str
    target_criteria: Dict[str, Any]
    raw_data: List[Dict]
    enriched_leads: List[Dict]
    validated_leads: List[Dict]
    final_output: List[Dict]
    current_agent: str
    errors: List[str]
    iteration_count: int

# Data Models
class LeadCriteria(BaseModel):
    """Define target lead criteria"""
    industry: Optional[List[str]] = None
    company_size: Optional[str] = None
    job_titles: Optional[List[str]] = None
    location: Optional[str] = None
    technologies: Optional[List[str]] = None
    funding_stage: Optional[str] = None
    keywords: Optional[List[str]] = None

class Lead(BaseModel):
    """Lead data structure"""
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    job_title: Optional[str] = None
    company: Optional[str] = None
    company_size: Optional[str] = None
    industry: Optional[str] = None
    location: Optional[str] = None
    linkedin_url: Optional[str] = None
    company_website: Optional[str] = None
    technologies: Optional[List[str]] = None
    funding_info: Optional[Dict] = None
    lead_score: Optional[float] = None
    source: Optional[str] = None
    scraped_at: datetime = Field(default_factory=datetime.now)

# Agent Classes
class CoordinatorAgent:
    """Master agent that coordinates the entire lead generation process"""
    
    def __init__(self, llm):
        self.llm = llm
        
    async def execute(self, state: LeadGenState) -> LeadGenState:
        """Coordinate the lead generation workflow"""
        try:
            # Analyze the request and create execution plan
            criteria = state.get("target_criteria", {})
            
            # Determine next agent based on current state
            if not state.get("raw_data"):
                state["current_agent"] = "research"
            elif not state.get("enriched_leads"):
                state["current_agent"] = "enrichment"
            elif not state.get("validated_leads"):
                state["current_agent"] = "validation"
            else:
                state["current_agent"] = "output"
                
            state["iteration_count"] = state.get("iteration_count", 0) + 1
            
            # Add coordination message
            coord_msg = HumanMessage(
                content=f"Coordinating step {state['iteration_count']}: Moving to {state['current_agent']} agent"
            )
            state["messages"].append(coord_msg)
            
            return state
            
        except Exception as e:
            state["errors"].append(f"Coordinator error: {str(e)}")
            return state

class ResearchAgent:
    """Agent responsible for discovering and researching potential leads"""
    
    def __init__(self, llm):
        self.llm = llm
        
    async def execute(self, state: LeadGenState) -> LeadGenState:
        """Research and discover potential leads based on criteria"""
        try:
            criteria = state.get("target_criteria", {})
            
            # Generate search strategies based on criteria
            research_sources = self._plan_research_strategy(criteria)
            
            # Execute research across multiple sources
            raw_leads = []
            for source in research_sources:
                source_leads = await self._research_source(source, criteria)
                raw_leads.extend(source_leads)
            
            state["raw_data"] = raw_leads
            
            research_msg = HumanMessage(
                content=f"Research completed: Found {len(raw_leads)} potential leads from {len(research_sources)} sources"
            )
            state["messages"].append(research_msg)
            
            return state
            
        except Exception as e:
            state["errors"].append(f"Research error: {str(e)}")
            return state
    
    def _plan_research_strategy(self, criteria: Dict) -> List[str]:
        """Plan which sources to research based on criteria"""
        sources = []
        
        if criteria.get("industry"):
            sources.append("industry_directories")
            sources.append("trade_publications")
            
        if criteria.get("technologies"):
            sources.append("github_repos")
            sources.append("tech_blogs")
            
        if criteria.get("funding_stage"):
            sources.append("crunchbase")
            sources.append("angellist")
            
        # Always include these general sources
        sources.extend(["company_websites", "business_directories"])
        
        return sources
    
    async def _research_source(self, source: str, criteria: Dict) -> List[Dict]:
        """Research a specific source for leads"""
        # Implement source-specific research logic
        leads = []
        
        if source == "company_websites":
            leads = await self._scrape_company_websites(criteria)
        elif source == "crunchbase":
            leads = await self._search_crunchbase(criteria)
        elif source == "business_directories":
            leads = await self._search_directories(criteria)
        # Add more source handlers
        
        return leads
    
    async def _scrape_company_websites(self, criteria: Dict) -> List[Dict]:
        """Scrape company websites for contact information"""
        # Implementation for website scraping
        return []
    
    async def _search_crunchbase(self, criteria: Dict) -> List[Dict]:
        """Search Crunchbase for company and people data"""
        # Implementation for Crunchbase API/scraping
        return []
    
    async def _search_directories(self, criteria: Dict) -> List[Dict]:
        """Search business directories"""
        # Implementation for directory searches
        return []

class ScrapingAgent:
    """Agent specialized in web scraping and data extraction"""
    
    def __init__(self, llm):
        self.llm = llm
        
    async def execute(self, state: LeadGenState) -> LeadGenState:
        """Extract detailed information from discovered sources"""
        try:
            raw_data = state.get("raw_data", [])
            scraped_leads = []
            
            for lead_source in raw_data:
                enriched_data = await self._scrape_lead_details(lead_source)
                if enriched_data:
                    scraped_leads.append(enriched_data)
            
            state["enriched_leads"] = scraped_leads
            
            scrape_msg = HumanMessage(
                content=f"Scraping completed: Extracted details for {len(scraped_leads)} leads"
            )
            state["messages"].append(scrape_msg)
            
            return state
            
        except Exception as e:
            state["errors"].append(f"Scraping error: {str(e)}")
            return state
    
    async def _scrape_lead_details(self, lead_source: Dict) -> Dict:
        """Scrape detailed information for a specific lead"""
        # Implement detailed scraping logic
        return {}

class EnrichmentAgent:
    """Agent that enriches lead data with additional information"""
    
    def __init__(self, llm):
        self.llm = llm
        
    async def execute(self, state: LeadGenState) -> LeadGenState:
        """Enrich leads with additional data and intelligence"""
        try:
            raw_leads = state.get("raw_data", [])
            enriched_leads = []
            
            for lead in raw_leads:
                enriched_lead = await self._enrich_lead(lead)
                enriched_leads.append(enriched_lead)
            
            state["enriched_leads"] = enriched_leads
            
            enrich_msg = HumanMessage(
                content=f"Enrichment completed: Enhanced {len(enriched_leads)} leads with additional data"
            )
            state["messages"].append(enrich_msg)
            
            return state
            
        except Exception as e:
            state["errors"].append(f"Enrichment error: {str(e)}")
            return state
    
    async def _enrich_lead(self, lead: Dict) -> Dict:
        """Enrich a single lead with additional information"""
        enriched = lead.copy()
        
        # Find contact information
        if not enriched.get("email"):
            enriched["email"] = await self._find_email(lead)
            
        # Enhance company information
        if enriched.get("company"):
            company_data = await self._get_company_data(enriched["company"])
            enriched.update(company_data)
        
        # Calculate lead score
        enriched["lead_score"] = self._calculate_lead_score(enriched)
        
        return enriched
    
    async def _find_email(self, lead: Dict) -> Optional[str]:
        """Find email address for the lead"""
        # Implement email discovery logic
        return None
    
    async def _get_company_data(self, company_name: str) -> Dict:
        """Get additional company information"""
        # Implement company data enrichment
        return {}
    
    def _calculate_lead_score(self, lead: Dict) -> float:
        """Calculate a lead quality score"""
        score = 0.0
        
        # Score based on completeness
        if lead.get("email"):
            score += 30
        if lead.get("phone"):
            score += 20
        if lead.get("company_size"):
            score += 15
        if lead.get("technologies"):
            score += 10
        
        # Score based on relevance (implement your scoring logic)
        
        return min(score, 100.0)

class ValidationAgent:
    """Agent that validates and cleans lead data"""
    
    def __init__(self, llm):
        self.llm = llm
        
    async def execute(self, state: LeadGenState) -> LeadGenState:
        """Validate and clean lead data"""
        try:
            enriched_leads = state.get("enriched_leads", [])
            validated_leads = []
            
            for lead in enriched_leads:
                if await self._validate_lead(lead):
                    cleaned_lead = self._clean_lead_data(lead)
                    validated_leads.append(cleaned_lead)
            
            state["validated_leads"] = validated_leads
            
            validate_msg = HumanMessage(
                content=f"Validation completed: {len(validated_leads)} leads passed validation"
            )
            state["messages"].append(validate_msg)
            
            return state
            
        except Exception as e:
            state["errors"].append(f"Validation error: {str(e)}")
            return state
    
    async def _validate_lead(self, lead: Dict) -> bool:
        """Validate a single lead"""
        # Email validation
        if lead.get("email") and not self._is_valid_email(lead["email"]):
            return False
        
        # Required fields check
        required_fields = ["first_name", "last_name", "company"]
        if not all(lead.get(field) for field in required_fields):
            return False
        
        # Duplicate check
        if await self._is_duplicate(lead):
            return False
        
        return True
    
    def _is_valid_email(self, email: str) -> bool:
        """Validate email format"""
        import re
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        return re.match(pattern, email) is not None
    
    async def _is_duplicate(self, lead: Dict) -> bool:
        """Check if lead is a duplicate"""
        # Implement duplicate detection logic
        return False
    
    def _clean_lead_data(self, lead: Dict) -> Dict:
        """Clean and standardize lead data"""
        cleaned = lead.copy()
        
        # Standardize names
        if cleaned.get("first_name"):
            cleaned["first_name"] = cleaned["first_name"].strip().title()
        if cleaned.get("last_name"):
            cleaned["last_name"] = cleaned["last_name"].strip().title()
        
        # Clean company name
        if cleaned.get("company"):
            cleaned["company"] = cleaned["company"].strip()
        
        # Standardize job titles
        if cleaned.get("job_title"):
            cleaned["job_title"] = self._standardize_job_title(cleaned["job_title"])
        
        return cleaned
    
    def _standardize_job_title(self, title: str) -> str:
        """Standardize job title format"""
        # Implement job title standardization
        return title.strip().title()

class ContactFinderAgent:
    """Agent specialized in finding contact information"""
    
    def __init__(self, llm):
        self.llm = llm
        
    async def execute(self, state: LeadGenState) -> LeadGenState:
        """Find missing contact information"""
        try:
            validated_leads = state.get("validated_leads", [])
            completed_leads = []
            
            for lead in validated_leads:
                enhanced_lead = await self._enhance_contact_info(lead)
                completed_leads.append(enhanced_lead)
            
            state["final_output"] = completed_leads
            
            contact_msg = HumanMessage(
                content=f"Contact finding completed: Enhanced contact info for {len(completed_leads)} leads"
            )
            state["messages"].append(contact_msg)
            
            return state
            
        except Exception as e:
            state["errors"].append(f"Contact finder error: {str(e)}")
            return state
    
    async def _enhance_contact_info(self, lead: Dict) -> Dict:
        """Find additional contact information"""
        enhanced = lead.copy()
        
        # Find email if missing
        if not enhanced.get("email") and enhanced.get("company"):
            email = await self._guess_email(enhanced)
            if email:
                enhanced["email"] = email
        
        # Find phone number
        if not enhanced.get("phone"):
            phone = await self._find_phone(enhanced)
            if phone:
                enhanced["phone"] = phone
        
        return enhanced
    
    async def _guess_email(self, lead: Dict) -> Optional[str]:
        """Attempt to guess email based on name and company"""
        # Implement email guessing logic
        return None
    
    async def _find_phone(self, lead: Dict) -> Optional[str]:
        """Find phone number for the lead"""
        # Implement phone finding logic
        return None

class OutputAgent:
    """Agent that formats and delivers final results"""
    
    def __init__(self, llm):
        self.llm = llm
        
    async def execute(self, state: LeadGenState) -> LeadGenState:
        """Format and deliver final lead list"""
        try:
            final_leads = state.get("final_output", [])
            
            # Format leads according to requirements
            formatted_leads = self._format_leads(final_leads)
            
            # Generate summary report
            summary = self._generate_summary(formatted_leads)
            
            state["final_output"] = {
                "leads": formatted_leads,
                "summary": summary,
                "total_count": len(formatted_leads),
                "generated_at": datetime.now().isoformat()
            }
            
            output_msg = HumanMessage(
                content=f"Output completed: Delivered {len(formatted_leads)} qualified leads"
            )
            state["messages"].append(output_msg)
            
            return state
            
        except Exception as e:
            state["errors"].append(f"Output error: {str(e)}")
            return state
    
    def _format_leads(self, leads: List[Dict]) -> List[Dict]:
        """Format leads for final output"""
        formatted = []
        
        for lead in leads:
            formatted_lead = {
                "contact_info": {
                    "first_name": lead.get("first_name"),
                    "last_name": lead.get("last_name"),
                    "email": lead.get("email"),
                    "phone": lead.get("phone"),
                    "linkedin_url": lead.get("linkedin_url")
                },
                "professional_info": {
                    "job_title": lead.get("job_title"),
                    "company": lead.get("company"),
                    "company_size": lead.get("company_size"),
                    "industry": lead.get("industry"),
                    "location": lead.get("location")
                },
                "metadata": {
                    "lead_score": lead.get("lead_score"),
                    "source": lead.get("source"),
                    "scraped_at": lead.get("scraped_at"),
                    "technologies": lead.get("technologies")
                }
            }
            formatted.append(formatted_lead)
        
        return formatted
    
    def _generate_summary(self, leads: List[Dict]) -> Dict:
        """Generate summary statistics"""
        if not leads:
            return {"message": "No leads found"}
        
        # Calculate statistics
        total_leads = len(leads)
        with_email = sum(1 for lead in leads if lead["contact_info"].get("email"))
        with_phone = sum(1 for lead in leads if lead["contact_info"].get("phone"))
        avg_score = sum(lead["metadata"].get("lead_score", 0) for lead in leads) / total_leads
        
        return {
            "total_leads": total_leads,
            "contact_completion": {
                "with_email": with_email,
                "with_phone": with_phone,
                "email_rate": round(with_email / total_leads * 100, 2),
                "phone_rate": round(with_phone / total_leads * 100, 2)
            },
            "average_lead_score": round(avg_score, 2),
            "data_quality": "High" if avg_score > 70 else "Medium" if avg_score > 50 else "Low"
        }

# Main Lead Generation Workflow
class LeadGenerationWorkflow:
    """Main workflow orchestrator"""
    
    def __init__(self):
        self.llm =OllamaLLM(model="llama3.2:1b",temperature=0.1)
        self.agents = {
            "coordinator": CoordinatorAgent(self.llm),
            "research": ResearchAgent(self.llm),
            "scraping": ScrapingAgent(self.llm),
            "enrichment": EnrichmentAgent(self.llm),
            "validation": ValidationAgent(self.llm),
            "contact_finder": ContactFinderAgent(self.llm),
            "output": OutputAgent(self.llm)
        }
        
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow"""
        
        def should_continue(state: LeadGenState) -> str:
            """Determine next step in workflow"""
            current_agent = state.get("current_agent", "coordinator")
            
            # Check for errors
            if state.get("errors") and len(state["errors"]) > 3:
                return "output"
            
            # Check iteration limit
            if state.get("iteration_count", 0) > 10:
                return "output"
            
            # Route based on current agent and data availability
            if current_agent == "coordinator":
                return "research"
            elif current_agent == "research" and state.get("raw_data"):
                return "enrichment"
            elif current_agent == "enrichment" and state.get("enriched_leads"):
                return "validation"
            elif current_agent == "validation" and state.get("validated_leads"):
                return "contact_finder"
            elif current_agent == "contact_finder":
                return "output"
            else:
                return "coordinator"
        
        # Build the graph
        workflow = StateGraph(LeadGenState)
        
        # Add agent nodes
        workflow.add_node("coordinator", lambda state: asyncio.run(self.agents["coordinator"].execute(state)))
        workflow.add_node("research", lambda state: asyncio.run(self.agents["research"].execute(state)))
        workflow.add_node("enrichment", lambda state: asyncio.run(self.agents["enrichment"].execute(state)))
        workflow.add_node("validation", lambda state: asyncio.run(self.agents["validation"].execute(state)))
        workflow.add_node("contact_finder", lambda state: asyncio.run(self.agents["contact_finder"].execute(state)))
        workflow.add_node("output", lambda state: asyncio.run(self.agents["output"].execute(state)))
        
        # Set entry point
        workflow.set_entry_point("coordinator")
        
        # Add conditional edges
        workflow.add_conditional_edges("coordinator", should_continue)
        workflow.add_conditional_edges("research", should_continue)
        workflow.add_conditional_edges("enrichment", should_continue)
        workflow.add_conditional_edges("validation", should_continue)
        workflow.add_conditional_edges("contact_finder", should_continue)
        
        # End at output
        workflow.add_edge("output", END)
        
        return workflow.compile()
    
    async def generate_leads(self, criteria: LeadCriteria) -> Dict[str, Any]:
        """Generate leads based on criteria"""
        
        # Initialize state
        initial_state = LeadGenState(
            messages=[HumanMessage(content=f"Starting lead generation with criteria: {criteria.dict()}")],
            search_query="",
            target_criteria=criteria.dict(),
            raw_data=[],
            enriched_leads=[],
            validated_leads=[],
            final_output=[],
            current_agent="coordinator",
            errors=[],
            iteration_count=0
        )
        
        # Execute workflow
        result = await self.workflow.ainvoke(initial_state)
        
        return result["final_output"]

# Usage Example
async def main():
    """Example usage of the lead generation system"""
    
    # Define search criteria
    criteria = LeadCriteria(
        industry=["SaaS", "Technology"],
        job_titles=["CTO", "VP Engineering", "Head of Product"],
        company_size="50-200",
        location="San Francisco Bay Area",
        technologies=["Python", "React", "AWS"]
    )
    
    # Initialize workflow
    lead_gen = LeadGenerationWorkflow()
    
    # Generate leads
    results = await lead_gen.generate_leads(criteria)
    
    print(f"Generated {results['total_count']} leads")
    print(f"Summary: {results['summary']}")

if __name__ == "__main__":
    asyncio.run(main())