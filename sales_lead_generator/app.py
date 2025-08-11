import os
import json
import asyncio
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from datetime import datetime

# LangGraph imports
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor
from langchain.schema import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

# Tavily for web search
from langchain_tavily import TavilySearch


# Web scraping
import requests
from bs4 import BeautifulSoup
import time
import random

# Data handling
import pandas as pd

@dataclass
class LeadData:
    """Structure for lead information"""
    company_name: str
    website: str
    email: Optional[str] = None
    phone: Optional[str] = None
    contact_person: Optional[str] = None
    industry: Optional[str] = None
    company_size: Optional[str] = None
    location: Optional[str] = None
    description: Optional[str] = None
    source_url: Optional[str] = None
    confidence_score: float = 0.0
    generated_at: str = None

    def __post_init__(self):
        if self.generated_at is None:
            self.generated_at = datetime.now().isoformat()

class LeadGeneratorState:
    """State management for the lead generation workflow"""
    def __init__(self):
        self.query: str = ""
        self.search_results: List[Dict] = []
        self.scraped_data: List[Dict] = []
        self.processed_leads: List[LeadData] = []
        self.final_leads: List[LeadData] = []
        self.errors: List[str] = []
        self.step_count: int = 0

class WebScraper:
    """Enhanced web scraper with rate limiting and error handling"""
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
        
    def scrape_website(self, url: str, max_retries: int = 3) -> Dict[str, Any]:
        """Scrape website with retry logic and error handling"""
        for attempt in range(max_retries):
            try:
                # Random delay to avoid being blocked
                time.sleep(random.uniform(1, 3))
                
                response = self.session.get(url, timeout=10)
                response.raise_for_status()
                
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Extract various information
                data = {
                    'url': url,
                    'title': self._extract_title(soup),
                    'description': self._extract_description(soup),
                    'emails': self._extract_emails(soup, response.text),
                    'phones': self._extract_phones(soup, response.text),
                    'contact_info': self._extract_contact_info(soup),
                    'company_info': self._extract_company_info(soup),
                    'text_content': self._extract_text_content(soup)
                }
                
                return data
                
            except Exception as e:
                if attempt == max_retries - 1:
                    return {
                        'url': url,
                        'error': str(e),
                        'scraped_at': datetime.now().isoformat()
                    }
                time.sleep(2 ** attempt)  # Exponential backoff
        
        return {}
    
    def _extract_title(self, soup: BeautifulSoup) -> str:
        title_tag = soup.find('title')
        return title_tag.text.strip() if title_tag else ""
    
    def _extract_description(self, soup: BeautifulSoup) -> str:
        desc_tag = soup.find('meta', attrs={'name': 'description'})
        if desc_tag:
            return desc_tag.get('content', '')
        
        # Try og:description
        og_desc = soup.find('meta', property='og:description')
        return og_desc.get('content', '') if og_desc else ""
    
    def _extract_emails(self, soup: BeautifulSoup, text: str) -> List[str]:
        import re
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, text)
        
        # Filter out common non-business emails
        filtered_emails = [
            email for email in set(emails) 
            if not any(domain in email.lower() for domain in 
                      ['example.com', 'test.com', 'noreply', 'no-reply'])
        ]
        
        return filtered_emails[:5]  # Limit to 5 emails
    
    def _extract_phones(self, soup: BeautifulSoup, text: str) -> List[str]:
        import re
        phone_patterns = [
            r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}',
            r'\+\d{1,3}[-.\s]?\d{1,4}[-.\s]?\d{1,4}[-.\s]?\d{1,9}',
        ]
        
        phones = []
        for pattern in phone_patterns:
            phones.extend(re.findall(pattern, text))
        
        return list(set(phones))[:3]  # Limit to 3 phones
    
    def _extract_contact_info(self, soup: BeautifulSoup) -> Dict[str, str]:
        contact_info = {}
        
        # Look for common contact patterns
        contact_sections = soup.find_all(['div', 'section'], 
                                       class_=lambda x: x and 'contact' in x.lower())
        
        for section in contact_sections:
            text = section.get_text().strip()
            if text:
                contact_info['contact_section'] = text[:500]  # Limit length
                break
                
        return contact_info
    
    def _extract_company_info(self, soup: BeautifulSoup) -> Dict[str, str]:
        info = {}
        
        # Try to extract company name from various sources
        h1_tags = soup.find_all('h1')
        if h1_tags:
            info['potential_company_name'] = h1_tags[0].get_text().strip()
        
        # Look for about section
        about_sections = soup.find_all(['div', 'section'], 
                                     class_=lambda x: x and 'about' in x.lower())
        
        for section in about_sections:
            text = section.get_text().strip()
            if text:
                info['about_section'] = text[:300]  # Limit length
                break
        
        return info
    
    def _extract_text_content(self, soup: BeautifulSoup) -> str:
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        text = soup.get_text()
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        return text[:1000]  # Limit to first 1000 characters

class LeadGenerator:
    """Main lead generation orchestrator using LangGraph"""
    
    def __init__(self, tavily_api_key: str, openai_api_key: str):
        self.tavily_client = TavilySearch(api_key=tavily_api_key)
        self.llm = ChatOpenAI(
            api_key=openai_api_key,
            model="gpt-4",
            temperature=0.1
        )
        self.scraper = WebScraper()
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        graph = StateGraph(LeadGeneratorState)
        
        # Add nodes
        graph.add_node("search", self._search_node)
        graph.add_node("scrape", self._scrape_node)
        graph.add_node("process", self._process_node)
        graph.add_node("validate", self._validate_node)
        graph.add_node("enrich", self._enrich_node)
        
        # Add edges
        graph.add_edge("search", "scrape")
        graph.add_edge("scrape", "process")
        graph.add_edge("process", "validate")
        graph.add_edge("validate", "enrich")
        graph.add_edge("enrich", END)
        
        # Set entry point
        graph.set_entry_point("search")
        
        return graph.compile()
    
    async def _search_node(self, state: LeadGeneratorState) -> LeadGeneratorState:
        """Search for potential leads using Tavily"""
        try:
            print(f"🔍 Searching for: {state.query}")
            
            # Search for companies/websites
            search_results = self.tavily_client.search(
                query=state.query,
                search_depth="advanced",
                max_results=10,
                include_domains=None,
                exclude_domains=["linkedin.com", "facebook.com", "twitter.com"]
            )
            
            state.search_results = search_results.get('results', [])
            state.step_count += 1
            
            print(f"✅ Found {len(state.search_results)} search results")
            
        except Exception as e:
            state.errors.append(f"Search error: {str(e)}")
            print(f"❌ Search error: {str(e)}")
        
        return state
    
    async def _scrape_node(self, state: LeadGeneratorState) -> LeadGeneratorState:
        """Scrape websites from search results"""
        try:
            print("🕷️  Scraping websites...")
            
            scraped_data = []
            
            for result in state.search_results[:5]:  # Limit to first 5 results
                url = result.get('url')
                if url:
                    print(f"   Scraping: {url}")
                    scraped = self.scraper.scrape_website(url)
                    if scraped:
                        # Combine search result with scraped data
                        combined_data = {
                            **result,
                            **scraped,
                            'search_snippet': result.get('content', ''),
                            'search_title': result.get('title', '')
                        }
                        scraped_data.append(combined_data)
            
            state.scraped_data = scraped_data
            state.step_count += 1
            
            print(f"✅ Scraped {len(scraped_data)} websites")
            
        except Exception as e:
            state.errors.append(f"Scraping error: {str(e)}")
            print(f"❌ Scraping error: {str(e)}")
        
        return state
    
    async def _process_node(self, state: LeadGeneratorState) -> LeadGeneratorState:
        """Process scraped data into structured leads using LLM"""
        try:
            print("🤖 Processing data with AI...")
            
            processed_leads = []
            
            for data in state.scraped_data:
                # Create prompt for LLM to extract lead information
                prompt = self._create_processing_prompt(data)
                
                messages = [
                    SystemMessage(content="You are an expert at extracting business lead information from website data."),
                    HumanMessage(content=prompt)
                ]
                
                try:
                    response = await self.llm.ainvoke(messages)
                    lead_info = self._parse_llm_response(response.content, data)
                    
                    if lead_info:
                        processed_leads.append(lead_info)
                
                except Exception as e:
                    print(f"   Error processing {data.get('url', 'unknown')}: {str(e)}")
                    continue
            
            state.processed_leads = processed_leads
            state.step_count += 1
            
            print(f"✅ Processed {len(processed_leads)} leads")
            
        except Exception as e:
            state.errors.append(f"Processing error: {str(e)}")
            print(f"❌ Processing error: {str(e)}")
        
        return state
    
    def _create_processing_prompt(self, data: Dict) -> str:
        """Create prompt for LLM to process scraped data"""
        return f"""
Extract business lead information from the following website data:

URL: {data.get('url', 'N/A')}
Title: {data.get('title', 'N/A')}
Description: {data.get('description', 'N/A')}
Content Snippet: {data.get('search_snippet', 'N/A')}
Emails Found: {', '.join(data.get('emails', []))}
Phones Found: {', '.join(data.get('phones', []))}
Contact Info: {data.get('contact_info', {})}
Company Info: {data.get('company_info', {})}

Please extract and return the information in this exact JSON format:
{{
    "company_name": "extracted company name",
    "website": "website URL",
    "email": "best business email or null",
    "phone": "best business phone or null",
    "contact_person": "contact person name or null",
    "industry": "industry/sector",
    "company_size": "estimated size or null",
    "location": "location/address or null",
    "description": "brief company description",
    "confidence_score": 0.8
}}

Only return valid JSON. If you cannot extract meaningful business information, return null.
"""
    
    def _parse_llm_response(self, response: str, original_data: Dict) -> Optional[LeadData]:
        """Parse LLM response into LeadData object"""
        try:
            # Try to extract JSON from response
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            
            if not json_match:
                return None
            
            lead_data = json.loads(json_match.group())
            
            if not lead_data or lead_data.get('company_name') is None:
                return None
            
            return LeadData(
                company_name=lead_data.get('company_name', ''),
                website=lead_data.get('website', original_data.get('url', '')),
                email=lead_data.get('email'),
                phone=lead_data.get('phone'),
                contact_person=lead_data.get('contact_person'),
                industry=lead_data.get('industry'),
                company_size=lead_data.get('company_size'),
                location=lead_data.get('location'),
                description=lead_data.get('description', ''),
                source_url=original_data.get('url', ''),
                confidence_score=lead_data.get('confidence_score', 0.0)
            )
            
        except Exception as e:
            print(f"   Error parsing LLM response: {str(e)}")
            return None
    
    async def _validate_node(self, state: LeadGeneratorState) -> LeadGeneratorState:
        """Validate and filter leads"""
        try:
            print("✅ Validating leads...")
            
            valid_leads = []
            
            for lead in state.processed_leads:
                # Basic validation rules
                if (lead.company_name and 
                    len(lead.company_name.strip()) > 2 and
                    lead.confidence_score > 0.3):
                    
                    valid_leads.append(lead)
            
            state.processed_leads = valid_leads
            state.step_count += 1
            
            print(f"✅ Validated {len(valid_leads)} leads")
            
        except Exception as e:
            state.errors.append(f"Validation error: {str(e)}")
            print(f"❌ Validation error: {str(e)}")
        
        return state
    
    async def _enrich_node(self, state: LeadGeneratorState) -> LeadGeneratorState:
        """Enrich leads with additional information"""
        try:
            print("🔍 Enriching leads...")
            
            enriched_leads = []
            
            for lead in state.processed_leads:
                # Try to find additional information
                if lead.email is None or lead.phone is None:
                    # Search for more specific contact info
                    try:
                        contact_search = self.tavily_client.search(
                            query=f"{lead.company_name} contact email phone",
                            max_results=3
                        )
                        
                        # Process contact search results
                        # This is a simplified enrichment - you can make it more sophisticated
                        
                    except Exception as e:
                        print(f"   Enrichment error for {lead.company_name}: {str(e)}")
                
                enriched_leads.append(lead)
            
            state.final_leads = enriched_leads
            state.step_count += 1
            
            print(f"✅ Enriched {len(enriched_leads)} leads")
            
        except Exception as e:
            state.errors.append(f"Enrichment error: {str(e)}")
            print(f"❌ Enrichment error: {str(e)}")
        
        return state
    
    async def generate_leads(self, query: str) -> List[LeadData]:
        """Main method to generate leads"""
        print(f"🚀 Starting lead generation for: '{query}'")
        
        # Initialize state
        initial_state = LeadGeneratorState()
        initial_state.query = query
        
        # Run the graph
        final_state = await self.graph.ainvoke(initial_state)
        
        print(f"🎉 Lead generation completed! Found {len(final_state.final_leads)} leads")
        
        if final_state.errors:
            print("⚠️  Errors encountered:")
            for error in final_state.errors:
                print(f"   - {error}")
        
        return final_state.final_leads
    
    def save_leads_to_csv(self, leads: List[LeadData], filename: str = None):
        """Save leads to CSV file"""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"leads_{timestamp}.csv"
        
        df = pd.DataFrame([lead.__dict__ for lead in leads])
        df.to_csv(filename, index=False)
        print(f"💾 Leads saved to {filename}")

# Usage Example
async def main():
    """Example usage of the lead generator"""
    
    # Configure your API keys
    TAVILY_API_KEY = "your_tavily_api_key_here"
    OPENAI_API_KEY = "your_openai_api_key_here"
    
    # Initialize the lead generator
    generator = LeadGenerator(
        tavily_api_key=TAVILY_API_KEY,
        openai_api_key=OPENAI_API_KEY
    )
    
    # Generate leads for a specific query
    query = "AI startups in San Francisco contact information"
    leads = await generator.generate_leads(query)
    
    # Display results
    print("\n📋 Generated Leads:")
    print("=" * 50)
    
    for i, lead in enumerate(leads, 1):
        print(f"\n{i}. {lead.company_name}")
        print(f"   Website: {lead.website}")
        if lead.email:
            print(f"   Email: {lead.email}")
        if lead.phone:
            print(f"   Phone: {lead.phone}")
        if lead.industry:
            print(f"   Industry: {lead.industry}")
        if lead.location:
            print(f"   Location: {lead.location}")
        print(f"   Confidence: {lead.confidence_score:.2f}")
        print(f"   Description: {lead.description[:100]}...")
    
    # Save to CSV
    generator.save_leads_to_csv(leads)

if __name__ == "__main__":
    # Run the example
    asyncio.run(main())