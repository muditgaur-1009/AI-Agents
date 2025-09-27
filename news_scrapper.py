#!/usr/bin/env python3
"""
Agentic News Scraper using LangChain, LangGraph, and Ollama
A sophisticated system for autonomous news gathering and analysis
"""

import asyncio
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse
import aiohttp
import feedparser
from bs4 import BeautifulSoup

# LangChain imports
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

# LangGraph imports
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing_extensions import Annotated, TypedDict

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class NewsArticle:
    """Data class for news articles"""
    title: str
    url: str
    content: str
    summary: str
    source: str
    published_date: datetime
    sentiment: str
    keywords: List[str]
    category: str

class AgentState(TypedDict):
    """State for the LangGraph agent"""
    query: str
    sources: List[str]
    raw_articles: List[Dict[str, Any]]
    processed_articles: List[NewsArticle]
    analysis: Dict[str, Any]
    messages: Annotated[List, add_messages]

class NewsScraperAgent:
    """Main agentic news scraper class"""
    
    def __init__(self, 
                 model_name: str = "llama3.1:8b",
                 ollama_base_url: str = "http://localhost:11434"):
        """Initialize the news scraper agent"""
        
        # Initialize Ollama LLM
        self.llm = Ollama(
            model=model_name,
            base_url=ollama_base_url,
            temperature=0.1
        )
        
        # Initialize embeddings for semantic search
        self.embeddings = OllamaEmbeddings(
            model=model_name,
            base_url=ollama_base_url
        )
        
        # Text splitter for processing long articles
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        
        # Default news sources (RSS feeds)
        self.default_sources = [
            "https://rss.cnn.com/rss/edition.rss",
            "https://feeds.bbci.co.uk/news/rss.xml",
            "https://rss.reuters.com/reuters/topNews",
            "https://feeds.npr.org/1001/rss.xml",
            "https://feeds.washingtonpost.com/rss/world",
        ]
        
        # Create prompts
        self._create_prompts()
        
        # Build the agent graph
        self.graph = self._build_graph()
    
    def _create_prompts(self):
        """Create prompt templates for different agent tasks"""
        
        self.summarization_prompt = PromptTemplate(
            input_variables=["content"],
            template="""
            Summarize the following news article in 2-3 sentences, focusing on the key facts and main points:
            
            Article Content:
            {content}
            
            Summary:
            """
        )
        
        self.sentiment_prompt = PromptTemplate(
            input_variables=["content"],
            template="""
            Analyze the sentiment of this news article. Respond with only one word: POSITIVE, NEGATIVE, or NEUTRAL.
            
            Article Content:
            {content}
            
            Sentiment:
            """
        )
        
        self.keyword_prompt = PromptTemplate(
            input_variables=["content"],
            template="""
            Extract 5-7 key words or phrases from this news article. Respond with only the keywords separated by commas.
            
            Article Content:
            {content}
            
            Keywords:
            """
        )
        
        self.category_prompt = PromptTemplate(
            input_variables=["title", "content"],
            template="""
            Categorize this news article into one of these categories: Politics, Technology, Business, Sports, Entertainment, Health, Science, World News, Local News, Other
            
            Title: {title}
            Content: {content}
            
            Category:
            """
        )
        
        self.analysis_prompt = PromptTemplate(
            input_variables=["articles_summary"],
            template="""
            Based on the following collection of news articles, provide a comprehensive analysis including:
            1. Main themes and trends
            2. Overall sentiment
            3. Key events and developments
            4. Potential implications
            
            Articles Summary:
            {articles_summary}
            
            Analysis:
            """
        )
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("fetch_sources", self._fetch_sources_node)
        workflow.add_node("scrape_articles", self._scrape_articles_node)
        workflow.add_node("process_articles", self._process_articles_node)
        workflow.add_node("analyze_collection", self._analyze_collection_node)
        
        # Define the workflow
        workflow.set_entry_point("fetch_sources")
        workflow.add_edge("fetch_sources", "scrape_articles")
        workflow.add_edge("scrape_articles", "process_articles")
        workflow.add_edge("process_articles", "analyze_collection")
        workflow.add_edge("analyze_collection", END)
        
        return workflow.compile()
    
    async def _fetch_sources_node(self, state: AgentState) -> AgentState:
        """Node to fetch and validate news sources"""
        logger.info("Fetching news sources...")
        
        sources = state.get("sources", self.default_sources)
        valid_sources = []
        
        async with aiohttp.ClientSession() as session:
            for source in sources:
                try:
                    async with session.get(source, timeout=10) as response:
                        if response.status == 200:
                            valid_sources.append(source)
                            logger.info(f"✓ Valid source: {source}")
                        else:
                            logger.warning(f"✗ Invalid source: {source} (Status: {response.status})")
                except Exception as e:
                    logger.error(f"✗ Error checking source {source}: {e}")
        
        state["sources"] = valid_sources
        state["messages"] = [f"Validated {len(valid_sources)} news sources"]
        
        return state
    
    async def _scrape_articles_node(self, state: AgentState) -> AgentState:
        """Node to scrape articles from RSS feeds"""
        logger.info("Scraping articles from sources...")
        
        raw_articles = []
        
        for source in state["sources"]:
            try:
                # Parse RSS feed
                feed = feedparser.parse(source)
                
                for entry in feed.entries[:5]:  # Limit to 5 articles per source
                    # Extract article content
                    content = await self._extract_article_content(entry.link)
                    
                    article_data = {
                        "title": entry.title,
                        "url": entry.link,
                        "content": content,
                        "source": source,
                        "published_date": self._parse_date(entry.get("published")),
                        "description": entry.get("description", "")
                    }
                    
                    raw_articles.append(article_data)
                    
                logger.info(f"Scraped {len(feed.entries[:5])} articles from {source}")
                
            except Exception as e:
                logger.error(f"Error scraping {source}: {e}")
        
        state["raw_articles"] = raw_articles
        state["messages"].append(f"Scraped {len(raw_articles)} articles")
        
        return state
    
    async def _extract_article_content(self, url: str) -> str:
        """Extract main content from article URL"""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=15) as response:
                    if response.status == 200:
                        html = await response.text()
                        soup = BeautifulSoup(html, 'html.parser')
                        
                        # Remove script and style elements
                        for script in soup(["script", "style"]):
                            script.decompose()
                        
                        # Try to find main content
                        content_selectors = [
                            'article', '[role="main"]', '.article-content',
                            '.entry-content', '.post-content', 'main'
                        ]
                        
                        content = ""
                        for selector in content_selectors:
                            element = soup.select_one(selector)
                            if element:
                                content = element.get_text(strip=True)
                                break
                        
                        if not content:
                            # Fallback to body text
                            content = soup.get_text(strip=True)
                        
                        # Limit content length
                        return content[:3000] if content else "Content not available"
                    
        except Exception as e:
            logger.error(f"Error extracting content from {url}: {e}")
            return "Content extraction failed"
    
    def _parse_date(self, date_str: Optional[str]) -> datetime:
        """Parse publication date"""
        if not date_str:
            return datetime.now()
        
        try:
            from dateutil import parser
            return parser.parse(date_str)
        except:
            return datetime.now()
    
    async def _process_articles_node(self, state: AgentState) -> AgentState:
        """Node to process articles with LLM analysis"""
        logger.info("Processing articles with LLM analysis...")
        
        processed_articles = []
        
        for article_data in state["raw_articles"]:
            try:
                # Summarize article
                summary_chain = self.summarization_prompt | self.llm
                summary = await summary_chain.ainvoke({"content": article_data["content"][:2000]})
                
                # Analyze sentiment
                sentiment_chain = self.sentiment_prompt | self.llm
                sentiment = await sentiment_chain.ainvoke({"content": article_data["content"][:1000]})
                
                # Extract keywords
                keyword_chain = self.keyword_prompt | self.llm
                keywords_str = await keyword_chain.ainvoke({"content": article_data["content"][:1000]})
                keywords = [kw.strip() for kw in keywords_str.split(",")]
                
                # Categorize
                category_chain = self.category_prompt | self.llm
                category = await category_chain.ainvoke({
                    "title": article_data["title"],
                    "content": article_data["content"][:1000]
                })
                
                # Create processed article
                processed_article = NewsArticle(
                    title=article_data["title"],
                    url=article_data["url"],
                    content=article_data["content"],
                    summary=summary.strip(),
                    source=article_data["source"],
                    published_date=article_data["published_date"],
                    sentiment=sentiment.strip(),
                    keywords=keywords,
                    category=category.strip()
                )
                
                processed_articles.append(processed_article)
                logger.info(f"Processed: {processed_article.title[:50]}...")
                
            except Exception as e:
                logger.error(f"Error processing article {article_data['title']}: {e}")
        
        state["processed_articles"] = processed_articles
        state["messages"].append(f"Processed {len(processed_articles)} articles with LLM analysis")
        
        return state
    
    async def _analyze_collection_node(self, state: AgentState) -> AgentState:
        """Node to analyze the entire collection of articles"""
        logger.info("Analyzing article collection...")
        
        # Create summary of all articles
        articles_summary = "\n\n".join([
            f"Title: {article.title}\nCategory: {article.category}\n"
            f"Sentiment: {article.sentiment}\nSummary: {article.summary}"
            for article in state["processed_articles"]
        ])
        
        # Generate comprehensive analysis
        analysis_chain = self.analysis_prompt | self.llm
        analysis = await analysis_chain.ainvoke({"articles_summary": articles_summary})
        
        # Create analysis statistics
        categories = {}
        sentiments = {}
        
        for article in state["processed_articles"]:
            categories[article.category] = categories.get(article.category, 0) + 1
            sentiments[article.sentiment] = sentiments.get(article.sentiment, 0) + 1
        
        state["analysis"] = {
            "comprehensive_analysis": analysis,
            "statistics": {
                "total_articles": len(state["processed_articles"]),
                "categories": categories,
                "sentiments": sentiments,
                "sources_count": len(state["sources"])
            },
            "timestamp": datetime.now().isoformat()
        }
        
        state["messages"].append("Completed comprehensive analysis")
        
        return state
    
    async def run_scraping_session(self, 
                                 query: str = "latest news",
                                 custom_sources: Optional[List[str]] = None) -> Dict[str, Any]:
        """Run a complete news scraping session"""
        
        initial_state = {
            "query": query,
            "sources": custom_sources or self.default_sources,
            "raw_articles": [],
            "processed_articles": [],
            "analysis": {},
            "messages": []
        }
        
        logger.info(f"Starting news scraping session for query: '{query}'")
        
        # Run the agent workflow
        final_state = await self.graph.ainvoke(initial_state)
        
        return {
            "articles": [
                {
                    "title": article.title,
                    "url": article.url,
                    "summary": article.summary,
                    "source": article.source,
                    "published_date": article.published_date.isoformat(),
                    "sentiment": article.sentiment,
                    "keywords": article.keywords,
                    "category": article.category
                }
                for article in final_state["processed_articles"]
            ],
            "analysis": final_state["analysis"],
            "messages": final_state["messages"]
        }
    
    def create_knowledge_base(self, articles: List[NewsArticle]) -> FAISS:
        """Create a searchable knowledge base from articles"""
        documents = []
        
        for article in articles:
            doc_content = f"Title: {article.title}\n\nSummary: {article.summary}\n\nContent: {article.content[:1000]}"
            doc = Document(
                page_content=doc_content,
                metadata={
                    "title": article.title,
                    "url": article.url,
                    "source": article.source,
                    "category": article.category,
                    "sentiment": article.sentiment,
                    "keywords": article.keywords
                }
            )
            documents.append(doc)
        
        # Split documents
        split_docs = self.text_splitter.split_documents(documents)
        
        # Create vector store
        vectorstore = FAISS.from_documents(split_docs, self.embeddings)
        
        return vectorstore
    
    async def query_knowledge_base(self, 
                                 vectorstore: FAISS, 
                                 query: str, 
                                 k: int = 3) -> List[Dict[str, Any]]:
        """Query the knowledge base for relevant articles"""
        
        relevant_docs = vectorstore.similarity_search(query, k=k)
        
        results = []
        for doc in relevant_docs:
            results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "relevance_score": "High"  # FAISS doesn't return scores by default
            })
        
        return results

async def main():
    """Main function to demonstrate the agentic news scraper"""
    
    # Initialize the agent
    agent = NewsScraperAgent(model_name="llama3.1:8b")
    
    # Run scraping session
    print("🤖 Starting Agentic News Scraper...")
    print("=" * 50)
    
    try:
        results = await agent.run_scraping_session(
            query="technology and AI news",
            custom_sources=[
                "https://rss.cnn.com/rss/edition_technology.rss",
                "https://feeds.bbci.co.uk/news/technology/rss.xml",
            ]
        )
        
        # Display results
        print(f"\n📊 SCRAPING RESULTS")
        print(f"Total Articles: {len(results['articles'])}")
        print(f"Analysis Complete: {results['analysis']['timestamp']}")
        
        print(f"\n📈 STATISTICS")
        stats = results['analysis']['statistics']
        print(f"Categories: {stats['categories']}")
        print(f"Sentiments: {stats['sentiments']}")
        
        print(f"\n📰 SAMPLE ARTICLES")
        for i, article in enumerate(results['articles'][:3], 1):
            print(f"\n{i}. {article['title']}")
            print(f"   Category: {article['category']} | Sentiment: {article['sentiment']}")
            print(f"   Summary: {article['summary'][:100]}...")
            print(f"   Keywords: {', '.join(article['keywords'][:5])}")
        
        print(f"\n🧠 COMPREHENSIVE ANALYSIS")
        print(results['analysis']['comprehensive_analysis'])
        
        # Create knowledge base for querying
        processed_articles = [
            NewsArticle(
                title=a['title'],
                url=a['url'],
                content="",  # We don't store full content in this example
                summary=a['summary'],
                source=a['source'],
                published_date=datetime.fromisoformat(a['published_date']),
                sentiment=a['sentiment'],
                keywords=a['keywords'],
                category=a['category']
            )
            for a in results['articles']
        ]
        
        if processed_articles:
            kb = agent.create_knowledge_base(processed_articles)
            
            # Query the knowledge base
            query_results = await agent.query_knowledge_base(
                kb, 
                "artificial intelligence developments",
                k=2
            )
            
            print(f"\n🔍 KNOWLEDGE BASE QUERY RESULTS")
            for i, result in enumerate(query_results, 1):
                print(f"\n{i}. {result['metadata']['title']}")
                print(f"   Relevance: {result['relevance_score']}")
                print(f"   Category: {result['metadata']['category']}")
        
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    # Run the async main function
    asyncio.run(main())