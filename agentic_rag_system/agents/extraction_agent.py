"""
Extraction Agent - Extracts key information from document chunks
"""
import re
from typing import List, Dict, Any, Optional, Set
from dataclasses import dataclass
import logging
from collections import Counter
import spacy
from langchain_openai import ChatOpenAI
from langchain_ollama import OllamaLLM
from langchain.schema import HumanMessage, SystemMessage

from config.config import config
from agents.chunking_agent import Chunk

logger = logging.getLogger(__name__)

@dataclass
class ExtractedInfo:
    """Represents extracted information from a chunk"""
    chunk_id: str
    entities: List[Dict[str, Any]]
    keywords: List[str]
    summary: str
    topics: List[str]
    sentiment: str
    confidence: float
    metadata: Dict[str, Any]

class ExtractionAgent:
    """Agent responsible for extracting key information from document chunks"""
    
    def __init__(self):
        self.config = config.agent
        self.ollama_config = config.ollama
        self.nlp = None
        self.llm = None
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize NLP and LLM models"""
        try:
            # Try to load spaCy model, fallback to basic if not available
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found. Using basic extraction methods.")
            self.nlp = None
        
        # Initialize LLM based on configuration
        if self.config.use_ollama_llm:
            try:
                # Use Ollama LLM
                self.llm = OllamaLLM(
                    model=self.ollama_config.llm_model,
                    base_url=self.ollama_config.base_url,
                    temperature=self.ollama_config.temperature
                )
                logger.info(f"Initialized Ollama LLM: {self.ollama_config.llm_model}")
            except Exception as e:
                logger.warning(f"Failed to initialize Ollama LLM: {e}")
                self.llm = None
        elif config.openai_api_key:
            try:
                # Use OpenAI as fallback
                self.llm = ChatOpenAI(
                    model="gpt-3.5-turbo",
                    temperature=self.config.temperature,
                    api_key=config.openai_api_key
                )
                logger.info("Initialized OpenAI LLM: gpt-3.5-turbo")
            except Exception as e:
                logger.warning(f"Failed to initialize OpenAI LLM: {e}")
                self.llm = None
    
    def extract_from_chunk(self, chunk: Chunk) -> ExtractedInfo:
        """
        Extract information from a single chunk
        
        Args:
            chunk: Document chunk
            
        Returns:
            Extracted information
        """
        try:
            # Basic extraction
            entities = self._extract_entities(chunk.content)
            keywords = self._extract_keywords(chunk.content)
            topics = self._extract_topics(chunk.content)
            sentiment = self._analyze_sentiment(chunk.content)
            
            # Advanced extraction with LLM if available
            summary = ""
            confidence = 0.8
            
            if self.llm:
                try:
                    summary = self._generate_summary(chunk.content)
                    confidence = 0.9
                except Exception as e:
                    logger.warning(f"LLM summary generation failed: {e}")
                    summary = self._basic_summary(chunk.content)
            else:
                summary = self._basic_summary(chunk.content)
            
            return ExtractedInfo(
                chunk_id=chunk.chunk_id,
                entities=entities,
                keywords=keywords,
                summary=summary,
                topics=topics,
                sentiment=sentiment,
                confidence=confidence,
                metadata={
                    "extraction_method": "hybrid",
                    "content_length": len(chunk.content),
                    "llm_used": self.llm is not None
                }
            )
            
        except Exception as e:
            logger.error(f"Error extracting from chunk {chunk.chunk_id}: {e}")
            # Return basic extraction as fallback
            return ExtractedInfo(
                chunk_id=chunk.chunk_id,
                entities=[],
                keywords=self._basic_keywords(chunk.content),
                summary=self._basic_summary(chunk.content),
                topics=[],
                sentiment="neutral",
                confidence=0.5,
                metadata={"error": str(e)}
            )
    
    def extract_from_chunks(self, chunks: List[Chunk]) -> List[ExtractedInfo]:
        """
        Extract information from multiple chunks
        
        Args:
            chunks: List of document chunks
            
        Returns:
            List of extracted information
        """
        extracted_info = []
        
        for chunk in chunks:
            try:
                info = self.extract_from_chunk(chunk)
                extracted_info.append(info)
            except Exception as e:
                logger.warning(f"Failed to extract from chunk {chunk.chunk_id}: {e}")
                continue
        
        logger.info(f"Extracted information from {len(extracted_info)} chunks")
        return extracted_info
    
    def _extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extract named entities from text"""
        entities = []
        
        if self.nlp:
            doc = self.nlp(text)
            for ent in doc.ents:
                entities.append({
                    "text": ent.text,
                    "label": ent.label_,
                    "start": ent.start_char,
                    "end": ent.end_char
                })
        else:
            # Basic entity extraction using regex
            # Person names (capitalized words)
            person_pattern = r'\b[A-Z][a-z]+ [A-Z][a-z]+\b'
            persons = re.findall(person_pattern, text)
            for person in persons:
                entities.append({
                    "text": person,
                    "label": "PERSON",
                    "start": text.find(person),
                    "end": text.find(person) + len(person)
                })
            
            # Organizations (words ending with Inc, Corp, etc.)
            org_pattern = r'\b[A-Z][a-zA-Z\s]+(?:Inc|Corp|LLC|Ltd|Company|Organization)\b'
            orgs = re.findall(org_pattern, text)
            for org in orgs:
                entities.append({
                    "text": org,
                    "label": "ORG",
                    "start": text.find(org),
                    "end": text.find(org) + len(org)
                })
        
        return entities
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text"""
        if self.nlp:
            doc = self.nlp(text)
            # Extract nouns, verbs, and adjectives
            keywords = []
            for token in doc:
                if token.pos_ in ['NOUN', 'VERB', 'ADJ'] and not token.is_stop and len(token.text) > 3:
                    keywords.append(token.lemma_.lower())
            
            # Return most common keywords
            keyword_counts = Counter(keywords)
            return [kw for kw, count in keyword_counts.most_common(10)]
        else:
            return self._basic_keywords(text)
    
    def _basic_keywords(self, text: str) -> List[str]:
        """Basic keyword extraction using frequency analysis"""
        # Remove common words and punctuation
        words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        
        # Remove common stop words
        stop_words = {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those', 'a', 'an', 'as', 'from', 'into', 'during', 'including', 'until', 'against', 'among', 'throughout', 'despite', 'towards', 'upon'}
        
        filtered_words = [word for word in words if word not in stop_words]
        
        # Return most common words
        word_counts = Counter(filtered_words)
        return [word for word, count in word_counts.most_common(10)]
    
    def _extract_topics(self, text: str) -> List[str]:
        """Extract main topics from text"""
        if self.llm:
            try:
                prompt = f"Extract 3-5 main topics from this text. Return only the topics as a comma-separated list: {text[:1000]}"
                
                if isinstance(self.llm, OllamaLLM):
                    # Use Ollama LLM
                    response = self.llm.invoke(prompt)
                    topics = [topic.strip() for topic in response.split(',')]
                else:
                    # Use OpenAI LLM
                    messages = [
                        SystemMessage(content="You are a topic extraction expert. Extract 3-5 main topics from the given text. Return only the topics as a comma-separated list."),
                        HumanMessage(content=f"Extract topics from this text: {text[:1000]}")
                    ]
                    response = self.llm.invoke(messages)
                    topics = [topic.strip() for topic in response.content.split(',')]
                
                return topics[:5]  # Limit to 5 topics
            except Exception as e:
                logger.warning(f"LLM topic extraction failed: {e}")
        
        # Fallback to keyword-based topics
        keywords = self._extract_keywords(text)
        return keywords[:5]
    
    def _analyze_sentiment(self, text: str) -> str:
        """Analyze sentiment of text"""
        if self.nlp:
            doc = self.nlp(text)
            # Simple sentiment analysis based on positive/negative words
            positive_words = {'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'positive', 'happy', 'success', 'benefit', 'advantage'}
            negative_words = {'bad', 'terrible', 'awful', 'horrible', 'negative', 'problem', 'issue', 'difficulty', 'failure', 'disadvantage', 'harm'}
            
            words = set(doc.text.lower().split())
            positive_count = len(words.intersection(positive_words))
            negative_count = len(words.intersection(negative_words))
            
            if positive_count > negative_count:
                return "positive"
            elif negative_count > positive_count:
                return "negative"
            else:
                return "neutral"
        else:
            return "neutral"
    
    def _generate_summary(self, text: str) -> str:
        """Generate summary using LLM"""
        try:
            prompt = f"Create a concise summary of this text in 1-2 sentences: {text[:1500]}"
            
            if isinstance(self.llm, OllamaLLM):
                # Use Ollama LLM
                response = self.llm.invoke(prompt)
                return response.strip()
            else:
                # Use OpenAI LLM
                messages = [
                    SystemMessage(content="You are a summarization expert. Create a concise summary of the given text in 1-2 sentences."),
                    HumanMessage(content=f"Summarize this text: {text[:1500]}")
                ]
                response = self.llm.invoke(messages)
                return response.content.strip()
        except Exception as e:
            logger.warning(f"LLM summary generation failed: {e}")
            return self._basic_summary(text)
    
    def _basic_summary(self, text: str) -> str:
        """Basic summary using first and last sentences"""
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) <= 2:
            return text[:200] + "..." if len(text) > 200 else text
        
        summary = sentences[0] + ". " + sentences[-1] + "."
        return summary
    
    def get_extraction_stats(self, extracted_info: List[ExtractedInfo]) -> Dict[str, Any]:
        """Get statistics about extracted information"""
        if not extracted_info:
            return {}
        
        total_entities = sum(len(info.entities) for info in extracted_info)
        total_keywords = sum(len(info.keywords) for info in extracted_info)
        avg_confidence = sum(info.confidence for info in extracted_info) / len(extracted_info)
        
        # Most common entities
        all_entities = []
        for info in extracted_info:
            all_entities.extend([ent["text"] for ent in info.entities])
        entity_counts = Counter(all_entities)
        
        # Most common keywords
        all_keywords = []
        for info in extracted_info:
            all_keywords.extend(info.keywords)
        keyword_counts = Counter(all_keywords)
        
        # Sentiment distribution
        sentiment_counts = Counter(info.sentiment for info in extracted_info)
        
        return {
            "total_chunks_processed": len(extracted_info),
            "total_entities_extracted": total_entities,
            "total_keywords_extracted": total_keywords,
            "average_confidence": avg_confidence,
            "top_entities": entity_counts.most_common(10),
            "top_keywords": keyword_counts.most_common(10),
            "sentiment_distribution": dict(sentiment_counts)
        }

# Global instance
extraction_agent = ExtractionAgent()
