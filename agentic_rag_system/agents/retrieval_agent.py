"""
Retrieval Agent - Intelligently retrieves relevant chunks from vector store
"""
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import logging
from collections import Counter
from langchain_openai import ChatOpenAI
from langchain_ollama import OllamaLLM
from langchain.schema import HumanMessage, SystemMessage

from config.config import config
from agents.ingestion_agent import VectorStoreEntry, ingestion_agent

logger = logging.getLogger(__name__)

@dataclass
class RetrievalResult:
    """Represents a retrieval result"""
    query: str
    retrieved_chunks: List[Tuple[VectorStoreEntry, float]]
    context: str
    metadata: Dict[str, Any]
    confidence: float

class RetrievalAgent:
    """Agent responsible for intelligent retrieval from vector store"""
    
    def __init__(self):
        self.config = config.agent
        self.ollama_config = config.ollama
        self.llm = None
        self._initialize_llm()
    
    def _initialize_llm(self):
        """Initialize LLM for query enhancement and reranking"""
        if self.config.use_ollama_llm:
            try:
                # Use Ollama LLM
                self.llm = OllamaLLM(
                    model=self.ollama_config.llm_model,
                    base_url=self.ollama_config.base_url,
                    temperature=self.ollama_config.temperature
                )
                logger.info(f"Initialized Ollama LLM for retrieval: {self.ollama_config.llm_model}")
            except Exception as e:
                logger.warning(f"Failed to initialize Ollama LLM for retrieval: {e}")
                self.llm = None
        elif config.openai_api_key:
            try:
                # Use OpenAI as fallback
                self.llm = ChatOpenAI(
                    model="gpt-3.5-turbo",
                    temperature=self.config.temperature,
                    api_key=config.openai_api_key
                )
                logger.info("Initialized OpenAI LLM for retrieval: gpt-3.5-turbo")
            except Exception as e:
                logger.warning(f"Failed to initialize OpenAI LLM for retrieval: {e}")
                self.llm = None
    
    def retrieve(self, query: str, k: int = 5, 
                rerank: bool = True, 
                filter_criteria: Optional[Dict[str, Any]] = None) -> RetrievalResult:
        """
        Retrieve relevant chunks for a query
        
        Args:
            query: Search query
            k: Number of results to retrieve
            rerank: Whether to rerank results using LLM
            filter_criteria: Optional filtering criteria
            
        Returns:
            Retrieval result with chunks and context
        """
        try:
            # Step 1: Enhance query if LLM is available
            enhanced_query = self._enhance_query(query) if self.llm else query
            
            # Step 2: Initial retrieval from vector store
            initial_results = ingestion_agent.search_similar(enhanced_query, k * 2)  # Get more for reranking
            
            # Step 3: Apply filters if specified
            if filter_criteria:
                initial_results = self._apply_filters(initial_results, filter_criteria)
            
            # Step 4: Rerank results if requested and LLM available
            if rerank and self.llm and len(initial_results) > 1:
                reranked_results = self._rerank_results(query, initial_results, k)
            else:
                reranked_results = initial_results[:k]
            
            # Step 5: Generate context
            context = self._generate_context(query, reranked_results)
            
            # Step 6: Calculate confidence
            confidence = self._calculate_confidence(reranked_results)
            
            return RetrievalResult(
                query=query,
                retrieved_chunks=reranked_results,
                context=context,
                metadata={
                    "enhanced_query": enhanced_query,
                    "reranked": rerank and self.llm is not None,
                    "filters_applied": filter_criteria is not None,
                    "total_candidates": len(initial_results)
                },
                confidence=confidence
            )
            
        except Exception as e:
            logger.error(f"Error in retrieval: {e}")
            # Return empty result as fallback
            return RetrievalResult(
                query=query,
                retrieved_chunks=[],
                context="",
                metadata={"error": str(e)},
                confidence=0.0
            )
    
    def _enhance_query(self, query: str) -> str:
        """Enhance query using LLM"""
        try:
            prompt = f"Enhance this query to improve search results while maintaining the original intent: {query}"
            
            if isinstance(self.llm, OllamaLLM):
                # Use Ollama LLM
                response = self.llm.invoke(prompt)
                enhanced = response.strip()
            else:
                # Use OpenAI LLM
                messages = [
                    SystemMessage(content="You are a query enhancement expert. Enhance the given query to improve search results while maintaining the original intent. Return only the enhanced query."),
                    HumanMessage(content=f"Enhance this query for better search results: {query}")
                ]
                response = self.llm.invoke(messages)
                enhanced = response.content.strip()
            
            logger.info(f"Enhanced query: '{query}' -> '{enhanced}'")
            return enhanced
        except Exception as e:
            logger.warning(f"Query enhancement failed: {e}")
            return query
    
    def _apply_filters(self, results: List[Tuple[VectorStoreEntry, float]], 
                      filter_criteria: Dict[str, Any]) -> List[Tuple[VectorStoreEntry, float]]:
        """Apply filtering criteria to results"""
        filtered_results = []
        
        for entry, score in results:
            include = True
            
            # Filter by source
            if "sources" in filter_criteria:
                if entry.source not in filter_criteria["sources"]:
                    include = False
            
            # Filter by sentiment
            if "sentiment" in filter_criteria:
                entry_sentiment = entry.metadata.get("sentiment", "neutral")
                if entry_sentiment != filter_criteria["sentiment"]:
                    include = False
            
            # Filter by minimum confidence
            if "min_confidence" in filter_criteria:
                extraction_confidence = entry.metadata.get("extraction_confidence", 0.5)
                if extraction_confidence < filter_criteria["min_confidence"]:
                    include = False
            
            # Filter by content length
            if "min_length" in filter_criteria:
                if len(entry.content) < filter_criteria["min_length"]:
                    include = False
            
            # Filter by topics
            if "topics" in filter_criteria:
                entry_topics = entry.metadata.get("topics", [])
                if not any(topic in entry_topics for topic in filter_criteria["topics"]):
                    include = False
            
            if include:
                filtered_results.append((entry, score))
        
        logger.info(f"Applied filters: {len(results)} -> {len(filtered_results)} results")
        return filtered_results
    
    def _rerank_results(self, query: str, results: List[Tuple[VectorStoreEntry, float]], 
                       k: int) -> List[Tuple[VectorStoreEntry, float]]:
        """Rerank results using LLM"""
        try:
            # Prepare content for reranking
            content_list = []
            for entry, score in results:
                content_list.append({
                    "content": entry.content[:500],  # Limit content length
                    "score": score,
                    "source": entry.source,
                    "topics": entry.metadata.get("topics", [])
                })
            
            # Create reranking prompt
            prompt = f"""
            Given the query: "{query}"
            
            Rank the following content snippets by relevance (1 = most relevant, {len(content_list)} = least relevant):
            
            """
            
            for i, content in enumerate(content_list, 1):
                prompt += f"""
            {i}. Content: {content['content']}
               Source: {content['source']}
               Topics: {', '.join(content['topics'])}
               Original Score: {content['score']:.3f}
            """
            
            prompt += f"\nReturn only the numbers in order of relevance (most relevant first):"
            
            if isinstance(self.llm, OllamaLLM):
                # Use Ollama LLM
                response = self.llm.invoke(prompt)
                ranked_indices = self._parse_ranking_response(response, len(content_list))
            else:
                # Use OpenAI LLM
                messages = [
                    SystemMessage(content="You are a search result ranking expert. Rank the given content snippets by relevance to the query."),
                    HumanMessage(content=prompt)
                ]
                response = self.llm.invoke(messages)
                ranked_indices = self._parse_ranking_response(response.content, len(content_list))
            
            # Reorder results based on ranking
            reranked_results = []
            for idx in ranked_indices:
                if 0 <= idx < len(results):
                    reranked_results.append(results[idx])
            
            # Add any remaining results that weren't ranked
            ranked_indices_set = set(ranked_indices)
            for i, result in enumerate(results):
                if i not in ranked_indices_set:
                    reranked_results.append(result)
            
            return reranked_results[:k]
            
        except Exception as e:
            logger.warning(f"Reranking failed: {e}")
            return results[:k]
    
    def _parse_ranking_response(self, response: str, max_index: int) -> List[int]:
        """Parse LLM response to extract ranking indices"""
        try:
            # Extract numbers from response
            numbers = re.findall(r'\d+', response)
            indices = []
            for num in numbers:
                idx = int(num) - 1  # Convert to 0-based indexing
                if 0 <= idx < max_index and idx not in indices:
                    indices.append(idx)
            return indices
        except Exception as e:
            logger.warning(f"Failed to parse ranking response: {e}")
            return list(range(min(max_index, 5)))  # Return first 5 as fallback
    
    def _generate_context(self, query: str, results: List[Tuple[VectorStoreEntry, float]]) -> str:
        """Generate context from retrieved results"""
        if not results:
            return ""
        
        try:
            # Prepare content for context generation
            content_parts = []
            for entry, score in results[:3]:  # Use top 3 results
                content_parts.append(f"Source: {entry.source}\nContent: {entry.content[:300]}...")
            
            context_text = "\n\n".join(content_parts)
            prompt = f"Based on the query '{query}' and the following retrieved content, provide a concise summary that answers the query:\n\n{context_text}"
            
            if isinstance(self.llm, OllamaLLM):
                # Use Ollama LLM
                response = self.llm.invoke(prompt)
                return response.strip()
            else:
                # Use OpenAI LLM
                messages = [
                    SystemMessage(content="You are a context generation expert. Create a concise summary that answers the query based on the retrieved content."),
                    HumanMessage(content=prompt)
                ]
                response = self.llm.invoke(messages)
                return response.content.strip()
                
        except Exception as e:
            logger.warning(f"Context generation failed: {e}")
            # Fallback to simple concatenation
            return "\n\n".join([entry.content[:200] for entry, _ in results[:3]])
    
    def _calculate_confidence(self, results: List[Tuple[VectorStoreEntry, float]]) -> float:
        """Calculate confidence in retrieval results"""
        if not results:
            return 0.0
        
        # Calculate confidence based on:
        # 1. Average similarity score
        # 2. Score consistency
        # 3. Number of results
        
        scores = [score for _, score in results]
        avg_score = sum(scores) / len(scores)
        
        # Score consistency (lower variance = higher confidence)
        variance = sum((s - avg_score) ** 2 for s in scores) / len(scores)
        consistency = max(0, 1 - variance)
        
        # Number of results factor
        num_factor = min(1.0, len(results) / 5)
        
        # Combined confidence
        confidence = (avg_score * 0.5 + consistency * 0.3 + num_factor * 0.2)
        
        return min(1.0, confidence)
    
    def multi_query_retrieval(self, queries: List[str], k: int = 3) -> Dict[str, RetrievalResult]:
        """Retrieve for multiple queries and combine results"""
        results = {}
        
        for query in queries:
            result = self.retrieve(query, k)
            results[query] = result
        
        return results
    
    def semantic_search(self, query: str, k: int = 5, 
                       semantic_filters: Optional[List[str]] = None) -> RetrievalResult:
        """
        Semantic search with additional semantic filtering
        
        Args:
            query: Search query
            k: Number of results
            semantic_filters: List of semantic concepts to filter by
            
        Returns:
            Retrieval result
        """
        # Initial retrieval
        result = self.retrieve(query, k * 2)
        
        if semantic_filters and self.llm:
            # Apply semantic filtering
            filtered_chunks = []
            for entry, score in result.retrieved_chunks:
                if self._check_semantic_match(entry, semantic_filters):
                    filtered_chunks.append((entry, score))
            
            # Update result with filtered chunks
            result.retrieved_chunks = filtered_chunks[:k]
            result.context = self._generate_context(query, result.retrieved_chunks)
            result.confidence = self._calculate_confidence(result.retrieved_chunks)
            result.metadata["semantic_filters"] = semantic_filters
        
        return result
    
    def _check_semantic_match(self, entry: VectorStoreEntry, semantic_filters: List[str]) -> bool:
        """Check if entry matches semantic filters"""
        try:
            content = entry.content[:1000]  # Limit content for efficiency
            
            prompt = f"""
            Check if the following content matches any of these concepts: {', '.join(semantic_filters)}
            
            Content: {content}
            
            Return only 'YES' if it matches, 'NO' if it doesn't.
            """
            
            messages = [
                SystemMessage(content="You are a semantic matching expert. Determine if content matches given concepts."),
                HumanMessage(content=prompt)
            ]
            
            response = self.llm.invoke(messages)
            return "YES" in response.content.upper()
            
        except Exception as e:
            logger.warning(f"Semantic matching failed: {e}")
            return True  # Default to include if matching fails
    
    def get_retrieval_stats(self, results: List[RetrievalResult]) -> Dict[str, Any]:
        """Get statistics about retrieval results"""
        if not results:
            return {}
        
        total_queries = len(results)
        avg_confidence = sum(r.confidence for r in results) / total_queries
        avg_chunks_per_query = sum(len(r.retrieved_chunks) for r in results) / total_queries
        
        # Source distribution
        all_sources = []
        for result in results:
            for entry, _ in result.retrieved_chunks:
                all_sources.append(entry.source)
        
        source_counts = Counter(all_sources)
        
        # Average similarity scores
        all_scores = []
        for result in results:
            for _, score in result.retrieved_chunks:
                all_scores.append(score)
        
        avg_score = sum(all_scores) / len(all_scores) if all_scores else 0
        
        return {
            "total_queries": total_queries,
            "average_confidence": avg_confidence,
            "average_chunks_per_query": avg_chunks_per_query,
            "average_similarity_score": avg_score,
            "source_distribution": dict(source_counts),
            "queries_with_results": sum(1 for r in results if r.retrieved_chunks)
        }

# Global instance
retrieval_agent = RetrievalAgent()
