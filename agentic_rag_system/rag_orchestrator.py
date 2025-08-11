"""
RAG Orchestrator - Main LangGraph orchestration system for the agentic RAG pipeline
"""
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
import logging
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor
from langchain.schema import BaseMessage, HumanMessage, SystemMessage
import json

from config.config import config
from utils.document_loader import document_loader
from agents.chunking_agent import chunking_agent
from agents.extraction_agent import extraction_agent
from agents.cleaning_agent import cleaning_agent
from agents.ingestion_agent import ingestion_agent
from agents.retrieval_agent import retrieval_agent
from visualizations.vector_visualizer import vector_visualizer
from visualizations.embedding_atlas_visualizer import embedding_atlas_visualizer

logger = logging.getLogger(__name__)

@dataclass
class RAGState:
    """State for the RAG pipeline"""
    # Input
    documents: List[Dict[str, Any]] = None
    query: str = ""
    
    # Processing stages
    chunks: List = None
    extracted_info: List = None
    cleaned_chunks: List = None
    vector_entries: List = None
    
    # Results
    retrieval_results: Dict[str, Any] = None
    visualizations: Dict[str, Any] = None
    
    # Metadata
    pipeline_stats: Dict[str, Any] = None
    errors: List[str] = None
    
    def __post_init__(self):
        if self.documents is None:
            self.documents = []
        if self.chunks is None:
            self.chunks = []
        if self.extracted_info is None:
            self.extracted_info = []
        if self.cleaned_chunks is None:
            self.cleaned_chunks = []
        if self.vector_entries is None:
            self.vector_entries = []
        if self.retrieval_results is None:
            self.retrieval_results = {}
        if self.visualizations is None:
            self.visualizations = {}
        if self.pipeline_stats is None:
            self.pipeline_stats = {}
        if self.errors is None:
            self.errors = []

class RAGOrchestrator:
    """Main orchestrator for the agentic RAG system"""
    
    def __init__(self):
        self.graph = self._create_graph()
        self.app = self.graph.compile()
        
    def _create_graph(self) -> StateGraph:
        """Create the LangGraph workflow"""
        
        # Create state graph
        workflow = StateGraph(RAGState)
        
        # Add nodes
        workflow.add_node("load_documents", self._load_documents_node)
        workflow.add_node("chunk_documents", self._chunk_documents_node)
        workflow.add_node("extract_info", self._extract_info_node)
        workflow.add_node("clean_chunks", self._clean_chunks_node)
        workflow.add_node("generate_embeddings", self._generate_embeddings_node)
        workflow.add_node("store_vectors", self._store_vectors_node)
        workflow.add_node("create_visualizations", self._create_visualizations_node)
        workflow.add_node("retrieve_results", self._retrieve_results_node)
        
        # Define edges
        workflow.set_entry_point("load_documents")
        workflow.add_edge("load_documents", "chunk_documents")
        workflow.add_edge("chunk_documents", "extract_info")
        workflow.add_edge("extract_info", "clean_chunks")
        workflow.add_edge("clean_chunks", "generate_embeddings")
        workflow.add_edge("generate_embeddings", "store_vectors")
        workflow.add_edge("store_vectors", "create_visualizations")
        workflow.add_edge("create_visualizations", "retrieve_results")
        workflow.add_edge("retrieve_results", END)
        
        return workflow
    
    def _load_documents_node(self, state: RAGState) -> RAGState:
        """Load documents from various sources"""
        try:
            logger.info("Loading documents...")
            
            # For now, we'll use sample documents if none provided
            if not state.documents:
                state.documents = self._create_sample_documents()
            
            state.pipeline_stats["documents_loaded"] = len(state.documents)
            logger.info(f"Loaded {len(state.documents)} documents")
            
        except Exception as e:
            error_msg = f"Error loading documents: {e}"
            logger.error(error_msg)
            state.errors.append(error_msg)
        
        return state
    
    def _chunk_documents_node(self, state: RAGState) -> RAGState:
        """Chunk documents into smaller pieces"""
        try:
            logger.info("Chunking documents...")
            
            chunks = chunking_agent.chunk_documents(state.documents)
            state.chunks = chunks
            
            # Get chunking statistics
            chunk_stats = chunking_agent.analyze_chunks(chunks)
            state.pipeline_stats["chunking"] = chunk_stats
            
            logger.info(f"Created {len(chunks)} chunks")
            
        except Exception as e:
            error_msg = f"Error chunking documents: {e}"
            logger.error(error_msg)
            state.errors.append(error_msg)
        
        return state
    
    def _extract_info_node(self, state: RAGState) -> RAGState:
        """Extract information from chunks"""
        try:
            logger.info("Extracting information from chunks...")
            
            extracted_info = extraction_agent.extract_from_chunks(state.chunks)
            state.extracted_info = extracted_info
            
            # Get extraction statistics
            extraction_stats = extraction_agent.get_extraction_stats(extracted_info)
            state.pipeline_stats["extraction"] = extraction_stats
            
            logger.info(f"Extracted information from {len(extracted_info)} chunks")
            
        except Exception as e:
            error_msg = f"Error extracting information: {e}"
            logger.error(error_msg)
            state.errors.append(error_msg)
        
        return state
    
    def _clean_chunks_node(self, state: RAGState) -> RAGState:
        """Clean and preprocess chunks"""
        try:
            logger.info("Cleaning chunks...")
            
            cleaned_chunks = cleaning_agent.clean_chunks(state.chunks, state.extracted_info)
            state.cleaned_chunks = cleaned_chunks
            
            # Get cleaning statistics
            cleaning_stats = cleaning_agent.get_cleaning_stats(cleaned_chunks)
            state.pipeline_stats["cleaning"] = cleaning_stats
            
            logger.info(f"Cleaned {len(cleaned_chunks)} chunks")
            
        except Exception as e:
            error_msg = f"Error cleaning chunks: {e}"
            logger.error(error_msg)
            state.errors.append(error_msg)
        
        return state
    
    def _generate_embeddings_node(self, state: RAGState) -> RAGState:
        """Generate embeddings for cleaned chunks"""
        try:
            logger.info("Generating embeddings...")
            
            vector_entries = ingestion_agent.generate_embeddings(
                state.cleaned_chunks, 
                state.extracted_info
            )
            state.vector_entries = vector_entries
            
            logger.info(f"Generated embeddings for {len(vector_entries)} chunks")
            
        except Exception as e:
            error_msg = f"Error generating embeddings: {e}"
            logger.error(error_msg)
            state.errors.append(error_msg)
        
        return state
    
    def _store_vectors_node(self, state: RAGState) -> RAGState:
        """Store vectors in FAISS index"""
        try:
            logger.info("Storing vectors in FAISS...")
            
            ingestion_stats = ingestion_agent.add_to_vector_store(state.vector_entries)
            state.pipeline_stats["ingestion"] = ingestion_stats
            
            # Save vector store
            ingestion_agent.save_vector_store()
            
            logger.info("Vectors stored successfully")
            
        except Exception as e:
            error_msg = f"Error storing vectors: {e}"
            logger.error(error_msg)
            state.errors.append(error_msg)
        
        return state
    
    def _create_visualizations_node(self, state: RAGState) -> RAGState:
        """Create visualizations"""
        try:
            logger.info("Creating visualizations...")
            
            # Vector store visualizations
            vector_viz = vector_visualizer.create_dashboard(state.vector_entries)
            state.visualizations["vector_store"] = vector_viz
            
            # Embedding Atlas visualizations
            atlas_viz = embedding_atlas_visualizer.create_interactive_dashboard(state.vector_entries)
            state.visualizations["embedding_atlas"] = atlas_viz
            
            logger.info("Visualizations created successfully")
            
        except Exception as e:
            error_msg = f"Error creating visualizations: {e}"
            logger.error(error_msg)
            state.errors.append(error_msg)
        
        return state
    
    def _retrieve_results_node(self, state: RAGState) -> RAGState:
        """Retrieve results for queries"""
        try:
            if state.query:
                logger.info(f"Retrieving results for query: {state.query}")
                
                retrieval_result = retrieval_agent.retrieve(state.query)
                state.retrieval_results = {
                    "query": state.query,
                    "result": retrieval_result
                }
                
                logger.info("Retrieval completed")
            
        except Exception as e:
            error_msg = f"Error retrieving results: {e}"
            logger.error(error_msg)
            state.errors.append(error_msg)
        
        return state
    
    def _create_sample_documents(self) -> List[Dict[str, Any]]:
        """Create sample documents for testing"""
        sample_docs = [
            {
                "source": "sample_doc_1.txt",
                "type": "file",
                "content": """
                Artificial Intelligence (AI) is a branch of computer science that aims to create intelligent machines. 
                These machines can perform tasks that typically require human intelligence, such as visual perception, 
                speech recognition, decision-making, and language translation. AI has applications in various fields 
                including healthcare, finance, transportation, and entertainment.
                
                Machine Learning is a subset of AI that focuses on algorithms and statistical models that enable 
                computers to improve their performance on a specific task through experience. Deep Learning, a 
                subset of machine learning, uses neural networks with multiple layers to model and understand 
                complex patterns in data.
                """,
                "metadata": {
                    "size": 1024,
                    "created": 1234567890,
                    "modified": 1234567890
                }
            },
            {
                "source": "sample_doc_2.txt",
                "type": "file",
                "content": """
                Natural Language Processing (NLP) is a field of AI that focuses on the interaction between 
                computers and human language. It involves developing algorithms and models that can understand, 
                interpret, and generate human language in a meaningful way.
                
                Key applications of NLP include sentiment analysis, machine translation, question answering, 
                and text summarization. Recent advances in transformer models like BERT and GPT have 
                significantly improved the performance of NLP tasks.
                
                Vector embeddings are numerical representations of text that capture semantic meaning. 
                These embeddings enable computers to understand relationships between words and phrases, 
                making them essential for modern NLP applications.
                """,
                "metadata": {
                    "size": 1024,
                    "created": 1234567890,
                    "modified": 1234567890
                }
            }
        ]
        return sample_docs
    
    def run_pipeline(self, documents: Optional[List[Dict[str, Any]]] = None, 
                    query: str = "") -> Dict[str, Any]:
        """
        Run the complete RAG pipeline
        
        Args:
            documents: Optional list of documents to process
            query: Optional query for retrieval
            
        Returns:
            Dictionary with pipeline results
        """
        try:
            # Initialize state
            state = RAGState(
                documents=documents or [],
                query=query
            )
            
            # Run the pipeline
            logger.info("Starting RAG pipeline...")
            final_state = self.app.invoke(state)
            
            # Prepare results
            results = {
                "success": len(final_state.errors) == 0,
                "pipeline_stats": final_state.pipeline_stats,
                "retrieval_results": final_state.retrieval_results,
                "visualizations": final_state.visualizations,
                "errors": final_state.errors
            }
            
            logger.info("RAG pipeline completed successfully")
            return results
            
        except Exception as e:
            logger.error(f"Error running RAG pipeline: {e}")
            return {
                "success": False,
                "error": str(e),
                "pipeline_stats": {},
                "retrieval_results": {},
                "visualizations": {},
                "errors": [str(e)]
            }
    
    def run_retrieval_only(self, query: str, k: int = 5) -> Dict[str, Any]:
        """
        Run only the retrieval part of the pipeline
        
        Args:
            query: Search query
            k: Number of results to retrieve
            
        Returns:
            Dictionary with retrieval results
        """
        try:
            # Load existing vector store
            if not ingestion_agent.load_vector_store():
                return {"error": "No vector store found. Please run the full pipeline first."}
            
            # Perform retrieval
            retrieval_result = retrieval_agent.retrieve(query, k)
            
            return {
                "success": True,
                "query": query,
                "retrieval_result": retrieval_result,
                "vector_store_stats": ingestion_agent.get_vector_store_stats()
            }
            
        except Exception as e:
            logger.error(f"Error in retrieval: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get current status of the pipeline"""
        try:
            # Check if vector store exists
            vector_store_loaded = ingestion_agent.load_vector_store()
            
            status = {
                "vector_store_available": vector_store_loaded,
                "vector_store_stats": ingestion_agent.get_vector_store_stats() if vector_store_loaded else {},
                "config": config.to_dict()
            }
            
            return status
            
        except Exception as e:
            logger.error(f"Error getting pipeline status: {e}")
            return {"error": str(e)}

# Global instance
rag_orchestrator = RAGOrchestrator()
