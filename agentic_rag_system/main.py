"""
Main Application - Agentic RAG System CLI
"""
import argparse
import json
import logging
import os
import sys
from typing import Dict, Any, List
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from rag_orchestrator import rag_orchestrator
from utils.document_loader import document_loader
from agents.ingestion_agent import ingestion_agent
from agents.retrieval_agent import retrieval_agent
from visualizations.vector_visualizer import vector_visualizer
from visualizations.embedding_atlas_visualizer import embedding_atlas_visualizer

class AgenticRAGApp:
    """Main application class for the Agentic RAG System"""
    
    def __init__(self):
        self.orchestrator = rag_orchestrator
    
    def run_full_pipeline(self, documents_path: str = None, query: str = "") -> Dict[str, Any]:
        """
        Run the complete RAG pipeline
        
        Args:
            documents_path: Path to documents directory or file
            query: Optional query for retrieval
            
        Returns:
            Pipeline results
        """
        try:
            logger.info("Starting full RAG pipeline...")
            
            # Load documents if path provided
            documents = []
            if documents_path:
                if os.path.isfile(documents_path):
                    doc = document_loader.load_document(documents_path)
                    documents.append(doc)
                elif os.path.isdir(documents_path):
                    documents = document_loader.load_directory(documents_path)
                else:
                    logger.warning(f"Path not found: {documents_path}")
            
            # Run pipeline
            results = self.orchestrator.run_pipeline(documents, query)
            
            if results["success"]:
                logger.info("Pipeline completed successfully!")
                self._print_pipeline_summary(results)
            else:
                logger.error("Pipeline failed!")
                self._print_errors(results["errors"])
            
            return results
            
        except Exception as e:
            logger.error(f"Error running pipeline: {e}")
            return {"success": False, "error": str(e)}
    
    def run_retrieval(self, query: str, k: int = 5) -> Dict[str, Any]:
        """
        Run retrieval only
        
        Args:
            query: Search query
            k: Number of results to retrieve
            
        Returns:
            Retrieval results
        """
        try:
            logger.info(f"Running retrieval for query: {query}")
            
            results = self.orchestrator.run_retrieval_only(query, k)
            
            if results["success"]:
                logger.info("Retrieval completed successfully!")
                self._print_retrieval_results(results)
            else:
                logger.error("Retrieval failed!")
                print(f"Error: {results.get('error', 'Unknown error')}")
            
            return results
            
        except Exception as e:
            logger.error(f"Error running retrieval: {e}")
            return {"success": False, "error": str(e)}
    
    def create_visualizations(self, save_path: str = "visualizations") -> Dict[str, Any]:
        """
        Create visualizations for existing vector store
        
        Args:
            save_path: Path to save visualizations
            
        Returns:
            Visualization results
        """
        try:
            logger.info("Creating visualizations...")
            
            # Load vector store
            if not ingestion_agent.load_vector_store():
                return {"error": "No vector store found. Please run the pipeline first."}
            
            # Get all entries
            entries = []
            for chunk_id, metadata in ingestion_agent.metadata_store.items():
                entry = type('VectorStoreEntry', (), {
                    'chunk_id': chunk_id,
                    'embedding': None,  # We don't need embeddings for visualization
                    'metadata': metadata["metadata"],
                    'content': metadata["content"],
                    'source': metadata["source"]
                })()
                entries.append(entry)
            
            # Create visualizations
            vector_viz = vector_visualizer.create_dashboard(entries)
            atlas_viz = embedding_atlas_visualizer.create_interactive_dashboard(entries)
            
            # Save visualizations
            os.makedirs(save_path, exist_ok=True)
            
            # Save vector visualizations
            if "embedding_viz" in vector_viz and "figure" in vector_viz["embedding_viz"]:
                vector_viz["embedding_viz"]["figure"].write_html(f"{save_path}/embedding_visualization.html")
            
            if "similarity_matrix" in vector_viz and "figure" in vector_viz["similarity_matrix"]:
                vector_viz["similarity_matrix"]["figure"].write_html(f"{save_path}/similarity_matrix.html")
            
            if "cluster_analysis" in vector_viz and "figure" in vector_viz["cluster_analysis"]:
                vector_viz["cluster_analysis"]["figure"].write_html(f"{save_path}/cluster_analysis.html")
            
            if "source_distribution" in vector_viz and "figure" in vector_viz["source_distribution"]:
                vector_viz["source_distribution"]["figure"].write_html(f"{save_path}/source_distribution.html")
            
            # Save embedding atlas data
            atlas_data_path = f"{save_path}/embedding_atlas_data.json"
            embedding_atlas_visualizer.export_visualization_data(entries, atlas_data_path)
            
            logger.info(f"Visualizations saved to {save_path}")
            
            return {
                "success": True,
                "vector_visualizations": vector_viz,
                "embedding_atlas_visualization": atlas_viz,
                "save_path": save_path
            }
            
        except Exception as e:
            logger.error(f"Error creating visualizations: {e}")
            return {"success": False, "error": str(e)}
    
    def get_status(self) -> Dict[str, Any]:
        """Get system status"""
        try:
            status = self.orchestrator.get_pipeline_status()
            self._print_status(status)
            return status
        except Exception as e:
            logger.error(f"Error getting status: {e}")
            return {"error": str(e)}
    
    def _print_pipeline_summary(self, results: Dict[str, Any]):
        """Print pipeline summary"""
        print("\n" + "="*50)
        print("PIPELINE SUMMARY")
        print("="*50)
        
        if "pipeline_stats" in results:
            stats = results["pipeline_stats"]
            
            if "documents_loaded" in stats:
                print(f"Documents loaded: {stats['documents_loaded']}")
            
            if "chunking" in stats:
                chunk_stats = stats["chunking"]
                print(f"Chunks created: {chunk_stats.get('total_chunks', 0)}")
                print(f"Average chunk length: {chunk_stats.get('avg_chunk_length', 0):.0f} chars")
            
            if "extraction" in stats:
                ext_stats = stats["extraction"]
                print(f"Entities extracted: {ext_stats.get('total_entities_extracted', 0)}")
                print(f"Keywords extracted: {ext_stats.get('total_keywords_extracted', 0)}")
            
            if "cleaning" in stats:
                clean_stats = stats["cleaning"]
                print(f"Chunks cleaned: {clean_stats.get('total_chunks_cleaned', 0)}")
                print(f"Characters removed: {clean_stats.get('total_characters_removed', 0)}")
            
            if "ingestion" in stats:
                ingest_stats = stats["ingestion"]
                print(f"Vectors stored: {ingest_stats.get('total_vectors', 0)}")
        
        if "retrieval_results" in results and results["retrieval_results"]:
            print(f"\nRetrieval query: {results['retrieval_results'].get('query', 'N/A')}")
            if "result" in results["retrieval_results"]:
                result = results["retrieval_results"]["result"]
                print(f"Retrieved chunks: {len(result.get('retrieved_chunks', []))}")
                print(f"Confidence: {result.get('confidence', 0):.3f}")
        
        print("="*50)
    
    def _print_retrieval_results(self, results: Dict[str, Any]):
        """Print retrieval results"""
        print("\n" + "="*50)
        print("RETRIEVAL RESULTS")
        print("="*50)
        
        if "retrieval_result" in results:
            result = results["retrieval_result"]
            
            print(f"Query: {result.query}")
            print(f"Confidence: {result.confidence:.3f}")
            print(f"Retrieved chunks: {len(result.retrieved_chunks)}")
            
            print("\nTop results:")
            for i, (entry, score) in enumerate(result.retrieved_chunks[:3], 1):
                print(f"\n{i}. Score: {score:.3f}")
                print(f"   Source: {entry.source}")
                print(f"   Content: {entry.content[:200]}...")
        
        print("="*50)
    
    def _print_status(self, status: Dict[str, Any]):
        """Print system status"""
        print("\n" + "="*50)
        print("SYSTEM STATUS")
        print("="*50)
        
        print(f"Vector store available: {status.get('vector_store_available', False)}")
        
        if "vector_store_stats" in status:
            stats = status["vector_store_stats"]
            print(f"Total vectors: {stats.get('total_vectors', 0)}")
            print(f"Index type: {stats.get('index_type', 'N/A')}")
            print(f"Metadata entries: {stats.get('metadata_entries', 0)}")
        
        print("="*50)
    
    def _print_errors(self, errors: List[str]):
        """Print error messages"""
        print("\n" + "="*50)
        print("ERRORS")
        print("="*50)
        
        for error in errors:
            print(f"• {error}")
        
        print("="*50)

def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(description="Agentic RAG System")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Full pipeline command
    pipeline_parser = subparsers.add_parser("pipeline", help="Run full RAG pipeline")
    pipeline_parser.add_argument("--documents", "-d", help="Path to documents directory or file")
    pipeline_parser.add_argument("--query", "-q", help="Query for retrieval")
    
    # Retrieval command
    retrieval_parser = subparsers.add_parser("retrieve", help="Run retrieval only")
    retrieval_parser.add_argument("query", help="Search query")
    retrieval_parser.add_argument("--k", type=int, default=5, help="Number of results to retrieve")
    
    # Visualization command
    viz_parser = subparsers.add_parser("visualize", help="Create visualizations")
    viz_parser.add_argument("--output", "-o", default="visualizations", help="Output directory for visualizations")
    
    # Status command
    status_parser = subparsers.add_parser("status", help="Get system status")
    
    args = parser.parse_args()
    
    app = AgenticRAGApp()
    
    if args.command == "pipeline":
        app.run_full_pipeline(args.documents, args.query or "")
    elif args.command == "retrieve":
        app.run_retrieval(args.query, args.k)
    elif args.command == "visualize":
        app.create_visualizations(args.output)
    elif args.command == "status":
        app.get_status()
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
