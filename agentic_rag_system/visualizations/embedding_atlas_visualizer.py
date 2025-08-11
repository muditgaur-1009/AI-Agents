"""
Embedding Atlas Visualizer - Integrates with Embedding Atlas for interactive visualization
"""
import numpy as np
import json
import os
from typing import List, Dict, Any, Optional
import logging
import requests
from datetime import datetime

from agents.ingestion_agent import VectorStoreEntry

logger = logging.getLogger(__name__)

class EmbeddingAtlasVisualizer:
    """Integrates with Embedding Atlas for interactive embedding visualization"""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("EMBEDDING_ATLAS_API_KEY")
        self.base_url = "https://api.embedding-atlas.com/v1"
        
    def create_atlas_visualization(self, entries: List[VectorStoreEntry], 
                                 dataset_name: str = "agentic_rag_dataset") -> Dict[str, Any]:
        """
        Create an Embedding Atlas visualization
        
        Args:
            entries: List of vector store entries
            dataset_name: Name for the dataset in Embedding Atlas
            
        Returns:
            Dictionary with visualization data and metadata
        """
        try:
            if not entries:
                return {"error": "No entries provided"}
            
            # Prepare data for Embedding Atlas
            atlas_data = self._prepare_atlas_data(entries, dataset_name)
            
            # Create visualization
            if self.api_key:
                # Use Embedding Atlas API
                return self._create_api_visualization(atlas_data)
            else:
                # Create local visualization data
                return self._create_local_visualization(atlas_data)
                
        except Exception as e:
            logger.error(f"Error creating Embedding Atlas visualization: {e}")
            return {"error": str(e)}
    
    def _prepare_atlas_data(self, entries: List[VectorStoreEntry], dataset_name: str) -> Dict[str, Any]:
        """Prepare data for Embedding Atlas format"""
        try:
            # Extract embeddings and metadata
            embeddings = []
            metadata = []
            labels = []
            
            for entry in entries:
                if entry.embedding is not None:
                    embeddings.append(entry.embedding.tolist())
                    
                    # Create metadata
                    entry_metadata = {
                        "chunk_id": entry.chunk_id,
                        "source": entry.source,
                        "content_length": len(entry.content),
                        "embedding_model": entry.metadata.get("embedding_model", "unknown"),
                        "extraction_confidence": entry.metadata.get("extraction_confidence", 0.0),
                        "sentiment": entry.metadata.get("sentiment", "neutral"),
                        "topics": entry.metadata.get("topics", []),
                        "keywords": entry.metadata.get("keywords", []),
                        "entities": entry.metadata.get("entities", [])
                    }
                    metadata.append(entry_metadata)
                    
                    # Create label
                    label = f"{entry.source}_{entry.chunk_id}"
                    labels.append(label)
            
            return {
                "dataset_name": dataset_name,
                "embeddings": embeddings,
                "metadata": metadata,
                "labels": labels,
                "created_at": datetime.now().isoformat(),
                "total_entries": len(embeddings)
            }
            
        except Exception as e:
            logger.error(f"Error preparing Atlas data: {e}")
            raise
    
    def _create_api_visualization(self, atlas_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create visualization using Embedding Atlas API"""
        try:
            # Prepare API request
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "dataset_name": atlas_data["dataset_name"],
                "embeddings": atlas_data["embeddings"],
                "metadata": atlas_data["metadata"],
                "labels": atlas_data["labels"]
            }
            
            # Make API request
            response = requests.post(
                f"{self.base_url}/visualizations",
                headers=headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return {
                    "visualization_url": result.get("visualization_url"),
                    "embedding_id": result.get("embedding_id"),
                    "dataset_id": result.get("dataset_id"),
                    "metadata": {
                        "api_used": True,
                        "total_embeddings": atlas_data["total_entries"],
                        "created_at": atlas_data["created_at"]
                    }
                }
            else:
                logger.warning(f"Embedding Atlas API failed: {response.status_code}")
                return self._create_local_visualization(atlas_data)
                
        except Exception as e:
            logger.warning(f"Embedding Atlas API error: {e}")
            return self._create_local_visualization(atlas_data)
    
    def _create_local_visualization(self, atlas_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create local visualization data for Embedding Atlas"""
        try:
            # Create visualization configuration
            viz_config = {
                "type": "scatter",
                "method": "umap",
                "n_neighbors": 15,
                "min_dist": 0.1,
                "random_state": 42
            }
            
            # Create metadata for visualization
            viz_metadata = {
                "dataset_name": atlas_data["dataset_name"],
                "total_embeddings": atlas_data["total_entries"],
                "embedding_dimension": len(atlas_data["embeddings"][0]) if atlas_data["embeddings"] else 0,
                "visualization_config": viz_config,
                "created_at": atlas_data["created_at"]
            }
            
            # Create source distribution
            sources = [meta["source"] for meta in atlas_data["metadata"]]
            source_counts = {}
            for source in sources:
                source_counts[source] = source_counts.get(source, 0) + 1
            
            viz_metadata["source_distribution"] = source_counts
            
            return {
                "visualization_data": {
                    "embeddings": atlas_data["embeddings"],
                    "metadata": atlas_data["metadata"],
                    "labels": atlas_data["labels"],
                    "config": viz_config
                },
                "metadata": viz_metadata,
                "local_visualization": True,
                "instructions": "Use this data with Embedding Atlas or similar visualization tools"
            }
            
        except Exception as e:
            logger.error(f"Error creating local visualization: {e}")
            raise
    
    def create_interactive_dashboard(self, entries: List[VectorStoreEntry]) -> Dict[str, Any]:
        """
        Create an interactive dashboard with Embedding Atlas
        
        Args:
            entries: List of vector store entries
            
        Returns:
            Dictionary with dashboard configuration
        """
        try:
            # Create main visualization
            main_viz = self.create_atlas_visualization(entries, "main_dashboard")
            
            # Create source-specific visualizations
            sources = list(set(entry.source for entry in entries))
            source_viz = {}
            
            for source in sources[:5]:  # Limit to 5 sources
                source_entries = [entry for entry in entries if entry.source == source]
                if source_entries:
                    source_viz[source] = self.create_atlas_visualization(
                        source_entries, 
                        f"source_{source.replace(' ', '_')}"
                    )
            
            # Create dashboard configuration
            dashboard = {
                "main_visualization": main_viz,
                "source_visualizations": source_viz,
                "dashboard_config": {
                    "title": "Agentic RAG System - Embedding Atlas Dashboard",
                    "description": "Interactive visualization of document embeddings",
                    "total_entries": len(entries),
                    "unique_sources": len(sources),
                    "created_at": datetime.now().isoformat()
                }
            }
            
            return dashboard
            
        except Exception as e:
            logger.error(f"Error creating interactive dashboard: {e}")
            return {"error": str(e)}
    
    def export_visualization_data(self, entries: List[VectorStoreEntry], 
                                export_path: str = "embedding_atlas_data.json") -> str:
        """
        Export visualization data for Embedding Atlas
        
        Args:
            entries: List of vector store entries
            export_path: Path to export the data
            
        Returns:
            Path where data was exported
        """
        try:
            # Prepare data
            atlas_data = self._prepare_atlas_data(entries, "exported_dataset")
            
            # Add export metadata
            atlas_data["export_info"] = {
                "exported_at": datetime.now().isoformat(),
                "export_format": "embedding_atlas",
                "total_embeddings": len(atlas_data["embeddings"])
            }
            
            # Export to file
            with open(export_path, 'w') as f:
                json.dump(atlas_data, f, indent=2)
            
            logger.info(f"Exported visualization data to {export_path}")
            return export_path
            
        except Exception as e:
            logger.error(f"Error exporting visualization data: {e}")
            raise
    
    def create_embedding_comparison(self, entries_list: List[List[VectorStoreEntry]], 
                                  dataset_names: List[str]) -> Dict[str, Any]:
        """
        Create comparison visualization for multiple datasets
        
        Args:
            entries_list: List of entry lists for different datasets
            dataset_names: Names for each dataset
            
        Returns:
            Dictionary with comparison data
        """
        try:
            if len(entries_list) != len(dataset_names):
                raise ValueError("Number of entry lists must match number of dataset names")
            
            comparisons = {}
            
            for entries, name in zip(entries_list, dataset_names):
                viz = self.create_atlas_visualization(entries, name)
                comparisons[name] = viz
            
            # Create comparison metadata
            comparison_metadata = {
                "datasets": dataset_names,
                "total_datasets": len(dataset_names),
                "created_at": datetime.now().isoformat()
            }
            
            return {
                "comparisons": comparisons,
                "metadata": comparison_metadata
            }
            
        except Exception as e:
            logger.error(f"Error creating embedding comparison: {e}")
            return {"error": str(e)}
    
    def get_visualization_stats(self, entries: List[VectorStoreEntry]) -> Dict[str, Any]:
        """Get statistics for visualization"""
        try:
            if not entries:
                return {"error": "No entries provided"}
            
            # Basic stats
            total_entries = len(entries)
            valid_embeddings = sum(1 for entry in entries if entry.embedding is not None)
            
            # Source distribution
            sources = [entry.source for entry in entries]
            source_counts = {}
            for source in sources:
                source_counts[source] = source_counts.get(source, 0) + 1
            
            # Embedding dimension
            embedding_dims = [len(entry.embedding) for entry in entries if entry.embedding is not None]
            avg_dim = sum(embedding_dims) / len(embedding_dims) if embedding_dims else 0
            
            # Sentiment distribution
            sentiments = [entry.metadata.get("sentiment", "neutral") for entry in entries]
            sentiment_counts = {}
            for sentiment in sentiments:
                sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1
            
            return {
                "total_entries": total_entries,
                "valid_embeddings": valid_embeddings,
                "embedding_quality": valid_embeddings / total_entries if total_entries > 0 else 0,
                "average_embedding_dimension": avg_dim,
                "source_distribution": source_counts,
                "sentiment_distribution": sentiment_counts,
                "unique_sources": len(source_counts)
            }
            
        except Exception as e:
            logger.error(f"Error getting visualization stats: {e}")
            return {"error": str(e)}

# Global instance
embedding_atlas_visualizer = EmbeddingAtlasVisualizer()
