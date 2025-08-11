"""
Vector Store Visualizer - Visualizes vector store data and embeddings
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import List, Dict, Any, Optional, Tuple
import logging
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, MDS
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

from config.config import config
from agents.ingestion_agent import VectorStoreEntry, ingestion_agent

logger = logging.getLogger(__name__)

class VectorVisualizer:
    """Visualizes vector store data and embeddings"""
    
    def __init__(self):
        self.config = config.visualization
        self.colors = plt.cm.Set3(np.linspace(0, 1, 12))
        
    def create_embedding_visualization(self, entries: List[VectorStoreEntry], 
                                     method: str = "umap", 
                                     max_points: int = 1000) -> Dict[str, Any]:
        """
        Create 2D visualization of embeddings
        
        Args:
            entries: List of vector store entries
            method: Dimensionality reduction method (umap, tsne, pca, mds)
            max_points: Maximum number of points to visualize
            
        Returns:
            Dictionary with visualization data and metadata
        """
        try:
            if not entries:
                return {"error": "No entries provided"}
            
            # Limit number of points for performance
            if len(entries) > max_points:
                entries = entries[:max_points]
                logger.info(f"Limited visualization to {max_points} points")
            
            # Extract embeddings
            embeddings = np.vstack([entry.embedding for entry in entries if entry.embedding is not None])
            
            if embeddings.shape[0] == 0:
                return {"error": "No valid embeddings found"}
            
            # Apply dimensionality reduction
            if method == "umap":
                try:
                    import umap
                    reducer = umap.UMAP(
                        n_neighbors=self.config.n_neighbors,
                        min_dist=self.config.min_dist,
                        random_state=self.config.random_state
                    )
                    coords_2d = reducer.fit_transform(embeddings)
                except ImportError:
                    logger.warning("UMAP not available, falling back to t-SNE")
                    method = "tsne"
            
            if method == "tsne":
                reducer = TSNE(
                    n_components=2,
                    random_state=self.config.random_state,
                    perplexity=min(30, len(embeddings) - 1)
                )
                coords_2d = reducer.fit_transform(embeddings)
            
            elif method == "pca":
                reducer = PCA(n_components=2, random_state=self.config.random_state)
                coords_2d = reducer.fit_transform(embeddings)
            
            elif method == "mds":
                reducer = MDS(n_components=2, random_state=self.config.random_state)
                coords_2d = reducer.fit_transform(embeddings)
            
            else:
                return {"error": f"Unknown method: {method}"}
            
            # Prepare data for visualization
            sources = [entry.source for entry in entries[:len(coords_2d)]]
            unique_sources = list(set(sources))
            source_colors = {source: self.colors[i % len(self.colors)] for i, source in enumerate(unique_sources)}
            
            # Create plotly figure
            fig = go.Figure()
            
            for source in unique_sources:
                mask = [s == source for s in sources]
                x_coords = coords_2d[mask, 0]
                y_coords = coords_2d[mask, 1]
                
                fig.add_trace(go.Scatter(
                    x=x_coords,
                    y=y_coords,
                    mode='markers',
                    name=source,
                    text=[f"Source: {entry.source}<br>Chunk: {entry.chunk_id}" 
                          for entry, mask_val in zip(entries[:len(coords_2d)], mask) if mask_val],
                    hovertemplate='%{text}<extra></extra>',
                    marker=dict(size=8, opacity=0.7)
                ))
            
            fig.update_layout(
                title=f"Embedding Visualization ({method.upper()})",
                xaxis_title=f"{method.upper()} Component 1",
                yaxis_title=f"{method.upper()} Component 2",
                hovermode='closest',
                width=800,
                height=600
            )
            
            return {
                "figure": fig,
                "coordinates": coords_2d.tolist(),
                "sources": sources,
                "method": method,
                "metadata": {
                    "total_points": len(coords_2d),
                    "unique_sources": len(unique_sources),
                    "embedding_dimension": embeddings.shape[1]
                }
            }
            
        except Exception as e:
            logger.error(f"Error creating embedding visualization: {e}")
            return {"error": str(e)}
    
    def create_similarity_matrix(self, entries: List[VectorStoreEntry], 
                               max_entries: int = 50) -> Dict[str, Any]:
        """
        Create similarity matrix visualization
        
        Args:
            entries: List of vector store entries
            max_entries: Maximum number of entries to include
            
        Returns:
            Dictionary with similarity matrix data
        """
        try:
            if len(entries) > max_entries:
                entries = entries[:max_entries]
                logger.info(f"Limited similarity matrix to {max_entries} entries")
            
            # Extract embeddings
            embeddings = np.vstack([entry.embedding for entry in entries if entry.embedding is not None])
            
            if embeddings.shape[0] == 0:
                return {"error": "No valid embeddings found"}
            
            # Calculate similarity matrix
            similarity_matrix = cosine_similarity(embeddings)
            
            # Create labels
            labels = [f"{entry.source}_{entry.chunk_id}" for entry in entries[:len(embeddings)]]
            
            # Create plotly heatmap
            fig = go.Figure(data=go.Heatmap(
                z=similarity_matrix,
                x=labels,
                y=labels,
                colorscale='Viridis',
                zmin=0,
                zmax=1
            ))
            
            fig.update_layout(
                title="Similarity Matrix",
                xaxis_title="Chunks",
                yaxis_title="Chunks",
                width=800,
                height=600
            )
            
            return {
                "figure": fig,
                "similarity_matrix": similarity_matrix.tolist(),
                "labels": labels,
                "metadata": {
                    "matrix_size": similarity_matrix.shape,
                    "mean_similarity": float(np.mean(similarity_matrix)),
                    "max_similarity": float(np.max(similarity_matrix)),
                    "min_similarity": float(np.min(similarity_matrix))
                }
            }
            
        except Exception as e:
            logger.error(f"Error creating similarity matrix: {e}")
            return {"error": str(e)}
    
    def create_cluster_analysis(self, entries: List[VectorStoreEntry], 
                              n_clusters: int = 5) -> Dict[str, Any]:
        """
        Create cluster analysis visualization
        
        Args:
            entries: List of vector store entries
            n_clusters: Number of clusters to create
            
        Returns:
            Dictionary with cluster analysis data
        """
        try:
            if not entries:
                return {"error": "No entries provided"}
            
            # Extract embeddings
            embeddings = np.vstack([entry.embedding for entry in entries if entry.embedding is not None])
            
            if embeddings.shape[0] == 0:
                return {"error": "No valid embeddings found"}
            
            # Apply clustering
            kmeans = KMeans(n_clusters=min(n_clusters, len(embeddings)), random_state=42)
            cluster_labels = kmeans.fit_predict(embeddings)
            
            # Reduce to 2D for visualization
            pca = PCA(n_components=2, random_state=42)
            coords_2d = pca.fit_transform(embeddings)
            
            # Create plotly figure
            fig = go.Figure()
            
            for cluster_id in range(max(cluster_labels) + 1):
                mask = cluster_labels == cluster_id
                x_coords = coords_2d[mask, 0]
                y_coords = coords_2d[mask, 1]
                
                fig.add_trace(go.Scatter(
                    x=x_coords,
                    y=y_coords,
                    mode='markers',
                    name=f'Cluster {cluster_id}',
                    text=[f"Cluster: {cluster_id}<br>Source: {entry.source}<br>Chunk: {entry.chunk_id}" 
                          for entry, mask_val in zip(entries[:len(coords_2d)], mask) if mask_val],
                    hovertemplate='%{text}<extra></extra>',
                    marker=dict(size=8, opacity=0.7)
                ))
            
            fig.update_layout(
                title="Cluster Analysis",
                xaxis_title="PCA Component 1",
                yaxis_title="PCA Component 2",
                hovermode='closest',
                width=800,
                height=600
            )
            
            # Analyze clusters
            cluster_analysis = {}
            for cluster_id in range(max(cluster_labels) + 1):
                mask = cluster_labels == cluster_id
                cluster_entries = [entry for entry, mask_val in zip(entries[:len(coords_2d)], mask) if mask_val]
                
                sources = [entry.source for entry in cluster_entries]
                source_counts = {}
                for source in sources:
                    source_counts[source] = source_counts.get(source, 0) + 1
                
                cluster_analysis[f"cluster_{cluster_id}"] = {
                    "size": len(cluster_entries),
                    "source_distribution": source_counts,
                    "sample_chunks": [entry.chunk_id for entry in cluster_entries[:3]]
                }
            
            return {
                "figure": fig,
                "cluster_labels": cluster_labels.tolist(),
                "cluster_analysis": cluster_analysis,
                "coordinates": coords_2d.tolist(),
                "metadata": {
                    "n_clusters": max(cluster_labels) + 1,
                    "total_points": len(cluster_labels),
                    "clustering_method": "KMeans"
                }
            }
            
        except Exception as e:
            logger.error(f"Error creating cluster analysis: {e}")
            return {"error": str(e)}
    
    def create_source_distribution(self, entries: List[VectorStoreEntry]) -> Dict[str, Any]:
        """
        Create source distribution visualization
        
        Args:
            entries: List of vector store entries
            
        Returns:
            Dictionary with source distribution data
        """
        try:
            if not entries:
                return {"error": "No entries provided"}
            
            # Count sources
            sources = [entry.source for entry in entries]
            source_counts = {}
            for source in sources:
                source_counts[source] = source_counts.get(source, 0) + 1
            
            # Create pie chart
            fig = go.Figure(data=[go.Pie(
                labels=list(source_counts.keys()),
                values=list(source_counts.values()),
                hole=0.3
            )])
            
            fig.update_layout(
                title="Source Distribution",
                width=600,
                height=400
            )
            
            return {
                "figure": fig,
                "source_counts": source_counts,
                "metadata": {
                    "total_entries": len(entries),
                    "unique_sources": len(source_counts)
                }
            }
            
        except Exception as e:
            logger.error(f"Error creating source distribution: {e}")
            return {"error": str(e)}
    
    def create_embedding_statistics(self, entries: List[VectorStoreEntry]) -> Dict[str, Any]:
        """
        Create embedding statistics visualization
        
        Args:
            entries: List of vector store entries
            
        Returns:
            Dictionary with embedding statistics
        """
        try:
            if not entries:
                return {"error": "No entries provided"}
            
            # Extract embeddings
            embeddings = np.vstack([entry.embedding for entry in entries if entry.embedding is not None])
            
            if embeddings.shape[0] == 0:
                return {"error": "No valid embeddings found"}
            
            # Calculate statistics
            embedding_norms = np.linalg.norm(embeddings, axis=1)
            embedding_means = np.mean(embeddings, axis=1)
            embedding_stds = np.std(embeddings, axis=1)
            
            # Create subplots
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Embedding Norms', 'Embedding Means', 'Embedding Stds', 'Norm Distribution'),
                specs=[[{"secondary_y": False}, {"secondary_y": False}],
                       [{"secondary_y": False}, {"secondary_y": False}]]
            )
            
            # Norms histogram
            fig.add_trace(
                go.Histogram(x=embedding_norms, name="Norms", nbinsx=30),
                row=1, col=1
            )
            
            # Means histogram
            fig.add_trace(
                go.Histogram(x=embedding_means, name="Means", nbinsx=30),
                row=1, col=2
            )
            
            # Stds histogram
            fig.add_trace(
                go.Histogram(x=embedding_stds, name="Stds", nbinsx=30),
                row=2, col=1
            )
            
            # Norm distribution by source
            sources = [entry.source for entry in entries[:len(embedding_norms)]]
            unique_sources = list(set(sources))
            
            for source in unique_sources:
                mask = [s == source for s in sources]
                source_norms = embedding_norms[mask]
                
                fig.add_trace(
                    go.Box(y=source_norms, name=source, showlegend=False),
                    row=2, col=2
                )
            
            fig.update_layout(
                title="Embedding Statistics",
                width=1000,
                height=800
            )
            
            return {
                "figure": fig,
                "statistics": {
                    "mean_norm": float(np.mean(embedding_norms)),
                    "std_norm": float(np.std(embedding_norms)),
                    "mean_embedding_mean": float(np.mean(embedding_means)),
                    "mean_embedding_std": float(np.mean(embedding_stds)),
                    "embedding_dimension": embeddings.shape[1]
                },
                "metadata": {
                    "total_embeddings": len(embeddings),
                    "embedding_shape": embeddings.shape
                }
            }
            
        except Exception as e:
            logger.error(f"Error creating embedding statistics: {e}")
            return {"error": str(e)}
    
    def create_dashboard(self, entries: List[VectorStoreEntry]) -> Dict[str, Any]:
        """
        Create a comprehensive dashboard with multiple visualizations
        
        Args:
            entries: List of vector store entries
            
        Returns:
            Dictionary with dashboard data
        """
        try:
            dashboard = {
                "embedding_viz": self.create_embedding_visualization(entries),
                "similarity_matrix": self.create_similarity_matrix(entries),
                "cluster_analysis": self.create_cluster_analysis(entries),
                "source_distribution": self.create_source_distribution(entries),
                "embedding_stats": self.create_embedding_statistics(entries)
            }
            
            return dashboard
            
        except Exception as e:
            logger.error(f"Error creating dashboard: {e}")
            return {"error": str(e)}

# Global instance
vector_visualizer = VectorVisualizer()
