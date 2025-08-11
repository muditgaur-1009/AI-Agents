"""
Ingestion Agent - Handles embedding generation and FAISS vector store operations
"""
import os
import pickle
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import logging
import faiss
from sentence_transformers import SentenceTransformer
from langchain_ollama.embeddings import OllamaEmbeddings
from tqdm import tqdm

from config.config import config
from agents.cleaning_agent import CleanedChunk
from agents.extraction_agent import ExtractedInfo

logger = logging.getLogger(__name__)

@dataclass
class VectorStoreEntry:
    """Represents an entry in the vector store"""
    chunk_id: str
    embedding: np.ndarray
    metadata: Dict[str, Any]
    content: str
    source: str

class IngestionAgent:
    """Agent responsible for embedding generation and vector store management"""
    
    def __init__(self):
        self.config = config.embedding
        self.ollama_config = config.ollama
        self.vector_config = config.vector_store
        self.embedding_model = None
        self.index = None
        self.metadata_store = {}
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize embedding model and FAISS index"""
        try:
            # Initialize embedding model based on configuration
            if self.config.use_ollama:
                # Use Ollama embeddings
                self.embedding_model = OllamaEmbeddings(
                    model=self.config.model_name,
                    base_url=self.config.ollama_base_url
                )
                logger.info(f"Initialized Ollama embedding model: {self.config.model_name}")
            else:
                # Use SentenceTransformer as fallback
                self.embedding_model = SentenceTransformer(
                    self.config.model_name,
                    device=self.config.device
                )
                logger.info(f"Initialized SentenceTransformer model: {self.config.model_name}")
            
            # Create FAISS index
            self._create_index()
            
        except Exception as e:
            logger.error(f"Error initializing models: {e}")
            raise
    
    def _create_index(self):
        """Create FAISS index based on configuration"""
        # Get embedding dimension
        if self.config.use_ollama:
            # For Ollama, we'll use the configured dimension
            dimension = self.config.dimension
        else:
            # For SentenceTransformer, get the actual dimension
            dimension = self.embedding_model.get_sentence_embedding_dimension()
        
        if self.vector_config.index_type == "IndexFlatIP":
            self.index = faiss.IndexFlatIP(dimension)
        elif self.vector_config.index_type == "IndexFlatL2":
            self.index = faiss.IndexFlatL2(dimension)
        elif self.vector_config.index_type == "IndexIVFFlat":
            # Create quantizer
            quantizer = faiss.IndexFlatIP(dimension)
            self.index = faiss.IndexIVFFlat(
                quantizer, 
                dimension, 
                self.vector_config.nlist
            )
        else:
            # Default to IndexFlatIP
            self.index = faiss.IndexFlatIP(dimension)
        
        logger.info(f"Created FAISS index: {self.vector_config.index_type} with dimension {dimension}")
    
    def generate_embeddings(self, cleaned_chunks: List[CleanedChunk], 
                          extracted_info_list: Optional[List[ExtractedInfo]] = None) -> List[VectorStoreEntry]:
        """
        Generate embeddings for cleaned chunks
        
        Args:
            cleaned_chunks: List of cleaned chunks
            extracted_info_list: Optional list of extracted information
            
        Returns:
            List of vector store entries
        """
        try:
            entries = []
            
            # Prepare texts for embedding
            texts = [chunk.cleaned_content for chunk in cleaned_chunks]
            
            # Generate embeddings in batches
            batch_size = config.agent.batch_size
            all_embeddings = []
            
            for i in tqdm(range(0, len(texts), batch_size), desc="Generating embeddings"):
                batch_texts = texts[i:i + batch_size]
                
                if self.config.use_ollama:
                    # Use Ollama embeddings
                    batch_embeddings = self.embedding_model.embed_documents(batch_texts)
                else:
                    # Use SentenceTransformer embeddings
                    batch_embeddings = self.embedding_model.encode(
                        batch_texts, 
                        convert_to_numpy=True,
                        normalize_embeddings=self.config.normalize
                    )
                
                all_embeddings.extend(batch_embeddings)
            
            # Create vector store entries
            for i, (chunk, embedding) in enumerate(zip(cleaned_chunks, all_embeddings)):
                # Convert to numpy array if needed
                if not isinstance(embedding, np.ndarray):
                    embedding = np.array(embedding, dtype=np.float32)
                
                # Normalize if required
                if self.config.normalize and not self.config.use_ollama:
                    embedding = embedding / np.linalg.norm(embedding)
                
                entry = VectorStoreEntry(
                    chunk_id=chunk.original_chunk.chunk_id,
                    embedding=embedding,
                    metadata={
                        "source": chunk.original_chunk.source,
                        "chunk_index": chunk.original_chunk.chunk_index,
                        "cleaning_stats": chunk.cleaning_stats,
                        "embedding_model": self.config.model_name,
                        "embedding_method": "ollama" if self.config.use_ollama else "sentence_transformer"
                    },
                    content=chunk.cleaned_content,
                    source=chunk.original_chunk.source
                )
                entries.append(entry)
            
            logger.info(f"Generated embeddings for {len(entries)} chunks")
            return entries
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def add_to_vector_store(self, entries: List[VectorStoreEntry]) -> Dict[str, Any]:
        """
        Add entries to FAISS vector store
        
        Args:
            entries: List of vector store entries
            
        Returns:
            Dictionary with ingestion statistics
        """
        try:
            if not entries:
                return {"message": "No entries to add"}
            
            # Prepare embeddings for FAISS
            embeddings = np.vstack([entry.embedding for entry in entries])
            
            # Add to FAISS index
            if self.vector_config.index_type == "IndexIVFFlat" and not self.index.is_trained:
                # Train the index if needed
                self.index.train(embeddings)
                logger.info("Trained IVF index")
            
            self.index.add(embeddings)
            
            # Store metadata separately
            for entry in entries:
                self.metadata_store[entry.chunk_id] = {
                    "metadata": entry.metadata,
                    "content": entry.content,
                    "source": entry.source
                }
            
            # Get index statistics
            stats = {
                "entries_added": len(entries),
                "total_vectors": self.index.ntotal,
                "embedding_dimension": embeddings.shape[1],
                "index_type": self.vector_config.index_type,
                "sources": list(set(entry.source for entry in entries))
            }
            
            logger.info(f"Added {len(entries)} entries to vector store. Total: {self.index.ntotal}")
            return stats
            
        except Exception as e:
            logger.error(f"Error adding to vector store: {e}")
            raise
    
    def save_vector_store(self, path: Optional[str] = None) -> str:
        """
        Save vector store to disk
        
        Args:
            path: Optional path to save to
            
        Returns:
            Path where vector store was saved
        """
        if path is None:
            path = config.vector_store_path
        
        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(path), exist_ok=True)
            
            # Save FAISS index
            faiss.write_index(self.index, f"{path}.faiss")
            
            # Save metadata
            with open(f"{path}.metadata", 'wb') as f:
                pickle.dump(self.metadata_store, f)
            
            logger.info(f"Saved vector store to {path}")
            return path
            
        except Exception as e:
            logger.error(f"Error saving vector store: {e}")
            raise
    
    def load_vector_store(self, path: Optional[str] = None) -> bool:
        """
        Load vector store from disk
        
        Args:
            path: Optional path to load from
            
        Returns:
            True if successful
        """
        if path is None:
            path = config.vector_store_path
        
        try:
            # Load FAISS index
            if os.path.exists(f"{path}.faiss"):
                self.index = faiss.read_index(f"{path}.faiss")
                logger.info(f"Loaded FAISS index from {path}.faiss")
            else:
                logger.warning(f"FAISS index not found at {path}.faiss")
                return False
            
            # Load metadata
            if os.path.exists(f"{path}.metadata"):
                with open(f"{path}.metadata", 'rb') as f:
                    self.metadata_store = pickle.load(f)
                logger.info(f"Loaded metadata from {path}.metadata")
            else:
                logger.warning(f"Metadata not found at {path}.metadata")
                self.metadata_store = {}
            
            return True
            
        except Exception as e:
            logger.error(f"Error loading vector store: {e}")
            return False
    
    def get_vector_store_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store"""
        if self.index is None:
            return {"error": "Vector store not initialized"}
        
        stats = {
            "total_vectors": self.index.ntotal,
            "index_type": self.vector_config.index_type,
            "metadata_entries": len(self.metadata_store)
        }
        
        # Get source distribution
        sources = [meta.get("source", "unknown") for meta in self.metadata_store.values()]
        source_counts = {}
        for source in sources:
            source_counts[source] = source_counts.get(source, 0) + 1
        
        stats["source_distribution"] = source_counts
        
        return stats
    
    def search_similar(self, query: str, k: int = 5) -> List[Tuple[VectorStoreEntry, float]]:
        """
        Search for similar vectors
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of (entry, similarity_score) tuples
        """
        try:
            # Generate embedding for query
            if self.config.use_ollama:
                # Use Ollama embeddings
                query_embedding = self.embedding_model.embed_documents([query])
                query_embedding = np.array(query_embedding[0], dtype=np.float32)
            else:
                # Use SentenceTransformer embeddings
                query_embedding = self.embedding_model.encode(
                    [query],
                    convert_to_numpy=True,
                    normalize_embeddings=self.config.normalize
                )[0]
            
            # Normalize query embedding if required
            if self.config.normalize and not self.config.use_ollama:
                query_embedding = query_embedding / np.linalg.norm(query_embedding)
            
            # Reshape for FAISS search
            query_embedding = query_embedding.reshape(1, -1)
            
            # Search in FAISS
            if self.vector_config.index_type == "IndexIVFFlat":
                self.index.nprobe = self.vector_config.nprobe
            
            scores, indices = self.index.search(query_embedding, k)
            
            # Get results
            results = []
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx != -1:  # Valid index
                    # Get chunk_id from metadata store
                    chunk_ids = list(self.metadata_store.keys())
                    if idx < len(chunk_ids):
                        chunk_id = chunk_ids[idx]
                        metadata = self.metadata_store[chunk_id]
                        
                        entry = VectorStoreEntry(
                            chunk_id=chunk_id,
                            embedding=None,  # Not needed for search results
                            metadata=metadata["metadata"],
                            content=metadata["content"],
                            source=metadata["source"]
                        )
                        results.append((entry, float(score)))
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching vector store: {e}")
            return []
    
    def delete_entries(self, chunk_ids: List[str]) -> int:
        """
        Delete entries from vector store (Note: FAISS doesn't support deletion easily)
        
        Args:
            chunk_ids: List of chunk IDs to delete
            
        Returns:
            Number of entries deleted
        """
        # FAISS doesn't support easy deletion, so we'll rebuild the index
        # This is a simplified implementation
        logger.warning("FAISS deletion not implemented. Consider rebuilding index.")
        return 0

# Global instance
ingestion_agent = IngestionAgent()
