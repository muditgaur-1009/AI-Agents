"""
Configuration settings for the Agentic RAG System
"""
import os
from typing import Dict, Any
from dataclasses import dataclass

@dataclass
class ChunkingConfig:
    """Configuration for document chunking"""
    chunk_size: int = 1000
    chunk_overlap: int = 200
    chunk_strategy: str = "recursive"  # recursive, sentence, paragraph
    separators: list = None
    
    def __post_init__(self):
        if self.separators is None:
            self.separators = ["\n\n", "\n", " ", ""]

@dataclass
class EmbeddingConfig:
    """Configuration for embeddings"""
    model_name: str = "all-minilm"  # Updated to use Ollama model
    dimension: int = 384
    normalize: bool = True
    device: str = "cpu"
    use_ollama: bool = True  # Flag to use Ollama embeddings
    ollama_base_url: str = "http://localhost:11434"  # Ollama server URL

@dataclass
class OllamaConfig:
    """Configuration for Ollama models"""
    base_url: str = "http://localhost:11434"
    embedding_model: str = "all-minilm"
    llm_model: str = "llama3.2:1b"
    timeout: int = 120
    temperature: float = 0.1

@dataclass
class VectorStoreConfig:
    """Configuration for FAISS vector store"""
    index_type: str = "IndexFlatIP"  # IndexFlatIP, IndexFlatL2, IndexIVFFlat
    nlist: int = 100  # for IVF indices
    nprobe: int = 10  # for IVF indices
    metric: str = "cosine"  # cosine, euclidean

@dataclass
class AgentConfig:
    """Configuration for agents"""
    max_retries: int = 3
    timeout: int = 30
    batch_size: int = 32
    temperature: float = 0.1
    use_ollama_llm: bool = True  # Flag to use Ollama LLM

@dataclass
class VisualizationConfig:
    """Configuration for visualizations"""
    embedding_method: str = "umap"  # umap, tsne, pca
    n_neighbors: int = 15
    min_dist: float = 0.1
    random_state: int = 42
    max_points: int = 10000

class Config:
    """Main configuration class"""
    
    def __init__(self):
        # Environment variables
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "")
        self.data_dir = os.getenv("DATA_DIR", "data")
        self.models_dir = os.getenv("MODELS_DIR", "models")
        self.cache_dir = os.getenv("CACHE_DIR", "cache")
        
        # Configurations
        self.chunking = ChunkingConfig()
        self.embedding = EmbeddingConfig()
        self.ollama = OllamaConfig()
        self.vector_store = VectorStoreConfig()
        self.agent = AgentConfig()
        self.visualization = VisualizationConfig()
        
        # File paths
        self.vector_store_path = os.path.join(self.data_dir, "faiss_index")
        self.embeddings_path = os.path.join(self.data_dir, "embeddings")
        self.documents_path = os.path.join(self.data_dir, "documents")
        
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            "chunking": self.chunking.__dict__,
            "embedding": self.embedding.__dict__,
            "ollama": self.ollama.__dict__,
            "vector_store": self.vector_store.__dict__,
            "agent": self.agent.__dict__,
            "visualization": self.visualization.__dict__,
            "paths": {
                "data_dir": self.data_dir,
                "vector_store_path": self.vector_store_path,
                "embeddings_path": self.embeddings_path,
                "documents_path": self.documents_path
            }
        }

# Global config instance
config = Config()
