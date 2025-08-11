"""
Chunking Agent - Intelligently splits documents into chunks
"""
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging
from langchain.text_splitter import RecursiveCharacterTextSplitter, SentenceTransformersTokenTextSplitter
from langchain.schema import Document

from config.config import config

logger = logging.getLogger(__name__)

@dataclass
class Chunk:
    """Represents a document chunk"""
    content: str
    metadata: Dict[str, Any]
    chunk_id: str
    source: str
    chunk_index: int
    start_char: int
    end_char: int

class ChunkingAgent:
    """Agent responsible for intelligently chunking documents"""
    
    def __init__(self):
        self.config = config.chunking
        self.text_splitter = self._create_text_splitter()
    
    def _create_text_splitter(self):
        """Create appropriate text splitter based on configuration"""
        if self.config.chunk_strategy == "recursive":
            return RecursiveCharacterTextSplitter(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                separators=self.config.separators,
                length_function=len
            )
        elif self.config.chunk_strategy == "sentence":
            return SentenceTransformersTokenTextSplitter(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                model_name="gpt2"
            )
        else:
            # Default to recursive
            return RecursiveCharacterTextSplitter(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                separators=self.config.separators,
                length_function=len
            )
    
    def chunk_document(self, document: Dict[str, Any]) -> List[Chunk]:
        """
        Chunk a single document
        
        Args:
            document: Document dictionary with content and metadata
            
        Returns:
            List of chunks
        """
        try:
            content = document["content"]
            metadata = document.get("metadata", {})
            source = document["source"]
            
            # Create langchain Document
            langchain_doc = Document(
                page_content=content,
                metadata=metadata
            )
            
            # Split the document
            split_docs = self.text_splitter.split_documents([langchain_doc])
            
            # Convert to our Chunk format
            chunks = []
            for i, split_doc in enumerate(split_docs):
                chunk = Chunk(
                    content=split_doc.page_content,
                    metadata={**split_doc.metadata, **metadata},
                    chunk_id=f"{source}_{i}",
                    source=source,
                    chunk_index=i,
                    start_char=content.find(split_doc.page_content),
                    end_char=content.find(split_doc.page_content) + len(split_doc.page_content)
                )
                chunks.append(chunk)
            
            logger.info(f"Created {len(chunks)} chunks from document: {source}")
            return chunks
            
        except Exception as e:
            logger.error(f"Error chunking document {document.get('source', 'unknown')}: {e}")
            raise
    
    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Chunk]:
        """
        Chunk multiple documents
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            List of all chunks from all documents
        """
        all_chunks = []
        
        for doc in documents:
            try:
                chunks = self.chunk_document(doc)
                all_chunks.extend(chunks)
            except Exception as e:
                logger.warning(f"Failed to chunk document {doc.get('source', 'unknown')}: {e}")
                continue
        
        logger.info(f"Total chunks created: {len(all_chunks)}")
        return all_chunks
    
    def analyze_chunks(self, chunks: List[Chunk]) -> Dict[str, Any]:
        """
        Analyze chunk statistics
        
        Args:
            chunks: List of chunks
            
        Returns:
            Dictionary with chunk statistics
        """
        if not chunks:
            return {}
        
        chunk_lengths = [len(chunk.content) for chunk in chunks]
        
        stats = {
            "total_chunks": len(chunks),
            "avg_chunk_length": sum(chunk_lengths) / len(chunk_lengths),
            "min_chunk_length": min(chunk_lengths),
            "max_chunk_length": max(chunk_lengths),
            "total_characters": sum(chunk_lengths),
            "sources": list(set(chunk.source for chunk in chunks))
        }
        
        return stats
    
    def optimize_chunking_strategy(self, sample_documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analyze documents and suggest optimal chunking strategy
        
        Args:
            sample_documents: Sample documents to analyze
            
        Returns:
            Dictionary with optimization suggestions
        """
        # Analyze document characteristics
        total_chars = sum(len(doc["content"]) for doc in sample_documents)
        avg_doc_length = total_chars / len(sample_documents)
        
        # Count sentences and paragraphs
        total_sentences = 0
        total_paragraphs = 0
        
        for doc in sample_documents:
            content = doc["content"]
            sentences = re.split(r'[.!?]+', content)
            paragraphs = content.split('\n\n')
            
            total_sentences += len([s for s in sentences if s.strip()])
            total_paragraphs += len([p for p in paragraphs if p.strip()])
        
        avg_sentences_per_doc = total_sentences / len(sample_documents)
        avg_paragraphs_per_doc = total_paragraphs / len(sample_documents)
        
        # Suggest optimal chunk size
        if avg_doc_length < 1000:
            suggested_chunk_size = 500
        elif avg_doc_length < 5000:
            suggested_chunk_size = 1000
        else:
            suggested_chunk_size = 1500
        
        # Suggest chunking strategy
        if avg_sentences_per_doc < 10:
            suggested_strategy = "recursive"
        elif avg_paragraphs_per_doc < 5:
            suggested_strategy = "sentence"
        else:
            suggested_strategy = "recursive"
        
        return {
            "current_config": {
                "chunk_size": self.config.chunk_size,
                "chunk_overlap": self.config.chunk_overlap,
                "strategy": self.config.chunk_strategy
            },
            "document_analysis": {
                "total_documents": len(sample_documents),
                "avg_document_length": avg_doc_length,
                "avg_sentences_per_doc": avg_sentences_per_doc,
                "avg_paragraphs_per_doc": avg_paragraphs_per_doc
            },
            "suggestions": {
                "suggested_chunk_size": suggested_chunk_size,
                "suggested_strategy": suggested_strategy,
                "suggested_overlap": suggested_chunk_size // 5
            }
        }

# Global instance
chunking_agent = ChunkingAgent()
