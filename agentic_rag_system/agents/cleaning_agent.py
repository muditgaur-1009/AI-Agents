"""
Cleaning Agent - Cleans and preprocesses text data
"""
import re
import string
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging
import unicodedata
from collections import Counter

from agents.chunking_agent import Chunk
from agents.extraction_agent import ExtractedInfo

logger = logging.getLogger(__name__)

@dataclass
class CleanedChunk:
    """Represents a cleaned document chunk"""
    original_chunk: Chunk
    cleaned_content: str
    cleaning_stats: Dict[str, Any]
    metadata: Dict[str, Any]

class CleaningAgent:
    """Agent responsible for cleaning and preprocessing text data"""
    
    def __init__(self):
        self.noise_patterns = [
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+',  # URLs
            r'[^\w\s\.\,\!\?\;\:\-\(\)]',  # Special characters except basic punctuation
            r'\s+',  # Multiple whitespaces
            r'^\s+|\s+$',  # Leading/trailing whitespace
        ]
        
        self.html_tags = re.compile(r'<[^>]+>')
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        self.phone_pattern = re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b')
        
    def clean_chunk(self, chunk: Chunk, extracted_info: Optional[ExtractedInfo] = None) -> CleanedChunk:
        """
        Clean a single chunk
        
        Args:
            chunk: Document chunk
            extracted_info: Optional extracted information for context-aware cleaning
            
        Returns:
            Cleaned chunk
        """
        try:
            original_content = chunk.content
            cleaned_content = original_content
            
            # Track cleaning operations
            cleaning_stats = {
                "original_length": len(original_content),
                "operations_applied": [],
                "characters_removed": 0
            }
            
            # Step 1: Remove HTML tags
            if self.html_tags.search(cleaned_content):
                cleaned_content = self.html_tags.sub(' ', cleaned_content)
                cleaning_stats["operations_applied"].append("html_tags_removed")
            
            # Step 2: Normalize unicode
            cleaned_content = unicodedata.normalize('NFKC', cleaned_content)
            cleaning_stats["operations_applied"].append("unicode_normalized")
            
            # Step 3: Remove URLs
            url_count = len(re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', cleaned_content))
            if url_count > 0:
                cleaned_content = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', cleaned_content)
                cleaning_stats["operations_applied"].append(f"urls_removed_{url_count}")
            
            # Step 4: Remove emails (optional - based on context)
            if extracted_info and any(ent.get("label") == "EMAIL" for ent in extracted_info.entities):
                email_count = len(self.email_pattern.findall(cleaned_content))
                if email_count > 0:
                    cleaned_content = self.email_pattern.sub('[EMAIL]', cleaned_content)
                    cleaning_stats["operations_applied"].append(f"emails_replaced_{email_count}")
            
            # Step 5: Remove phone numbers (optional - based on context)
            if extracted_info and any(ent.get("label") == "PHONE" for ent in extracted_info.entities):
                phone_count = len(self.phone_pattern.findall(cleaned_content))
                if phone_count > 0:
                    cleaned_content = self.phone_pattern.sub('[PHONE]', cleaned_content)
                    cleaning_stats["operations_applied"].append(f"phones_replaced_{phone_count}")
            
            # Step 6: Remove excessive punctuation
            cleaned_content = re.sub(r'[!]{2,}', '!', cleaned_content)
            cleaned_content = re.sub(r'[?]{2,}', '?', cleaned_content)
            cleaned_content = re.sub(r'[.]{3,}', '...', cleaned_content)
            cleaning_stats["operations_applied"].append("excessive_punctuation_removed")
            
            # Step 7: Normalize whitespace
            cleaned_content = re.sub(r'\s+', ' ', cleaned_content)
            cleaned_content = cleaned_content.strip()
            cleaning_stats["operations_applied"].append("whitespace_normalized")
            
            # Step 8: Remove non-printable characters
            cleaned_content = ''.join(char for char in cleaned_content if char.isprintable() or char in '\n\t')
            cleaning_stats["operations_applied"].append("non_printable_removed")
            
            # Step 9: Context-aware cleaning based on extracted info
            if extracted_info:
                cleaned_content = self._context_aware_cleaning(cleaned_content, extracted_info, cleaning_stats)
            
            # Calculate final stats
            cleaning_stats["final_length"] = len(cleaned_content)
            cleaning_stats["characters_removed"] = cleaning_stats["original_length"] - cleaning_stats["final_length"]
            cleaning_stats["reduction_percentage"] = (cleaning_stats["characters_removed"] / cleaning_stats["original_length"]) * 100 if cleaning_stats["original_length"] > 0 else 0
            
            return CleanedChunk(
                original_chunk=chunk,
                cleaned_content=cleaned_content,
                cleaning_stats=cleaning_stats,
                metadata={
                    "cleaning_method": "comprehensive",
                    "extracted_info_used": extracted_info is not None
                }
            )
            
        except Exception as e:
            logger.error(f"Error cleaning chunk {chunk.chunk_id}: {e}")
            # Return original chunk as fallback
            return CleanedChunk(
                original_chunk=chunk,
                cleaned_content=chunk.content,
                cleaning_stats={"error": str(e)},
                metadata={"cleaning_failed": True}
            )
    
    def clean_chunks(self, chunks: List[Chunk], extracted_info_list: Optional[List[ExtractedInfo]] = None) -> List[CleanedChunk]:
        """
        Clean multiple chunks
        
        Args:
            chunks: List of document chunks
            extracted_info_list: Optional list of extracted information
            
        Returns:
            List of cleaned chunks
        """
        cleaned_chunks = []
        
        for i, chunk in enumerate(chunks):
            try:
                extracted_info = extracted_info_list[i] if extracted_info_list and i < len(extracted_info_list) else None
                cleaned_chunk = self.clean_chunk(chunk, extracted_info)
                cleaned_chunks.append(cleaned_chunk)
            except Exception as e:
                logger.warning(f"Failed to clean chunk {chunk.chunk_id}: {e}")
                continue
        
        logger.info(f"Cleaned {len(cleaned_chunks)} chunks")
        return cleaned_chunks
    
    def _context_aware_cleaning(self, content: str, extracted_info: ExtractedInfo, stats: Dict[str, Any]) -> str:
        """Apply context-aware cleaning based on extracted information"""
        cleaned_content = content
        
        # If sentiment is negative, be more careful with cleaning
        if extracted_info.sentiment == "negative":
            # Preserve more punctuation for emphasis
            cleaned_content = re.sub(r'[!]{3,}', '!!', cleaned_content)
            stats["operations_applied"].append("sentiment_aware_punctuation")
        
        # If entities are present, ensure they're preserved
        if extracted_info.entities:
            # Make sure entity text is not accidentally modified
            for entity in extracted_info.entities:
                entity_text = entity["text"]
                if entity_text in cleaned_content:
                    # Ensure proper spacing around entities
                    cleaned_content = re.sub(f'\\b{re.escape(entity_text)}\\b', f' {entity_text} ', cleaned_content)
            stats["operations_applied"].append("entity_preservation")
        
        # If keywords are technical terms, preserve them
        if extracted_info.keywords:
            for keyword in extracted_info.keywords:
                if keyword in cleaned_content.lower():
                    # Ensure technical terms are not split
                    pattern = re.compile(re.escape(keyword), re.IGNORECASE)
                    cleaned_content = pattern.sub(f' {keyword} ', cleaned_content)
            stats["operations_applied"].append("keyword_preservation")
        
        return cleaned_content
    
    def get_cleaning_stats(self, cleaned_chunks: List[CleanedChunk]) -> Dict[str, Any]:
        """Get comprehensive cleaning statistics"""
        if not cleaned_chunks:
            return {}
        
        total_original_length = sum(chunk.cleaning_stats.get("original_length", 0) for chunk in cleaned_chunks)
        total_final_length = sum(chunk.cleaning_stats.get("final_length", 0) for chunk in cleaned_chunks)
        total_characters_removed = sum(chunk.cleaning_stats.get("characters_removed", 0) for chunk in cleaned_chunks)
        
        # Collect all operations applied
        all_operations = []
        for chunk in cleaned_chunks:
            operations = chunk.cleaning_stats.get("operations_applied", [])
            all_operations.extend(operations)
        
        operation_counts = Counter(all_operations)
        
        # Calculate average reduction
        avg_reduction = sum(chunk.cleaning_stats.get("reduction_percentage", 0) for chunk in cleaned_chunks) / len(cleaned_chunks)
        
        return {
            "total_chunks_cleaned": len(cleaned_chunks),
            "total_original_characters": total_original_length,
            "total_final_characters": total_final_length,
            "total_characters_removed": total_characters_removed,
            "average_reduction_percentage": avg_reduction,
            "operation_frequency": dict(operation_counts),
            "cleaning_efficiency": (total_characters_removed / total_original_length) * 100 if total_original_length > 0 else 0
        }
    
    def validate_cleaning(self, cleaned_chunk: CleanedChunk) -> Dict[str, Any]:
        """Validate the quality of cleaning"""
        validation_results = {
            "is_valid": True,
            "issues": [],
            "quality_score": 1.0
        }
        
        content = cleaned_chunk.cleaned_content
        
        # Check for empty content
        if not content.strip():
            validation_results["is_valid"] = False
            validation_results["issues"].append("empty_content")
            validation_results["quality_score"] = 0.0
        
        # Check for excessive reduction
        reduction = cleaned_chunk.cleaning_stats.get("reduction_percentage", 0)
        if reduction > 50:
            validation_results["issues"].append("excessive_reduction")
            validation_results["quality_score"] *= 0.5
        
        # Check for readability (basic heuristics)
        sentences = re.split(r'[.!?]+', content)
        avg_sentence_length = sum(len(s.split()) for s in sentences if s.strip()) / len([s for s in sentences if s.strip()]) if sentences else 0
        
        if avg_sentence_length > 50:
            validation_results["issues"].append("long_sentences")
            validation_results["quality_score"] *= 0.8
        
        # Check for preserved structure
        if len(content.split('\n')) > 1 and not any('\n' in s for s in sentences):
            validation_results["issues"].append("structure_preserved")
        
        return validation_results

# Global instance
cleaning_agent = CleaningAgent()
