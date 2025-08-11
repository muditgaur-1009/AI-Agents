"""
Document loading utilities for various file formats
"""
import os
import re
from typing import List, Dict, Any, Optional
from pathlib import Path
import requests
from bs4 import BeautifulSoup
import pypdf
from docx import Document
from urllib.parse import urlparse
import logging

logger = logging.getLogger(__name__)

class DocumentLoader:
    """Load documents from various sources and formats"""
    
    def __init__(self):
        self.supported_extensions = {
            '.txt': self._load_text,
            '.pdf': self._load_pdf,
            '.docx': self._load_docx,
            '.html': self._load_html,
            '.htm': self._load_html
        }
    
    def load_document(self, source: str) -> Dict[str, Any]:
        """
        Load a document from file path or URL
        
        Args:
            source: File path or URL
            
        Returns:
            Dictionary containing document metadata and content
        """
        try:
            if self._is_url(source):
                return self._load_url(source)
            else:
                return self._load_file(source)
        except Exception as e:
            logger.error(f"Error loading document from {source}: {e}")
            raise
    
    def _is_url(self, source: str) -> bool:
        """Check if source is a URL"""
        try:
            result = urlparse(source)
            return all([result.scheme, result.netloc])
        except:
            return False
    
    def _load_file(self, file_path: str) -> Dict[str, Any]:
        """Load document from file"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = file_path.suffix.lower()
        if extension not in self.supported_extensions:
            raise ValueError(f"Unsupported file extension: {extension}")
        
        loader_func = self.supported_extensions[extension]
        content = loader_func(file_path)
        
        return {
            "source": str(file_path),
            "type": "file",
            "filename": file_path.name,
            "extension": extension,
            "content": content,
            "metadata": {
                "size": file_path.stat().st_size,
                "created": file_path.stat().st_ctime,
                "modified": file_path.stat().st_mtime
            }
        }
    
    def _load_url(self, url: str) -> Dict[str, Any]:
        """Load document from URL"""
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            content_type = response.headers.get('content-type', '').lower()
            
            if 'text/html' in content_type:
                content = self._extract_text_from_html(response.text)
            else:
                content = response.text
            
            return {
                "source": url,
                "type": "url",
                "content": content,
                "metadata": {
                    "content_type": content_type,
                    "status_code": response.status_code,
                    "headers": dict(response.headers)
                }
            }
        except Exception as e:
            logger.error(f"Error loading URL {url}: {e}")
            raise
    
    def _load_text(self, file_path: Path) -> str:
        """Load text file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def _load_pdf(self, file_path: Path) -> str:
        """Load PDF file"""
        text = ""
        try:
            with open(file_path, 'rb') as f:
                pdf_reader = pypdf.PdfReader(f)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            logger.error(f"Error reading PDF {file_path}: {e}")
            raise
        return text
    
    def _load_docx(self, file_path: Path) -> str:
        """Load DOCX file"""
        try:
            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            logger.error(f"Error reading DOCX {file_path}: {e}")
            raise
    
    def _load_html(self, file_path: Path) -> str:
        """Load HTML file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        return self._extract_text_from_html(html_content)
    
    def _extract_text_from_html(self, html_content: str) -> str:
        """Extract text from HTML content"""
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Get text and clean it
        text = soup.get_text()
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        return text
    
    def load_directory(self, directory_path: str, recursive: bool = True) -> List[Dict[str, Any]]:
        """
        Load all supported documents from a directory
        
        Args:
            directory_path: Path to directory
            recursive: Whether to search recursively
            
        Returns:
            List of loaded documents
        """
        directory = Path(directory_path)
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        documents = []
        pattern = "**/*" if recursive else "*"
        
        for file_path in directory.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_extensions:
                try:
                    doc = self.load_document(str(file_path))
                    documents.append(doc)
                except Exception as e:
                    logger.warning(f"Failed to load {file_path}: {e}")
                    continue
        
        return documents

# Global instance
document_loader = DocumentLoader()
