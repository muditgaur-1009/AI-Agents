#!/usr/bin/env python3
"""
Quick test to verify Ollama imports are working
"""
import sys
from pathlib import Path

# Add the project root to the path
sys.path.append(str(Path(__file__).parent))

def test_imports():
    """Test if the Ollama imports work correctly"""
    print("🧪 Testing Ollama imports...")
    
    try:
        # Test OllamaEmbeddings import
        from langchain_ollama import OllamaEmbeddings
        print("✅ OllamaEmbeddings import: OK")
        
        # Test OllamaLLM import
        from langchain_ollama import OllamaLLM
        print("✅ OllamaLLM import: OK")
        
        # Test config import
        from config.config import config
        print("✅ Config import: OK")
        
        print(f"   Ollama Base URL: {config.ollama.base_url}")
        print(f"   Embedding Model: {config.ollama.embedding_model}")
        print(f"   LLM Model: {config.ollama.llm_model}")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False
    except Exception as e:
        print(f"⚠️  Warning: {e}")
        return True

if __name__ == "__main__":
    success = test_imports()
    if success:
        print("\n🎉 All imports working! You can now run the main system.")
    else:
        print("\n❌ Import test failed. Please check your dependencies.")
