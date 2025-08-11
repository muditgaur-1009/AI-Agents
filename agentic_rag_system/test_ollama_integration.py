#!/usr/bin/env python3
"""
Test script to verify Ollama integration in the Agentic RAG System
"""
import os
import sys
import logging
from pathlib import Path

# Add the project root to the path
sys.path.append(str(Path(__file__).parent))

from config.config import config
from agents.ingestion_agent import ingestion_agent
from agents.extraction_agent import extraction_agent
from agents.retrieval_agent import retrieval_agent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_ollama_embedding():
    """Test Ollama embedding functionality"""
    print("🧪 Testing Ollama Embedding...")
    
    try:
        # Test embedding generation
        test_texts = ["Hello world", "This is a test document", "AI and machine learning"]
        
        if config.embedding.use_ollama:
            embeddings = ingestion_agent.embedding_model.embed_documents(test_texts)
            print(f"✅ Successfully generated {len(embeddings)} embeddings using Ollama")
            print(f"   Embedding dimension: {len(embeddings[0])}")
            return True
        else:
            print("⚠️  Ollama embeddings not enabled in config")
            return False
            
    except Exception as e:
        print(f"❌ Ollama embedding test failed: {e}")
        return False

def test_ollama_llm():
    """Test Ollama LLM functionality"""
    print("🧪 Testing Ollama LLM...")
    
    try:
        if config.agent.use_ollama_llm and extraction_agent.llm:
            # Test simple text generation
            test_prompt = "What is artificial intelligence?"
            response = extraction_agent.llm.invoke(test_prompt)
            print(f"✅ Successfully generated response using Ollama LLM")
            print(f"   Response length: {len(response)} characters")
            return True
        else:
            print("⚠️  Ollama LLM not enabled or not available")
            return False
            
    except Exception as e:
        print(f"❌ Ollama LLM test failed: {e}")
        return False

def test_configuration():
    """Test configuration settings"""
    print("🧪 Testing Configuration...")
    
    print(f"   Ollama Base URL: {config.ollama.base_url}")
    print(f"   Embedding Model: {config.ollama.embedding_model}")
    print(f"   LLM Model: {config.ollama.llm_model}")
    print(f"   Use Ollama Embeddings: {config.embedding.use_ollama}")
    print(f"   Use Ollama LLM: {config.agent.use_ollama_llm}")
    
    return True

def main():
    """Run all Ollama integration tests"""
    print("🚀 Starting Ollama Integration Tests\n")
    
    tests = [
        ("Configuration", test_configuration),
        ("Ollama Embedding", test_ollama_embedding),
        ("Ollama LLM", test_ollama_llm),
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*50}")
        print(f"Running: {test_name}")
        print('='*50)
        
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print(f"\n{'='*50}")
    print("TEST SUMMARY")
    print('='*50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Ollama integration is working correctly.")
    else:
        print("⚠️  Some tests failed. Please check your Ollama setup.")
        print("\nTroubleshooting tips:")
        print("1. Make sure Ollama is installed and running")
        print("2. Verify the required models are pulled:")
        print("   ollama pull all-minilm")
        print("   ollama pull llama3.2:1b")
        print("3. Check that Ollama is accessible at http://localhost:11434")

if __name__ == "__main__":
    main()
