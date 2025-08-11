#!/usr/bin/env python3
"""
Test script to check if all dependencies are working correctly
"""
import sys
import importlib

def test_import(module_name, package_name=None):
    """Test if a module can be imported"""
    try:
        if package_name:
            module = importlib.import_module(package_name)
        else:
            module = importlib.import_module(module_name)
        print(f"✅ {module_name}: OK")
        return True
    except ImportError as e:
        print(f"❌ {module_name}: FAILED - {e}")
        return False
    except Exception as e:
        print(f"⚠️  {module_name}: WARNING - {e}")
        return True

def main():
    """Test all required dependencies"""
    print("🧪 Testing Dependencies...\n")
    
    # Core dependencies
    dependencies = [
        ("langgraph", "langgraph"),
        ("langchain", "langchain"),
        ("langchain_openai", "langchain_openai"),
        ("langchain_community", "langchain_community"),
        ("langchain_ollama", "langchain_ollama"),
        ("faiss", "faiss"),
        ("sentence_transformers", "sentence_transformers"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("sklearn", "sklearn"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("plotly", "plotly"),
        ("streamlit", "streamlit"),
        ("pypdf", "pypdf"),
        ("docx", "docx"),
        ("bs4", "beautifulsoup4"),
        ("requests", "requests"),
        ("python-dotenv", "dotenv"),
        ("tqdm", "tqdm"),
        ("rich", "rich"),
        ("click", "click"),
        ("huggingface_hub", "huggingface_hub"),
        ("torch", "torch"),
        ("transformers", "transformers"),
    ]
    
    results = []
    for name, module in dependencies:
        result = test_import(name, module)
        results.append((name, result))
    
    # Summary
    print(f"\n{'='*50}")
    print("DEPENDENCY TEST SUMMARY")
    print('='*50)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{name}: {status}")
    
    print(f"\nOverall: {passed}/{total} dependencies working")
    
    if passed == total:
        print("🎉 All dependencies are working correctly!")
        print("\nYou can now run the main system:")
        print("python main.py pipeline --query 'What is artificial intelligence?'")
    else:
        print("⚠️  Some dependencies failed. Please install missing packages:")
        print("pip install -r requirements.txt")
        
        # Check specific issues
        if not any("langchain_ollama" in name and result for name, result in results):
            print("\nOllama integration issue detected. Try:")
            print("pip install langchain-ollama")
        
        if not any("sentence_transformers" in name and result for name, result in results):
            print("\nSentence transformers issue detected. Try:")
            print("pip install --upgrade sentence-transformers huggingface-hub")

if __name__ == "__main__":
    main()
