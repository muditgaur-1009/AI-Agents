"""
Demo Script - Showcase the Agentic RAG System
"""
import os
import sys
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from rag_orchestrator import rag_orchestrator
from main import AgenticRAGApp

def create_sample_documents():
    """Create sample documents for demonstration"""
    sample_docs = [
        {
            "source": "ai_introduction.txt",
            "type": "file",
            "content": """
            Artificial Intelligence (AI) represents one of the most transformative technologies of our time. 
            It encompasses a broad range of capabilities that enable machines to perform tasks that typically 
            require human intelligence. From natural language processing to computer vision, AI is revolutionizing 
            industries across the globe.
            
            The field of AI has evolved significantly since its inception in the 1950s. Early AI systems were 
            rule-based and limited in scope. However, with the advent of machine learning and deep learning, 
            AI systems have become increasingly sophisticated and capable of handling complex, real-world problems.
            
            Key applications of AI include autonomous vehicles, medical diagnosis, financial trading, and 
            natural language understanding. These applications demonstrate the versatility and potential of 
            AI to improve human lives and transform society.
            """,
            "metadata": {"category": "technology", "sentiment": "positive"}
        },
        {
            "source": "machine_learning_basics.txt",
            "type": "file",
            "content": """
            Machine Learning is a subset of artificial intelligence that focuses on developing algorithms 
            and statistical models that enable computers to improve their performance on specific tasks 
            through experience. Unlike traditional programming, where rules are explicitly defined, 
            machine learning systems learn patterns from data.
            
            There are three main types of machine learning: supervised learning, unsupervised learning, 
            and reinforcement learning. Supervised learning uses labeled training data to learn mappings 
            between inputs and outputs. Unsupervised learning discovers hidden patterns in unlabeled data. 
            Reinforcement learning learns through interaction with an environment to maximize rewards.
            
            Deep learning, a subset of machine learning, uses artificial neural networks with multiple 
            layers to model and understand complex patterns in data. This approach has been particularly 
            successful in areas such as image recognition, natural language processing, and speech recognition.
            """,
            "metadata": {"category": "education", "sentiment": "neutral"}
        },
        {
            "source": "nlp_applications.txt",
            "type": "file",
            "content": """
            Natural Language Processing (NLP) is a field of AI that focuses on the interaction between 
            computers and human language. It involves developing algorithms and models that can understand, 
            interpret, and generate human language in a meaningful way.
            
            Key applications of NLP include sentiment analysis, machine translation, question answering, 
            text summarization, and chatbots. These applications are transforming how we interact with 
            technology and access information.
            
            Recent advances in transformer models like BERT, GPT, and T5 have significantly improved 
            the performance of NLP tasks. These models use attention mechanisms to process sequences 
            of text and capture complex linguistic relationships.
            
            Vector embeddings are numerical representations of text that capture semantic meaning. 
            These embeddings enable computers to understand relationships between words and phrases, 
            making them essential for modern NLP applications.
            """,
            "metadata": {"category": "technology", "sentiment": "positive"}
        },
        {
            "source": "data_science_overview.txt",
            "type": "file",
            "content": """
            Data Science is an interdisciplinary field that combines statistics, computer science, 
            and domain expertise to extract meaningful insights from data. It involves collecting, 
            processing, analyzing, and interpreting large volumes of data to support decision-making.
            
            The data science process typically includes data collection, data cleaning, exploratory 
            data analysis, feature engineering, model building, and model evaluation. Each step is 
            crucial for producing reliable and actionable insights.
            
            Popular tools and technologies in data science include Python, R, SQL, and various 
            machine learning libraries. Visualization tools like Tableau and Power BI help in 
            communicating findings effectively.
            
            Data science has applications in virtually every industry, from healthcare and finance 
            to marketing and sports. It enables organizations to make data-driven decisions and 
            gain competitive advantages.
            """,
            "metadata": {"category": "education", "sentiment": "neutral"}
        }
    ]
    return sample_docs

def run_demo():
    """Run the complete demo"""
    print("🚀 Agentic RAG System Demo")
    print("=" * 50)
    
    # Create sample documents
    print("\n📄 Creating sample documents...")
    sample_docs = create_sample_documents()
    print(f"Created {len(sample_docs)} sample documents")
    
    # Initialize the app
    app = AgenticRAGApp()
    
    # Step 1: Run full pipeline
    print("\n🔄 Running full RAG pipeline...")
    results = app.orchestrator.run_pipeline(sample_docs, "What are the main applications of AI?")
    
    if results["success"]:
        print("✅ Pipeline completed successfully!")
        
        # Print pipeline summary
        app._print_pipeline_summary(results)
        
        # Step 2: Run retrieval queries
        print("\n🔍 Testing retrieval with different queries...")
        
        test_queries = [
            "What is machine learning?",
            "How does natural language processing work?",
            "What are the benefits of data science?",
            "Explain deep learning applications"
        ]
        
        for query in test_queries:
            print(f"\nQuery: {query}")
            retrieval_results = app.run_retrieval(query, k=3)
            
            if retrieval_results["success"]:
                result = retrieval_results["retrieval_result"]
                print(f"  Confidence: {result.confidence:.3f}")
                print(f"  Retrieved chunks: {len(result.retrieved_chunks)}")
                
                # Show top result
                if result.retrieved_chunks:
                    top_entry, top_score = result.retrieved_chunks[0]
                    print(f"  Top result (score: {top_score:.3f}): {top_entry.content[:100]}...")
            else:
                print(f"  Error: {retrieval_results.get('error', 'Unknown error')}")
        
        # Step 3: Create visualizations
        print("\n📊 Creating visualizations...")
        viz_results = app.create_visualizations("demo_visualizations")
        
        if viz_results.get("success"):
            print("✅ Visualizations created successfully!")
            print(f"📁 Saved to: {viz_results['save_path']}")
        else:
            print(f"❌ Visualization error: {viz_results.get('error', 'Unknown error')}")
        
        # Step 4: Show system status
        print("\n📈 System Status:")
        status = app.get_status()
        
    else:
        print("❌ Pipeline failed!")
        app._print_errors(results["errors"])

def run_interactive_demo():
    """Run interactive demo with user input"""
    print("🎯 Interactive Agentic RAG System Demo")
    print("=" * 50)
    
    app = AgenticRAGApp()
    
    # Check if vector store exists
    status = app.get_status()
    if not status.get("vector_store_available", False):
        print("⚠️  No vector store found. Running full pipeline first...")
        sample_docs = create_sample_documents()
        results = app.orchestrator.run_pipeline(sample_docs)
        if not results["success"]:
            print("❌ Failed to create vector store. Exiting.")
            return
    
    print("✅ Vector store ready!")
    
    while True:
        print("\n" + "-" * 30)
        print("Available commands:")
        print("1. search <query> - Search for information")
        print("2. visualize - Create visualizations")
        print("3. status - Show system status")
        print("4. quit - Exit demo")
        print("-" * 30)
        
        try:
            command = input("\nEnter command: ").strip().lower()
            
            if command.startswith("search "):
                query = command[7:]  # Remove "search " prefix
                if query:
                    print(f"\n🔍 Searching for: {query}")
                    results = app.run_retrieval(query, k=5)
                else:
                    print("❌ Please provide a search query")
            
            elif command == "visualize":
                print("\n📊 Creating visualizations...")
                results = app.create_visualizations("interactive_visualizations")
                if results.get("success"):
                    print("✅ Visualizations created!")
                else:
                    print(f"❌ Error: {results.get('error', 'Unknown error')}")
            
            elif command == "status":
                app.get_status()
            
            elif command == "quit":
                print("👋 Goodbye!")
                break
            
            else:
                print("❌ Unknown command. Please try again.")
                
        except KeyboardInterrupt:
            print("\n👋 Demo interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Agentic RAG System Demo")
    parser.add_argument("--interactive", "-i", action="store_true", 
                       help="Run interactive demo")
    
    args = parser.parse_args()
    
    if args.interactive:
        run_interactive_demo()
    else:
        run_demo()
