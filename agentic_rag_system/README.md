# Agentic RAG System

A comprehensive, agentic Retrieval-Augmented Generation (RAG) system built with LangGraph, FAISS, and advanced visualization capabilities. This system implements a multi-agent architecture for intelligent document processing, embedding generation, and retrieval.

## 🚀 Features

### Core Agents
- **Chunking Agent**: Intelligent document chunking with multiple strategies (recursive, sentence-based, paragraph-based)
- **Extraction Agent**: Advanced information extraction using NLP and LLM techniques
- **Cleaning Agent**: Context-aware text cleaning and preprocessing
- **Ingestion Agent**: FAISS vector store management and embedding generation
- **Retrieval Agent**: Intelligent retrieval with query enhancement and reranking

### Visualization
- **Vector Store Visualizer**: Interactive visualizations using Plotly
- **Embedding Atlas Integration**: Advanced embedding visualization and exploration
- **Cluster Analysis**: Automatic clustering and analysis of embeddings
- **Similarity Matrix**: Visual representation of document similarities

### Technology Stack
- **LangGraph**: Agent orchestration and workflow management
- **FAISS**: High-performance vector similarity search
- **Ollama**: Local LLM and embedding models
- **Sentence Transformers**: State-of-the-art embedding generation (fallback)
- **Plotly**: Interactive visualizations
- **spaCy**: Advanced NLP processing

## 📋 Requirements

- Python 3.8+
- Ollama (for local LLM and embedding models)
- OpenAI API key (optional, for enhanced features)
- Embedding Atlas API key (optional, for advanced visualization)

## 🛠️ Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd agentic_rag_system
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Install and set up Ollama**:
```bash
# Install Ollama (follow instructions at https://ollama.ai)
# Then pull the required models:
ollama pull all-minilm
ollama pull llama3.2:1b
```

4. **Set up environment variables** (optional):
```bash
export OPENAI_API_KEY="your-openai-api-key"
export EMBEDDING_ATLAS_API_KEY="your-embedding-atlas-api-key"
```

5. **Install spaCy model** (optional, for enhanced NLP):
```bash
python -m spacy download en_core_web_sm
```

6. **Test the setup**:
```bash
# Quick import test
python quick_test.py

# Full Ollama integration test
python test_ollama_integration.py
```

## 🔧 Configuration

The system supports both Ollama (local) and OpenAI (cloud) models. Configuration is managed in `config/config.py`:

### Ollama Configuration
```python
@dataclass
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    embedding_model: str = "all-minilm"
    llm_model: str = "llama3.2:1b"
    timeout: int = 120
    temperature: float = 0.1
```

### Model Selection
- **Embeddings**: Set `use_ollama=True` in `EmbeddingConfig` to use Ollama embeddings
- **LLM**: Set `use_ollama_llm=True` in `AgentConfig` to use Ollama LLM
- **Fallback**: The system automatically falls back to OpenAI if Ollama is unavailable

## 🚀 Quick Start

### 1. Test the Setup
```bash
# Test imports
python quick_test.py

# Test Ollama integration
python test_ollama_integration.py
```

### 2. Run the Full Pipeline

```bash
# Run with sample documents
python main.py pipeline

# Run with your own documents
python main.py pipeline --documents /path/to/your/documents --query "What is artificial intelligence?"
```

### 3. Run Retrieval Only

```bash
python main.py retrieve "What are the applications of machine learning?"
```

### 4. Create Visualizations

```bash
python main.py visualize --output ./my_visualizations
```

### 5. Check System Status

```bash
python main.py status
```

## 🔧 Troubleshooting

### Common Issues

1. **Import Errors**:
   ```bash
   pip install langchain-ollama
   pip install --upgrade sentence-transformers huggingface-hub
   ```

2. **Ollama Connection Issues**:
   - Make sure Ollama is running: `ollama serve`
   - Check if models are pulled: `ollama list`
   - Verify Ollama is accessible at http://localhost:11434

3. **Model Not Found**:
   ```bash
   ollama pull all-minilm
   ollama pull llama3.2:1b
   ```

4. **Dependency Conflicts**:
   ```bash
   pip install --upgrade -r requirements.txt
   ```

### Testing Your Setup

Run these tests to verify everything is working:

```bash
# Test basic imports
python quick_test.py

# Test Ollama integration
python test_ollama_integration.py

# Test full system
python main.py pipeline --query "test query"
```

## 📁 Project Structure

```
agentic_rag_system/
├── agents/                     # Agent implementations
│   ├── chunking_agent.py      # Document chunking
│   ├── extraction_agent.py    # Information extraction
│   ├── cleaning_agent.py      # Text cleaning
│   ├── ingestion_agent.py     # Vector store management
│   └── retrieval_agent.py     # Intelligent retrieval
├── config/                    # Configuration
│   └── config.py             # System configuration
├── utils/                     # Utilities
│   └── document_loader.py    # Document loading utilities
├── visualizations/            # Visualization components
│   ├── vector_visualizer.py  # Vector store visualizations
│   └── embedding_atlas_visualizer.py  # Embedding Atlas integration
├── data/                      # Data storage
├── rag_orchestrator.py       # Main LangGraph orchestrator
├── main.py                   # CLI application
├── requirements.txt          # Dependencies
└── README.md                # This file
```

## 🎯 Usage Examples

### Python API Usage

```python
from rag_orchestrator import rag_orchestrator

# Run full pipeline
results = rag_orchestrator.run_pipeline(
    documents=your_documents,
    query="What is machine learning?"
)

# Run retrieval only
results = rag_orchestrator.run_retrieval_only(
    query="Explain neural networks",
    k=5
)

# Get system status
status = rag_orchestrator.get_pipeline_status()
```

### Advanced Usage

```python
from agents.chunking_agent import chunking_agent
from agents.extraction_agent import extraction_agent
from agents.cleaning_agent import cleaning_agent
from agents.ingestion_agent import ingestion_agent
from agents.retrieval_agent import retrieval_agent

# Custom chunking strategy
chunks = chunking_agent.chunk_documents(documents)

# Extract information with custom parameters
extracted_info = extraction_agent.extract_from_chunks(chunks)

# Clean chunks with context awareness
cleaned_chunks = cleaning_agent.clean_chunks(chunks, extracted_info)

# Generate embeddings
vector_entries = ingestion_agent.generate_embeddings(cleaned_chunks)

# Store in FAISS
ingestion_agent.add_to_vector_store(vector_entries)

# Retrieve with filtering
results = retrieval_agent.retrieve(
    query="AI applications",
    filter_criteria={"sentiment": "positive"}
)
```

## 📊 Visualization Features

### Vector Store Visualizations
- **Embedding Scatter Plots**: 2D visualization using UMAP, t-SNE, PCA
- **Similarity Matrix**: Heatmap of document similarities
- **Cluster Analysis**: Automatic clustering with K-means
- **Source Distribution**: Pie charts of document sources
- **Embedding Statistics**: Statistical analysis of embeddings

### Embedding Atlas Integration
- **Interactive Dashboards**: Advanced embedding exploration
- **Multi-dataset Comparison**: Compare different document sets
- **Export Capabilities**: Export data for external analysis

## 🔍 Retrieval Features

### Intelligent Retrieval
- **Query Enhancement**: Automatic query improvement using LLM
- **Reranking**: LLM-based result reranking
- **Semantic Filtering**: Filter by semantic concepts
- **Confidence Scoring**: Automatic confidence assessment

### Advanced Filtering
```python
filter_criteria = {
    "sources": ["doc1.pdf", "doc2.pdf"],
    "sentiment": "positive",
    "min_confidence": 0.8,
    "topics": ["machine learning", "AI"]
}
```

## 🛡️ Error Handling

The system includes comprehensive error handling:
- Graceful fallbacks for missing dependencies
- Detailed error logging and reporting
- Automatic recovery from partial failures
- Validation of processing results

## 📈 Performance Optimization

### Batch Processing
- Configurable batch sizes for embedding generation
- Parallel processing where possible
- Memory-efficient processing of large datasets

### FAISS Optimization
- Multiple index types for different use cases
- Configurable search parameters
- Efficient similarity search

## 🔧 Customization

### Adding New Agents
```python
class CustomAgent:
    def process(self, data):
        # Your custom processing logic
        return processed_data

# Integrate with orchestrator
workflow.add_node("custom_agent", custom_agent.process)
```

### Custom Visualizations
```python
from visualizations.vector_visualizer import VectorVisualizer

# Create custom visualization
viz = VectorVisualizer()
custom_viz = viz.create_custom_visualization(entries)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- LangGraph team for the excellent orchestration framework
- FAISS team for the high-performance vector search
- Sentence Transformers for the embedding models
- Plotly for the interactive visualization capabilities

## 📞 Support

For questions and support:
- Create an issue on GitHub
- Check the documentation
- Review the examples in the codebase

## 🔄 Roadmap

- [ ] Web interface with Streamlit
- [ ] Real-time document processing
- [ ] Multi-modal support (images, audio)
- [ ] Advanced caching mechanisms
- [ ] Distributed processing support
- [ ] More embedding models
- [ ] Advanced visualization features
