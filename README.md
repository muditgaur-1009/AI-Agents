# 🤖 AI-Agents

A comprehensive collection of **AI agent projects** built with [LangChain](https://www.langchain.com/) and [LangGraph](https://langchain-ai.github.io/langgraph/), demonstrating diverse patterns for building autonomous AI systems — from RAG pipelines and multi-agent orchestration to voice assistants, domain-specific advisors, and real-time data processors.

---

## 📁 Repository Structure

```
AI-Agents/
├── Agents/                    # Core agent building blocks (RAG, Memory, Web Search)
├── Agent_Chunker/             # Document chunking pipeline
├── agentic_cybersecurity/     # Log anomaly detection with BERT
├── agentic_rag_system/        # Enterprise multi-agent RAG system
├── callback_agent/            # Customer callback assistant
├── car_manual agent/          # Car manual Q&A (Streamlit)
├── cocktail_agent/            # Cocktail recommender
├── deep research/             # Multi-agent deep research with PDF reports
├── Graph_Basics/              # LangGraph tutorial notebooks
├── Human in Loop/             # Human-in-the-loop approval workflow
├── jarvis/                    # Voice assistant (GUI + STT/TTS)
├── Memory-managment/          # Multi-type memory system
├── os-agent/                  # Natural language OS command agent
├── React-sales-agent/         # Streamlit sales AI
├── restraunt_rlhf_agent/      # Restaurant feedback & RLHF system
├── sales_lead_generator/      # Autonomous lead generation
├── scraper_agent/             # General-purpose web scraper
├── spotify project/           # Psychological music recommendation
├── supply chain project/      # Geopolitical risk management
├── system-designer-agent/     # System architecture designer
├── adventure.py               # Weekend adventure planner
├── calorie_agent.py           # Health & calorie tracker
├── github_agent.py            # GitHub repository agent
├── news_scrapper.py           # Agentic news aggregator
├── nova.py                    # Motivational coaching agent
├── real_estate_advisor.py     # Real estate investment advisor
├── sensor.py                  # Mobile sensor data & activity detector
├── social_media.py            # Social media content creator
└── basics.txt                 # LangGraph core concepts reference
```

---

## 🗂️ Project Descriptions

### Standalone Files

#### `adventure.py` — Weekend Adventure Planner
An AI agent that plans weekend adventure activities using a ReAct loop. It searches for activities by type, location, and budget; analyses ratings and difficulty; plans multi-day itineraries; and integrates with Google Calendar.

**Stack:** LangGraph, LangChain, ChatOpenAI

---

#### `calorie_agent.py` — Health & Calorie Tracker
Manages user health profiles and daily food logs. The agent tracks calories, macros, body metrics, and provides personalised nutritional recommendations. All data persists in a local SQLite database.

**Stack:** LangGraph, LangChain, GPT-4, SQLite

---

#### `github_agent.py` — GitHub Repository Agent
Interacts with GitHub via API to search repositories, read issues, create issues, and track pull requests through natural language commands.

**Stack:** LangGraph, LangChain, ChatAnthropic (Claude), GitHub API

---

#### `news_scrapper.py` — Agentic News Aggregator
Asynchronously scrapes multiple RSS feeds (CNN, BBC, Reuters, NPR, Washington Post), extracts and cleans article content, runs sentiment analysis, builds a FAISS knowledge base, and generates a structured news digest.

**Stack:** LangGraph, LangChain, Ollama, FAISS, BeautifulSoup, asyncio

---

#### `nova.py` — Motivational Coaching Agent
A personality-aware motivational system that tracks goals, recognises emotional state, gathers resources (articles, videos, tools), and delivers personalised feedback. Uses SQLite for conversation history and deque-based memory buffers.

**Stack:** LangGraph, LangChain, ChatOpenAI, Tavily, SQLite, Streamlit

---

#### `real_estate_advisor.py` — Real Estate Investment Advisor
Classifies investment goals (cash flow, appreciation, flipping), assesses risk tolerance, evaluates properties (ROI, cap rate), and delivers location-specific market insights.

**Stack:** LangGraph, LangChain, ChatOpenAI, DuckDuckGoSearch, SerpAPI

---

#### `sensor.py` — Mobile Sensor Data & Activity Detector
Processes accelerometer, gyroscope, magnetometer, GPS, pressure, and temperature data. Detects activities (walking, running, stationary), flags anomalies, and stores readings in SQLite.

**Stack:** LangGraph, NumPy, SQLite

---

#### `social_media.py` — Social Media Content Creator
A compact ReAct agent that generates platform-optimised social media posts, trending hashtags, and performs sentiment analysis on generated content.

**Stack:** LangGraph, Ollama, LangChain

---

### Project Directories

#### `Agents/` — Core Agent Building Blocks

| File | Description |
|------|-------------|
| `Memory_agent.py` | Conversation history agent with file-based message logging |
| `Rag_agent.py` | PDF retrieval agent using Google Gemini + ChromaDB |
| `Tavily_agent.py` | Web search and analysis agent using Tavily |
| `agent_bot.py` | Simple conversational chatbot |
| `rag.py` | RAG pipeline (PyPDF → ChromaDB → Ollama) |
| `rag_visualizer.py` | NetworkX/Matplotlib graph visualisation of RAG results |

**Stack:** LangGraph, LangChain, Ollama, Google Generative AI, ChromaDB, Tavily, NetworkX

---

#### `Agent_Chunker/` — Document Chunking Pipeline
Classifies documents semantically (technical, legal, narrative, etc.) and applies the optimal chunking strategy (heading-based, fixed-size, semantic). Supports PDF, DOCX, HTML, and TXT. Stores resulting chunks in a FAISS vector store.

**Stack:** LangChain, FAISS, SentenceTransformers, PDFPlumber, python-docx

---

#### `agentic_cybersecurity/` — Log Anomaly Detection
Uses BERT embeddings and Isolation Forest to detect anomalies in system logs. Extracts timestamps and severity, retrains automatically, and persists log history in SQLite.

**Stack:** Transformers (BERT), Sentence-Transformers, PyTorch, scikit-learn, SQLite

---

#### `agentic_rag_system/` — Enterprise Multi-Agent RAG System
The most sophisticated project in the repository — a fully orchestrated multi-agent RAG pipeline with interactive visualisations.

**Architecture:**

```
Document Input
     │
     ▼
Chunking Agent ──► Extraction Agent ──► Cleaning Agent
                                              │
                                              ▼
                                       Ingestion Agent (FAISS)
                                              │
                                              ▼
                                       Retrieval Agent
                                              │
                                              ▼
                                         LLM Answer
```

| Component | Role |
|-----------|------|
| `chunking_agent.py` | Multi-strategy document chunking |
| `extraction_agent.py` | NLP-based information extraction |
| `cleaning_agent.py` | Context-aware text preprocessing |
| `ingestion_agent.py` | FAISS vector store + embedding management |
| `retrieval_agent.py` | Query enhancement, retrieval, and LLM reranking |
| `rag_orchestrator.py` | LangGraph workflow coordinator |
| `visualizations/` | 2D/3D Plotly embeddings (UMAP, t-SNE, PCA) |
| `main.py` | CLI (`pipeline`, `retrieve`, `visualize`, `status`) |

See [`agentic_rag_system/README.md`](agentic_rag_system/README.md) for full documentation.

**Stack:** LangGraph, FAISS, Ollama, Sentence-Transformers, spaCy, Plotly

---

#### `callback_agent/` — Customer Callback Assistant
Collects caller information, categorises the request, maps it to preset answers, and schedules a callback if needed. Implements a multi-node LangGraph workflow.

**Stack:** LangGraph, ChatOpenAI

---

#### `car_manual agent/` — Car Manual Q&A (Streamlit)
Uploads and processes car manual PDFs, accepts text or voice queries, and responds using an ensemble retriever (BM25 + semantic). Features BLIP image processing and cross-encoder reranking. Includes a Streamlit UI with agent-thinking display.

**Stack:** Streamlit, Transformers, Google Generative AI, ChromaDB, PyTorch

---

#### `cocktail_agent/` — Cocktail Recommender
Maintains an in-memory cocktail database and recommends drinks based on available ingredients, dietary restrictions, alcohol content preference, and difficulty level. Provides step-by-step preparation guidance.

**Stack:** LangGraph, dataclass-based state management

---

#### `deep research/` — Multi-Agent Deep Research
Orchestrates three agents — a Clarifying Agent, an Instruction Clarifier, and a Research Agent — to perform deep research on complex topics. Generates structured PDF reports with bibliography using ReportLab.

**Stack:** LangGraph, Tavily, ReportLab, Pandas

---

#### `Graph_Basics/` — LangGraph Tutorial Notebooks
Jupyter notebooks introducing LangGraph concepts step by step.

| Notebook | Topic |
|----------|-------|
| `Hello_world.ipynb` | First LangGraph graph |
| `sequential_graph.ipynb` | Sequential node execution |
| `conditional_agent.ipynb` | Conditional edge routing |
| `multiple_input.ipynb` | Handling multiple inputs |

---

#### `Human in Loop/` — Human-in-the-Loop Approval Workflow
Demonstrates the LangGraph interrupt mechanism: an AI suggestion node proposes an action, then pauses for human approval or modification before proceeding.

**Stack:** LangGraph

---

#### `jarvis/` — Voice Assistant

| File | Description |
|------|-------------|
| `app.py` | Tkinter GUI with chat display, STT/TTS, and web browsing |
| `app2.py` | Alternative implementation |
| `refined.py` | Refined voice assistant version |

**Stack:** Tkinter, speech_recognition, pyttsx3, Transformers, subprocess

---

#### `Memory-managment/` — Multi-Type Memory System
Integrates four memory types in a single agent:
- **Short-term**: Conversation buffer (last N messages)
- **Long-term**: FAISS vector store with semantic retrieval
- **Episodic**: JSON-persisted event history
- **Semantic**: Named fact store

**Stack:** LangGraph, FAISS, OllamaEmbeddings, LangChain

---

#### `os-agent/` — Natural Language OS Command Agent

| File | Description |
|------|-------------|
| `app.py` | Main agent: natural language → OS operations |
| `app1.py` | Alternative implementation |
| `langgraph_cli.py` | CLI interface for LangGraph |

Recognises intents (create file, delete, copy, move, list directory) from natural language, applies safe-mode guards for destructive operations, and keeps a command history.

**Stack:** LangGraph, NLTK, platform OS modules

---

#### `React-sales-agent/` — Streamlit Sales AI

| File | Description |
|------|-------------|
| `sales_agent.py` | Core ReAct sales agent logic |
| `app.py` | Streamlit chat UI with streaming responses |

Qualifies leads, suggests deal-closing strategies, and maintains conversation history through a Streamlit interface.

**Stack:** Streamlit, LangChain, LangGraph

---

#### `restraunt_rlhf_agent/` — Restaurant Feedback & RLHF

| File | Description |
|------|-------------|
| `app.py` | Streamlit dashboard with Plotly charts |
| `app1.py` | Alternative implementation |
| `app2.py` | Extended version |

Analyses customer reviews, classifies sentiment, generates responses, and applies RLHF to improve future outputs. Displays real-time metrics in an interactive dashboard.

**Stack:** Streamlit, Plotly, LangGraph, Pandas

---

#### `sales_lead_generator/` — Autonomous Lead Generation
Searches the web with Tavily, scrapes company websites (with rate limiting), extracts contact information (email, phone, key personnel), classifies industry and company size, and scores confidence per lead.

**Stack:** LangGraph, Tavily, BeautifulSoup, Requests, Pandas

---

#### `scraper_agent/` — General-Purpose Web Scraper
A lightweight agent that accepts a list of URLs, scrapes content with BeautifulSoup, cleans and structures the output.

**Stack:** LangGraph, BeautifulSoup, Requests

---

#### `spotify project/` — Psychological Music Recommendation

| File | Description |
|------|-------------|
| `app.py` | Main Streamlit app — Big Five personality + music recommendation |
| `audio_rag.py` | Audio-based RAG system |
| `app1.py` / `app2.py` / `sapp.py` | Alternative / simplified versions |

Assesses Big Five personality traits and musical behaviour patterns (motivation, emotional regulation, social identity, contextual preferences) to generate personalised playlists via the Spotify API.

**Stack:** Streamlit, Spotipy, Plotly, Psychometric questionnaires

---

#### `supply chain project/` — Geopolitical Risk Management
Aggregates multi-source news, classifies geopolitical events by severity (LOW → CRITICAL), identifies affected regions and industries, assesses supply chain impact, and outputs mitigation recommendations.

**Stack:** LangChain, LangGraph, DuckDuckGoSearch, ChatOpenAI

---

#### `system-designer-agent/` — System Architecture Designer
A chain-of-thought agent that analyses requirements, asks clarifying questions (human-in-the-loop interrupts), performs domain modelling, selects a technology stack, and generates architecture documentation.

**Stack:** LangGraph, OllamaLLM, memory checkpointing

---

## 🔧 Technology Stack

### Orchestration & LLM
| Category | Libraries / Services |
|----------|----------------------|
| Agent orchestration | LangGraph, LangChain |
| LLMs (cloud) | OpenAI GPT-4/3.5, Google Gemini, Anthropic Claude |
| LLMs (local) | Ollama (llama3.2, llama3.1, mistral) |

### Storage & Retrieval
| Category | Libraries |
|----------|-----------|
| Vector databases | FAISS, ChromaDB |
| Sparse retrieval | BM25Retriever |
| Relational | SQLite |
| Serialisation | JSON, CSV, Pandas |

### ML & NLP
| Category | Libraries |
|----------|-----------|
| Embeddings | Sentence-Transformers, OllamaEmbeddings, OpenAI Embeddings |
| NLP | spaCy, NLTK, TF-IDF |
| Deep learning | PyTorch, Transformers (BERT, BLIP, Whisper) |
| Classical ML | scikit-learn (Isolation Forest, K-means) |

### UI & Visualisation
| Category | Libraries |
|----------|-----------|
| Web UI | Streamlit |
| Desktop GUI | Tkinter |
| Plotting | Plotly, Matplotlib, NetworkX |

### Data & Web
| Category | Libraries |
|----------|-----------|
| Web search | Tavily, DuckDuckGoSearch, SerpAPI |
| Scraping | BeautifulSoup, Requests |
| APIs | Spotipy (Spotify), GitHub API |
| Document parsing | PDFPlumber, python-docx, ReportLab |

### Audio / Media
| Category | Libraries |
|----------|-----------|
| Speech-to-text | speech_recognition |
| Text-to-speech | pyttsx3 |
| Audio processing | sounddevice, soundfile, torchaudio |
| Image processing | Pillow, BLIP |

---

## 🎯 Design Patterns

| Pattern | Where Used |
|---------|-----------|
| **ReAct (Reason + Act)** | `adventure.py`, `social_media.py`, `React-sales-agent/` |
| **Multi-Agent Orchestration** | `agentic_rag_system/`, `deep research/` |
| **RAG (Retrieval-Augmented Generation)** | `Agents/rag.py`, `Agents/Rag_agent.py`, `agentic_rag_system/`, `car_manual agent/`, `spotify project/audio_rag.py` |
| **Human-in-the-Loop** | `Human in Loop/`, `deep research/`, `system-designer-agent/` |
| **Memory Management** | `Memory-managment/`, `nova.py`, `calorie_agent.py` |
| **State Machine** | All LangGraph projects — nodes + conditional edges |
| **Tool Use** | `adventure.py`, `Agents/Tavily_agent.py`, `os-agent/` |
| **RLHF** | `restraunt_rlhf_agent/` |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- [Ollama](https://ollama.ai) (for local LLM projects)
- API keys as needed: `OPENAI_API_KEY`, `TAVILY_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`

### Install Common Dependencies

```bash
pip install langchain langgraph langchain-openai langchain-ollama
pip install langchain-community faiss-cpu chromadb
pip install streamlit plotly pandas requests beautifulsoup4
```

### Run a Simple Agent

```bash
# Start a basic conversational bot
python Agents/agent_bot.py

# Run the adventure planner
python adventure.py

# Run the calorie tracker
python calorie_agent.py
```

### Run the Enterprise RAG System

```bash
cd agentic_rag_system
pip install -r requirements.txt
ollama pull all-minilm && ollama pull llama3.2:1b
python main.py pipeline
```

### Launch a Streamlit App

```bash
# Sales agent
streamlit run React-sales-agent/app.py

# Car manual Q&A
streamlit run "car_manual agent/app.py"

# Restaurant feedback dashboard
streamlit run restraunt_rlhf_agent/app.py
```

---

## 📚 Learning Path

If you are new to LangGraph and LangChain, work through the projects in this order:

1. **`basics.txt`** — Core concepts (State, Nodes, Edges, Tools, Messages)
2. **`Graph_Basics/`** — Hands-on Jupyter notebooks
3. **`Agents/agent_bot.py`** — Minimal chatbot
4. **`Human in Loop/app.py`** — Adding human approval
5. **`Agents/Tavily_agent.py`** — Adding web search tools
6. **`Memory-managment/memory_agent.py`** — Multiple memory types
7. **`agentic_rag_system/`** — Full enterprise-grade multi-agent system

---

## 📄 License

This project is open source. See individual project files for any specific licence information.
