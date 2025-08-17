import streamlit as st
import tempfile
import os
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import uuid
import asyncio
from pathlib import Path

# Core libraries
import whisper
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import openai
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor, ToolInvocation
from langchain_core.tools import tool
from pydub import AudioSegment
import librosa
import soundfile as sf

# Set page config
st.set_page_config(
    page_title="Agentic Audio RAG",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state with safe defaults
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'documents' not in st.session_state:
    st.session_state.documents = []
if 'embeddings_model' not in st.session_state:
    st.session_state.embeddings_model = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None

@dataclass
class AudioDocument:
    """Represents a processed audio document"""
    id: str
    filename: str
    transcription: str
    chunks: List[str]
    embeddings: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = None

@dataclass
class AgentState:
    """State for the LangGraph agent"""
    query: str
    retrieved_docs: List[str]
    context: str
    response: str
    conversation_history: List[Dict[str, str]]

class AudioRAGSystem:
    """Main Audio RAG system with agentic capabilities"""
    
    def __init__(self):
        self.whisper_model = None
        self.embeddings_model = None
        self.vector_store = None
        self.documents = []
        self.llm = None
        self.graph = None
        
    def _safe_check_models(self):
        """Safely check if models are initialized"""
        return (self.whisper_model is not None and 
                self.embeddings_model is not None and 
                self.llm is not None)
        
    def initialize_models(self, openai_api_key: str):
        """Initialize all required models"""
        try:
            if not openai_api_key or openai_api_key.strip() == "":
                st.error("Please provide a valid OpenAI API key")
                return False
                
            # Initialize Whisper for audio transcription
            if self.whisper_model is None:
                with st.spinner("Loading Whisper model..."):
                    self.whisper_model = whisper.load_model("base")
            
            # Initialize embeddings model
            if self.embeddings_model is None:
                with st.spinner("Loading embeddings model..."):
                    self.embeddings_model = SentenceTransformer('all-MiniLM-L6-v2')
            
            # Initialize OpenAI LLM
            openai.api_key = openai_api_key
            self.llm = ChatOpenAI(
                model="gpt-3.5-turbo",
                temperature=0.1,
                openai_api_key=openai_api_key
            )
            
            # Build agent graph
            self.build_agent_graph()
            
            return True
            
        except Exception as e:
            st.error(f"Error initializing models: {str(e)}")
            return False
    
    def build_agent_graph(self):
        """Build the LangGraph agent workflow"""
        
    def build_agent_graph(self):
        """Build the LangGraph agent workflow"""
        
        @tool
        def retrieve_relevant_docs(query: str) -> List[str]:
            """Retrieve relevant documents based on query"""
            if (not query or query.strip() == "" or 
                not self.vector_store or 
                not self.documents or 
                len(self.documents) == 0 or
                not self.embeddings_model):
                return []
            
            try:
                # Get query embedding
                query_embedding = self.embeddings_model.encode([query.strip()])
                if query_embedding is None:
                    return []
                
                # Search vector store
                k = min(5, len(self.documents))  # Get top 5 or all available
                distances, indices = self.vector_store.search(query_embedding, k)
                
                relevant_chunks = []
                if (indices is not None and 
                    len(indices) > 0 and 
                    indices[0] is not None and 
                    len(indices[0]) > 0):
                    
                    for idx in indices[0]:
                        if (idx is not None and 
                            isinstance(idx, (int, np.integer)) and 
                            0 <= idx < len(self.documents)):
                            
                            doc = self.documents[idx]
                            if (doc is not None and 
                                hasattr(doc, 'chunks') and 
                                doc.chunks is not None and 
                                len(doc.chunks) > 0):
                                relevant_chunks.extend(doc.chunks[:2])  # Get first 2 chunks per document
                
                return relevant_chunks[:10] if relevant_chunks and len(relevant_chunks) > 0 else []
            except Exception as e:
                st.error(f"Error retrieving documents: {str(e)}")
                return []
        
        @tool
        def generate_response(context: str, query: str, history: List[Dict]) -> str:
            """Generate response using retrieved context"""
            if not query or query.strip() == "":
                return "Please provide a valid question."
                
            history_text = ""
            if history and isinstance(history, list) and len(history) > 0:
                for msg in history[-3:]:  # Last 3 messages for context
                    if (msg and isinstance(msg, dict) and 
                        'role' in msg and 'content' in msg and
                        msg['role'] is not None and msg['content'] is not None):
                        history_text += f"{msg['role']}: {msg['content']}\n"
            
            safe_context = context if context and isinstance(context, str) else "No relevant context found in the audio files."
            
            prompt = f"""
            Based on the following audio transcriptions and conversation history, answer the user's question.
            
            Conversation History:
            {history_text}
            
            Retrieved Context:
            {safe_context}
            
            User Question: {query.strip()}
            
            Instructions:
            - Provide a comprehensive answer based on the audio content
            - If the answer isn't in the transcriptions, say so clearly
            - Reference specific parts of the audio when relevant
            - Be conversational and helpful
            
            Answer:
            """
            
            try:
                if not self.llm:
                    return "Language model not initialized. Please check your API key."
                    
                response = self.llm.invoke([HumanMessage(content=prompt)])
                if response and hasattr(response, 'content') and response.content:
                    return response.content
                else:
                    return "I apologize, but I couldn't generate a response."
            except Exception as e:
                return f"Error generating response: {str(e)}"
        
        # Define agent workflow states
        def retrieve_step(state: AgentState) -> AgentState:
            """Retrieve relevant documents"""
            try:
                if not state or not hasattr(state, 'query'):
                    state.retrieved_docs = []
                    state.context = ""
                    return state
                    
                retrieved = retrieve_relevant_docs.invoke({"query": state.query})
                state.retrieved_docs = retrieved if retrieved and isinstance(retrieved, list) else []
                
                if state.retrieved_docs and len(state.retrieved_docs) > 0:
                    state.context = "\n\n".join([str(chunk) for chunk in state.retrieved_docs if chunk])
                else:
                    state.context = ""
                    
                return state
            except Exception as e:
                st.error(f"Error in retrieve step: {str(e)}")
                state.retrieved_docs = []
                state.context = ""
                return state
        
        def generate_step(state: AgentState) -> AgentState:
            """Generate final response"""
            try:
                if not state or not hasattr(state, 'query'):
                    state.response = "Invalid query state."
                    return state
                    
                context = getattr(state, 'context', '') or ''
                query = getattr(state, 'query', '') or ''
                history = getattr(state, 'conversation_history', []) or []
                
                response = generate_response.invoke({
                    "context": context,
                    "query": query,
                    "history": history
                })
                state.response = response if response and isinstance(response, str) else "Could not generate response."
                return state
            except Exception as e:
                st.error(f"Error in generate step: {str(e)}")
                state.response = f"Error generating response: {str(e)}"
                return state
        
        # Build the graph
        workflow = StateGraph(AgentState)
        workflow.add_node("retrieve", retrieve_step)
        workflow.add_node("generate", generate_step)
        
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)
        workflow.set_entry_point("retrieve")
        
        self.graph = workflow.compile()
    
    def process_audio_file(self, audio_file, filename: str) -> AudioDocument:
        """Process an audio file and return an AudioDocument"""
        try:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                tmp_file.write(audio_file.read())
                tmp_path = tmp_file.name
            
            # Convert to WAV if needed
            audio = AudioSegment.from_file(tmp_path)
            wav_path = tmp_path.replace('.wav', '_converted.wav')
            audio.export(wav_path, format="wav")
            
            # Transcribe with Whisper
            with st.spinner(f"Transcribing {filename}..."):
                result = self.whisper_model.transcribe(wav_path)
                transcription = result.get("text", "") if result else ""
            
            # Clean up temp files
            os.unlink(tmp_path)
            if os.path.exists(wav_path):
                os.unlink(wav_path)
            
            if not transcription or transcription.strip() == "":
                st.warning(f"No transcription generated for {filename}")
                return None
            
            # Split text into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len
            )
            chunks = text_splitter.split_text(transcription)
            
            if not chunks:
                st.warning(f"No text chunks created for {filename}")
                return None
            
            # Create document
            doc = AudioDocument(
                id=str(uuid.uuid4()),
                filename=filename,
                transcription=transcription,
                chunks=chunks,
                metadata={
                    "duration": len(audio) / 1000.0,  # in seconds
                    "chunk_count": len(chunks)
                }
            )
            
            return doc
            
        except Exception as e:
            st.error(f"Error processing audio file {filename}: {str(e)}")
            return None
    
    def add_documents_to_vectorstore(self, documents: List[AudioDocument]):
        """Add documents to vector store"""
        try:
            if not documents:
                return False
                
            all_chunks = []
            for doc in documents:
                if doc and doc.chunks:
                    all_chunks.extend(doc.chunks)
            
            if not all_chunks:
                st.warning("No text chunks found in the documents.")
                return False
            
            # Generate embeddings
            with st.spinner("Generating embeddings..."):
                embeddings = self.embeddings_model.encode(all_chunks)
            
            # Create FAISS index
            dimension = embeddings.shape[1]
            if self.vector_store is None:
                self.vector_store = faiss.IndexFlatL2(dimension)
            
            # Add embeddings to index
            self.vector_store.add(embeddings.astype('float32'))
            
            # Update documents list
            self.documents.extend(documents)
            
            return True
            
        except Exception as e:
            st.error(f"Error adding documents to vector store: {str(e)}")
            return False
    
    def query_agent(self, query: str, history: List[Dict]) -> str:
        """Query the agent system"""
        if not query or query.strip() == "":
            return "Please provide a valid question."
            
        if not self.graph:
            return "Agent system not initialized. Please check your API key and ensure models are loaded."
        
        try:
            # Safely prepare history
            safe_history = []
            if history and isinstance(history, list):
                for msg in history:
                    if (msg and isinstance(msg, dict) and 
                        'role' in msg and 'content' in msg and
                        msg['role'] is not None and msg['content'] is not None):
                        safe_history.append(msg)
            
            # Create initial state
            initial_state = AgentState(
                query=query.strip(),
                retrieved_docs=[],
                context="",
                response="",
                conversation_history=safe_history
            )
            
            # Run the agent
            result = self.graph.invoke(initial_state)
            if result and hasattr(result, 'response') and result.response:
                return result.response
            else:
                return "I apologize, but I couldn't process your question. Please try again."
            
        except Exception as e:
            return f"Error querying agent: {str(e)}"

# Initialize the system safely
@st.cache_resource
def get_rag_system():
    try:
        return AudioRAGSystem()
    except Exception as e:
        st.error(f"Error initializing RAG system: {str(e)}")
        return None

def safe_get_rag_system():
    """Safely get or create RAG system"""
    if 'rag_system' not in st.session_state or st.session_state.rag_system is None:
        st.session_state.rag_system = get_rag_system()
    return st.session_state.rag_system

def main():
    st.title("🎵 Agentic Audio RAG Application")
    st.markdown("Upload audio files and chat with an AI agent about their content using LangGraph!")
    
    rag_system = safe_get_rag_system()
    if not rag_system:
        st.error("Failed to initialize the RAG system. Please refresh the page.")
        return
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Key input
        openai_api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            help="Enter your OpenAI API key to use the chat functionality"
        )
        
        if openai_api_key and openai_api_key.strip():
            try:
                if rag_system.initialize_models(openai_api_key.strip()):
                    st.success("✅ Models initialized!")
                else:
                    st.error("❌ Failed to initialize models")
            except Exception as e:
                st.error(f"❌ Error initializing: {str(e)}")
        elif openai_api_key is not None and openai_api_key.strip() == "":
            st.warning("Please enter a valid API key")
        
        st.divider()
        
        # Document management
        st.header("📚 Document Library")
        safe_documents = st.session_state.documents if st.session_state.documents else []
        
        if safe_documents and len(safe_documents) > 0:
            for i, doc in enumerate(safe_documents):
                if (doc is not None and 
                    hasattr(doc, 'filename') and doc.filename and
                    hasattr(doc, 'metadata') and doc.metadata):
                    with st.expander(f"🎵 {doc.filename}"):
                        duration = doc.metadata.get('duration', 0) if isinstance(doc.metadata, dict) else 0
                        chunk_count = doc.metadata.get('chunk_count', 0) if isinstance(doc.metadata, dict) else 0
                        st.write(f"**Duration:** {duration:.1f}s")
                        st.write(f"**Chunks:** {chunk_count}")
                        if (hasattr(doc, 'transcription') and 
                            doc.transcription and 
                            isinstance(doc.transcription, str) and
                            len(doc.transcription.strip()) > 0):
                            preview = doc.transcription[:200] if len(doc.transcription) > 200 else doc.transcription
                            st.write(f"**Preview:** {preview}...")
        else:
            st.info("No documents uploaded yet")
        
        if st.button("🗑️ Clear All Documents"):
            st.session_state.documents = []
            st.session_state.vector_store = None
            st.rerun()
    
    # Main content area
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.header("📤 Upload Audio Files")
        uploaded_files = st.file_uploader(
            "Choose audio files",
            accept_multiple_files=True,
            type=['mp3', 'wav', 'm4a', 'flac', 'ogg']
        )
        
        if uploaded_files and st.button("Process Audio Files"):
            if not openai_api_key:
                st.error("Please enter your OpenAI API key first!")
            else:
                processed_docs = []
                progress_bar = st.progress(0)
                
                for i, file in enumerate(uploaded_files):
                    doc = rag_system.process_audio_file(file, file.name)
                    if doc:
                        processed_docs.append(doc)
                    
                    progress_bar.progress((i + 1) / len(uploaded_files))
                
                if processed_docs:
                    if rag_system.add_documents_to_vectorstore(processed_docs):
                        st.session_state.documents.extend(processed_docs)
                        st.session_state.vector_store = rag_system.vector_store
                        st.success(f"✅ Processed {len(processed_docs)} audio files!")
                    else:
                        st.error("Failed to add documents to vector store")
                else:
                    st.error("No documents were processed successfully")
    
    with col2:
        st.header("💬 Chat with Your Audio")
        
        if not st.session_state.documents:
            st.info("👆 Upload some audio files to start chatting!")
        elif not openai_api_key:
            st.info("🔑 Enter your OpenAI API key to start chatting!")
        else:
            # Display chat history
            chat_container = st.container()
            with chat_container:
                for message in st.session_state.chat_history:
                    with st.chat_message(message["role"]):
                        st.markdown(message["content"])
            
            # Chat input
            if prompt := st.chat_input("Ask about your audio content..."):
                # Add user message to history
                st.session_state.chat_history.append({
                    "role": "user",
                    "content": prompt
                })
                
                with st.chat_message("user"):
                    st.markdown(prompt)
                
                # Get agent response
                with st.chat_message("assistant"):
                    with st.spinner("Agent is thinking..."):
                        response = rag_system.query_agent(prompt, st.session_state.chat_history)
                    st.markdown(response)
                    
                    # Add assistant message to history
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response
                    })
            
            # Clear chat button
            if st.button("🗑️ Clear Chat History"):
                st.session_state.chat_history = []
                st.rerun()
    
    # Footer
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: gray;'>
    Built with Streamlit, LangGraph, Whisper, and OpenAI • 
    Upload audio → Get transcriptions → Chat with AI agent
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()