import streamlit as st
import os
import tempfile
import json
import base64
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional
import logging
from PIL import Image
import io

# Core libraries
import PyPDF2
import numpy as np
from sentence_transformers import CrossEncoder
import torch
import torchaudio
from transformers import (
    AutoProcessor, 
    AutoModelForSpeechSeq2Seq, 
    AutoModelForCTC,
    SpeechT5Processor,
    SpeechT5ForTextToSpeech,
    SpeechT5HifiGan,
    BlipProcessor,
    BlipForConditionalGeneration,
    CLIPProcessor,
    CLIPModel
)
import sounddevice as sd
import soundfile as sf
import threading
import queue
from datasets import load_dataset

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_community.document_transformers import LongContextReorder
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.schema import Document
from langchain.retrievers import EnsembleRetriever
from langchain.prompts import PromptTemplate
from langchain.tools import Tool
from langchain.agents import AgentExecutor
from langchain.schema import AgentAction, AgentFinish
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# LangGraph imports
from langgraph.graph import  StateGraph, END
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

# Alternative PDF processing
try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    
try:
    from pdfminer.high_level import extract_text as pdfminer_extract
    PDFMINER_AVAILABLE = True
except ImportError:
    PDFMINER_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="🚗 CarManual AI Agent",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS for agentic features
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
    }
    
    .agent-header {
        background: linear-gradient(90deg, #ff6b35 0%, #f7931e 100%);
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 30px;
        text-align: center;
        color: white;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    .agent-thinking {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #ff6b35;
        margin: 10px 0;
        animation: pulse 2s infinite;
    }
    
    .workflow-step {
        background: linear-gradient(45deg, #667eea 0%, #764ba2 100%);
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 5px solid #4CAF50;
    }
    
    .image-analysis-card {
        background: rgba(138, 43, 226, 0.2);
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        border: 2px solid #8A2BE2;
    }
    
    .voice-feedback {
        background: rgba(0, 255, 127, 0.2);
        padding: 10px;
        border-radius: 8px;
        margin: 5px 0;
        border-left: 3px solid #00FF7F;
        font-style: italic;
    }
    
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.7; }
        100% { opacity: 1; }
    }
    
    .decision-tree {
        background: rgba(255, 215, 0, 0.2);
        padding: 12px;
        border-radius: 8px;
        border: 1px solid #FFD700;
        margin: 8px 0;
    }
</style>
""", unsafe_allow_html=True)

# Define the agent state
class AgentState(TypedDict):
    messages: List[str]
    current_step: str
    user_input: str
    user_input_type: str  # 'text', 'voice', 'image'
    image_data: Optional[str]
    image_analysis: Optional[str]
    manual_sections: List[Dict[str, Any]]
    context_documents: List[Document]
    agent_reasoning: List[str]
    clarification_needed: bool
    final_answer: str
    confidence_score: float
    follow_up_questions: List[str]
    voice_feedback: List[str]
    workflow_complete: bool

class AgenticCarManualRAG:
    def __init__(self):
        # Core RAG components
        self.documents = []
        self.vector_store = None
        self.bm25_retriever = None
        self.ensemble_retriever = None
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-12-v2')
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        self.embeddings = None
        self.llm = None
        self.context_reorderer = LongContextReorder()
        
        # Vision models for image analysis
        self.vision_processor = None
        self.vision_model = None
        self.clip_processor = None
        self.clip_model = None
        
        # Speech models
        self.stt_processor_haitian = None
        self.stt_model_haitian = None
        self.stt_processor_personal = None
        self.stt_model_personal = None
        self.tts_processor = None
        self.tts_model = None
        self.tts_vocoder = None
        self.speaker_embeddings = None
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sample_rate = 16000
        self.models_loaded = False
        self.vision_models_loaded = False
        
        # Agent memory and context
        self.conversation_memory = []
        self.user_preferences = {}
        self.session_context = {}
        
        self.setup_agentic_workflow()
    
    def setup_vision_models(self):
        """Initialize vision models for image analysis"""
        try:
            if self.vision_models_loaded:
                return True
                
            with st.spinner("Loading Vision models..."):
                # Load BLIP for image captioning and VQA
                try:
                    self.vision_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
                    self.vision_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
                    self.vision_model.to(self.device)
                    st.success("✅ BLIP vision model loaded!")
                except Exception as e:
                    st.warning(f"⚠️ Could not load BLIP model: {str(e)}")
                
                # Load CLIP for image-text similarity
                try:
                    self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                    self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                    self.clip_model.to(self.device)
                    st.success("✅ CLIP model loaded!")
                except Exception as e:
                    st.warning(f"⚠️ Could not load CLIP model: {str(e)}")
            
            self.vision_models_loaded = True
            return True
            
        except Exception as e:
            st.error(f"Error loading vision models: {str(e)}")
            return False
    
    def analyze_image(self, image: Image.Image, context: str = "") -> Dict[str, Any]:
        """Analyze uploaded image using vision models"""
        try:
            results = {
                "caption": "",
                "car_parts_detected": [],
                "warning_lights": [],
                "manual_relevance_score": 0.0,
                "suggested_queries": []
            }
            
            if self.vision_model is None or self.vision_processor is None:
                return results
            
            # Generate caption
            inputs = self.vision_processor(image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.vision_model.generate(**inputs, max_length=50)
            caption = self.vision_processor.decode(out[0], skip_special_tokens=True)
            results["caption"] = caption
            
            # Car-specific analysis using CLIP
            if self.clip_model is not None and self.clip_processor is not None:
                car_related_texts = [
                    "car dashboard warning light",
                    "engine compartment",
                    "car interior controls",
                    "brake system",
                    "tire and wheel",
                    "car exterior parts",
                    "transmission",
                    "electrical components",
                    "air conditioning system",
                    "steering wheel and controls"
                ]
                
                # Process image and texts
                inputs = self.clip_processor(
                    text=car_related_texts, 
                    images=image, 
                    return_tensors="pt", 
                    padding=True
                ).to(self.device)
                
                with torch.no_grad():
                    outputs = self.clip_model(**inputs)
                    logits_per_image = outputs.logits_per_image
                    probs = logits_per_image.softmax(dim=1)
                
                # Find most relevant car parts
                top_indices = probs.argsort(dim=1, descending=True)[0][:3]
                for idx in top_indices:
                    score = probs[0][idx].item()
                    if score > 0.1:  # Threshold for relevance
                        results["car_parts_detected"].append({
                            "part": car_related_texts[idx],
                            "confidence": score
                        })
                
                results["manual_relevance_score"] = probs.max().item()
            
            # Generate suggested queries based on image analysis
            if results["car_parts_detected"]:
                for part_info in results["car_parts_detected"]:
                    part = part_info["part"]
                    if "warning light" in part:
                        results["suggested_queries"].extend([
                            f"What does the {part} mean?",
                            f"How to fix {part} issue?",
                            f"Is it safe to drive with {part}?"
                        ])
                    else:
                        results["suggested_queries"].extend([
                            f"How to maintain {part}?",
                            f"How to replace {part}?",
                            f"Troubleshooting {part} problems"
                        ])
            
            return results
            
        except Exception as e:
            logger.error(f"Error analyzing image: {e}")
            return {"error": str(e)}
    
    def setup_agentic_workflow(self):
        """Setup LangGraph workflow for agentic behavior"""
        
        # Define tools
        self.tools = [
            Tool(
                name="search_manual",
                description="Search through car manual documents for specific information",
                func=self.search_manual_tool
            ),
            Tool(
                name="analyze_image",
                description="Analyze uploaded images to identify car parts, warning lights, or components",
                func=self.analyze_image_tool
            ),
            Tool(
                name="clarify_user_intent",
                description="Ask clarifying questions when user input is ambiguous",
                func=self.clarify_user_intent_tool
            ),
            Tool(
                name="provide_voice_feedback",
                description="Provide voice feedback and progress updates for voice-only users",
                func=self.provide_voice_feedback_tool
            ),
            Tool(
                name="generate_follow_up",
                description="Generate follow-up questions or suggestions based on the current context",
                func=self.generate_follow_up_tool
            )
        ]
        
        self.tool_executor = ToolNode(self.tools)
        
        # Create the workflow graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("input_analysis", self.analyze_input_node)
        workflow.add_node("image_processing", self.process_image_node)
        workflow.add_node("intent_clarification", self.clarify_intent_node)
        workflow.add_node("manual_search", self.search_manual_node)
        workflow.add_node("response_generation", self.generate_response_node)
        workflow.add_node("voice_feedback", self.provide_voice_feedback_node)
        workflow.add_node("follow_up", self.generate_follow_up_node)
        
        # Add edges with conditional logic
        workflow.add_edge("input_analysis", "image_processing")
        workflow.add_conditional_edges(
            "image_processing",
            self.should_clarify_intent,
            {
                "clarify": "intent_clarification",
                "search": "manual_search"
            }
        )
        workflow.add_edge("intent_clarification", "manual_search")
        workflow.add_edge("manual_search", "response_generation")
        workflow.add_conditional_edges(
            "response_generation",
            self.should_provide_voice_feedback,
            {
                "voice": "voice_feedback",
                "follow_up": "follow_up"
            }
        )
        workflow.add_edge("voice_feedback", "follow_up")
        workflow.add_edge("follow_up", END)
        
        # Set entry point
        workflow.set_entry_point("input_analysis")
        
        # Compile the workflow
        self.workflow = workflow.compile()
    
    # Node functions for the workflow
    def analyze_input_node(self, state: AgentState) -> AgentState:
        """Analyze the type and content of user input"""
        state["current_step"] = "Analyzing user input..."
        state["agent_reasoning"].append("Determining input type and extracting key information")
        
        # Determine input type and complexity
        if state["image_data"]:
            state["user_input_type"] = "image"
            state["agent_reasoning"].append("Image input detected - preparing for visual analysis")
        elif any(keyword in state["user_input"].lower() for keyword in ["listen", "hear", "speak", "voice"]):
            state["user_input_type"] = "voice"
            state["agent_reasoning"].append("Voice-centric interaction detected")
        else:
            state["user_input_type"] = "text"
            state["agent_reasoning"].append("Text input processing initiated")
        
        return state
    
    def process_image_node(self, state: AgentState) -> AgentState:
        """Process uploaded images if present"""
        state["current_step"] = "Processing image..."
        
        if state["image_data"] and self.vision_models_loaded:
            try:
                # Decode base64 image
                image_bytes = base64.b64decode(state["image_data"])
                image = Image.open(io.BytesIO(image_bytes))
                
                # Analyze image
                analysis_result = self.analyze_image(image, state["user_input"])
                state["image_analysis"] = json.dumps(analysis_result)
                
                state["agent_reasoning"].append(f"Image analysis completed: {analysis_result.get('caption', 'No caption')}")
                
                # If image shows car parts, enhance the user query
                if analysis_result.get("car_parts_detected"):
                    detected_parts = [part["part"] for part in analysis_result["car_parts_detected"]]
                    enhanced_query = f"{state['user_input']} Related to: {', '.join(detected_parts)}"
                    state["user_input"] = enhanced_query
                    state["agent_reasoning"].append(f"Enhanced query with detected parts: {detected_parts}")
                
            except Exception as e:
                state["agent_reasoning"].append(f"Image processing error: {str(e)}")
        
        return state
    
    def should_clarify_intent(self, state: AgentState) -> str:
        """Decide if intent clarification is needed"""
        # Check if query is too vague or ambiguous
        vague_indicators = ["help", "problem", "issue", "not working", "broken", "wrong"]
        query_words = state["user_input"].lower().split()
        
        # If query is very short and contains vague terms
        if len(query_words) <= 3 and any(indicator in state["user_input"].lower() for indicator in vague_indicators):
            return "clarify"
        
        # If image analysis suggests multiple possible interpretations
        if state.get("image_analysis"):
            analysis = json.loads(state["image_analysis"])
            if len(analysis.get("car_parts_detected", [])) > 2:
                return "clarify"
        
        return "search"
    
    def clarify_intent_node(self, state: AgentState) -> AgentState:
        """Generate clarifying questions for ambiguous input"""
        state["current_step"] = "Clarifying user intent..."
        state["clarification_needed"] = True
        
        clarifying_questions = []
        
        if state.get("image_analysis"):
            analysis = json.loads(state["image_analysis"])
            if analysis.get("suggested_queries"):
                clarifying_questions.extend(analysis["suggested_queries"][:3])
        
        # Generate contextual clarifying questions
        if "problem" in state["user_input"].lower():
            clarifying_questions.extend([
                "What specific symptoms are you experiencing?",
                "When did this problem first occur?",
                "Are there any warning lights on your dashboard?"
            ])
        
        state["follow_up_questions"] = clarifying_questions
        state["agent_reasoning"].append(f"Generated {len(clarifying_questions)} clarifying questions")
        
        return state
    
    def search_manual_node(self, state: AgentState) -> AgentState:
        """Search through manual documents"""
        state["current_step"] = "Searching through manuals..."
        
        if self.ensemble_retriever:
            try:
                # Retrieve relevant documents
                retrieved_docs = self.ensemble_retriever.get_relevant_documents(state["user_input"])
                
                # Rerank documents
                reranked_docs = self.rerank_documents(state["user_input"], retrieved_docs, top_k=5)
                state["context_documents"] = reranked_docs
                
                state["agent_reasoning"].append(f"Retrieved and reranked {len(reranked_docs)} relevant document sections")
                
                # Extract manual sections info
                manual_sections = []
                for doc in reranked_docs:
                    manual_sections.append({
                        "source": doc.metadata.get("source", "Unknown"),
                        "page": doc.metadata.get("page", "N/A"),
                        "content_preview": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                    })
                
                state["manual_sections"] = manual_sections
                
            except Exception as e:
                state["agent_reasoning"].append(f"Manual search error: {str(e)}")
                state["context_documents"] = []
        
        return state
    
    def generate_response_node(self, state: AgentState) -> AgentState:
        """Generate comprehensive response"""
        state["current_step"] = "Generating response..."
        
        if self.llm and state["context_documents"]:
            try:
                # Prepare context
                context = "\n\n".join([doc.page_content for doc in state["context_documents"]])
                
                # Include image analysis if available
                image_context = ""
                if state.get("image_analysis"):
                    analysis = json.loads(state["image_analysis"])
                    image_context = f"\nImage Analysis: {analysis.get('caption', '')} - Detected parts: {analysis.get('car_parts_detected', [])}"
                
                # Enhanced prompt for agentic behavior
                prompt = f"""
                You are an intelligent car manual assistant with advanced reasoning capabilities.
                
                User Query: {state["user_input"]}
                Input Type: {state["user_input_type"]}
                {image_context}
                
                Relevant Manual Context:
                {context}
                
                Agent Reasoning So Far:
                {' -> '.join(state["agent_reasoning"])}
                
                Instructions:
                1. Provide a comprehensive, step-by-step answer
                2. Include safety warnings where applicable
                3. Reference specific page numbers and manual sections
                4. If dealing with images, connect visual elements to manual instructions
                5. Maintain conversational tone while being precise
                6. Rate your confidence in the answer (0-100%)
                
                Response Format:
                Answer: [Your detailed response]
                Confidence: [0-100]%
                """
                
                response = self.llm.invoke(prompt)
                
                # Parse confidence score
                confidence_match = response.content.split("Confidence: ")
                if len(confidence_match) > 1:
                    try:
                        confidence_str = confidence_match[1].split("%")[0]
                        state["confidence_score"] = float(confidence_str) / 100.0
                    except:
                        state["confidence_score"] = 0.8
                else:
                    state["confidence_score"] = 0.8
                
                # Extract main answer
                answer_part = response.content.split("Confidence:")[0]
                if answer_part.startswith("Answer: "):
                    answer_part = answer_part[8:]
                
                state["final_answer"] = answer_part.strip()
                state["agent_reasoning"].append(f"Generated response with {state['confidence_score']*100:.1f}% confidence")
                
            except Exception as e:
                state["final_answer"] = f"I encountered an error while processing your request: {str(e)}"
                state["confidence_score"] = 0.0
                state["agent_reasoning"].append(f"Response generation error: {str(e)}")
        
        return state
    
    def should_provide_voice_feedback(self, state: AgentState) -> str:
        """Decide if voice feedback is needed"""
        if state["user_input_type"] == "voice":
            return "voice"
        return "follow_up"
    
    def provide_voice_feedback_node(self, state: AgentState) -> AgentState:
        """Provide voice-specific feedback and interaction"""
        state["current_step"] = "Preparing voice feedback..."
        
        voice_feedback = []
        
        # Progress feedback for voice users
        if state["confidence_score"] > 0.8:
            voice_feedback.append("I found detailed information about your question in the manual.")
        elif state["confidence_score"] > 0.5:
            voice_feedback.append("I found some relevant information, though you might want to consult the full manual for complete details.")
        else:
            voice_feedback.append("I found limited information about this topic. You may need to check the specific section of your manual.")
        
        # Specific voice guidance
        if state.get("image_analysis"):
            analysis = json.loads(state["image_analysis"])
            if analysis.get("car_parts_detected"):
                voice_feedback.append(f"I can see this relates to {analysis['car_parts_detected'][0]['part']}.")
        
        # Voice-friendly formatting suggestions
        if len(state["final_answer"]) > 300:
            voice_feedback.append("This is a detailed response. Would you like me to break it down into smaller parts?")
        
        state["voice_feedback"] = voice_feedback
        state["agent_reasoning"].append(f"Prepared {len(voice_feedback)} voice feedback messages")
        
        return state
    
    def generate_follow_up_node(self, state: AgentState) -> AgentState:
        """Generate intelligent follow-up questions and suggestions"""
        state["current_step"] = "Generating follow-up suggestions..."
        
        follow_ups = []
        
        # Based on confidence score
        if state["confidence_score"] < 0.7:
            follow_ups.append("Would you like me to search for more specific information?")
            follow_ups.append("Can you provide more details about your specific car model?")
        
        # Based on image analysis
        if state.get("image_analysis"):
            analysis = json.loads(state["image_analysis"])
            if analysis.get("suggested_queries"):
                follow_ups.extend(analysis["suggested_queries"][:2])
        
        # Based on manual sections found
        if state["manual_sections"]:
            unique_sources = set(section["source"] for section in state["manual_sections"])
            if len(unique_sources) > 1:
                follow_ups.append("I found information in multiple manual sections. Would you like me to focus on a specific one?")
        
        # Contextual follow-ups
        if "maintenance" in state["user_input"].lower():
            follow_ups.append("Would you like to know about the maintenance schedule for this component?")
        elif "problem" in state["user_input"].lower():
            follow_ups.append("Would you like troubleshooting steps for this issue?")
        
        state["follow_up_questions"] = follow_ups[:3]  # Limit to 3 follow-ups
        state["workflow_complete"] = True
        state["agent_reasoning"].append("Workflow completed successfully")
        
        return state
    
    # Tool functions
    def search_manual_tool(self, query: str) -> str:
        """Tool for searching manual documents"""
        if not self.ensemble_retriever:
            return "Manual search not available - please upload and process documents first."
        
        try:
            docs = self.ensemble_retriever.get_relevant_documents(query)
            results = []
            for doc in docs[:3]:
                results.append(f"Page {doc.metadata.get('page', 'N/A')}: {doc.page_content[:200]}...")
            return "\n".join(results)
        except Exception as e:
            return f"Search error: {str(e)}"
    
    def analyze_image_tool(self, image_path: str) -> str:
        """Tool for analyzing images"""
        if not self.vision_models_loaded:
            return "Image analysis not available - vision models not loaded."
        # Implementation would process the image
        return "Image analysis completed"
    
    def clarify_user_intent_tool(self, context: str) -> str:
        """Tool for generating clarifying questions"""
        return "What specific aspect would you like help with?"
    
    def provide_voice_feedback_tool(self, message: str) -> str:
        """Tool for providing voice feedback"""
        return f"Voice feedback: {message}"
    
    def generate_follow_up_tool(self, context: str) -> str:
        """Tool for generating follow-up questions"""
        return "Would you like more specific information about this topic?"
    
    # Core RAG functionality (simplified versions of your existing methods)
    def initialize_models(self, google_api_key: str):
        """Initialize LLM and embeddings"""
        try:
            os.environ["GOOGLE_API_KEY"] = google_api_key
            
            self.embeddings = GoogleGenerativeAIEmbeddings(
                model="models/embedding-001",
                google_api_key=google_api_key
            )
            
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-pro",
                temperature=0.1,
                google_api_key=google_api_key
            )
            
            return True
        except Exception as e:
            st.error(f"Error initializing models: {str(e)}")
            return False
    
    def rerank_documents(self, query: str, documents: List[Document], top_k: int = 3) -> List[Document]:
        """Rerank retrieved documents using CrossEncoder"""
        if not documents:
            return []
        
        try:
            pairs = [(query, doc.page_content) for doc in documents]
            scores = self.reranker.predict(pairs)
            doc_scores = list(zip(documents, scores))
            doc_scores.sort(key=lambda x: x[1], reverse=True)
            reranked_docs = [doc for doc, score in doc_scores[:top_k]]
            return self.context_reorderer.transform_documents(reranked_docs)
        except Exception as e:
            logger.error(f"Error in reranking: {str(e)}")
            return documents[:top_k]
    
    def run_agentic_workflow(self, user_input: str, image_data: Optional[str] = None) -> Dict[str, Any]:
        """Run the agentic workflow"""
        if not self.workflow:
            return {"error": "Workflow not initialized"}
        
        # Initialize state
        initial_state = AgentState(
            messages=[],
            current_step="Starting workflow...",
            user_input=user_input,
            user_input_type="text",
            image_data=image_data,
            image_analysis=None,
            manual_sections=[],
            context_documents=[],
            agent_reasoning=[],
            clarification_needed=False,
            final_answer="",
            confidence_score=0.0,
            follow_up_questions=[],
            voice_feedback=[],
            workflow_complete=False
        )
        
        try:
            # Run the workflow
            result = self.workflow.invoke(initial_state)
            return result
        except Exception as e:
            logger.error(f"Workflow execution error: {e}")
            return {"error": str(e)}

def main():
    # Enhanced header for agentic features
    st.markdown("""
    <div class="agent-header">
        <h1>🚗🤖 Agentic CarManual AI Assistant</h1>
        <p>Your intelligent multimodal car manual companion with advanced reasoning</p>
        <small>✨ Now with LangGraph-powered agentic workflows ✨</small>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if "agent" not in st.session_state:
        st.session_state.agent = AgenticCarManualRAG()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "rag_enabled" not in st.session_state:
        st.session_state.rag_enabled = False
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        google_api_key = st.text_input("Google API Key", type="password")
        if google_api_key:
            if st.session_state.agent.initialize_models(google_api_key):
                st.success("API key configured! LLM and Embeddings ready.")
            else:
                st.error("Failed to configure API key.")
        
        st.subheader("Document Upload")
        uploaded_files = st.file_uploader(
            "Upload Car Manual PDFs", 
            type="pdf", 
            accept_multiple_files=True
        )
        
        if uploaded_files and st.button("Process Documents"):
            with st.spinner("Processing documents..."):
                try:
                    docs = []
                    for uploaded_file in uploaded_files:
                        temp_file_path = os.path.join(tempfile.gettempdir(), uploaded_file.name)
                        with open(temp_file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        
                        text = ""
                        try:
                            # Use PyPDF2 first, fall back to others
                            with open(temp_file_path, 'rb') as file:
                                reader = PyPDF2.PdfReader(file)
                                for page_num, page in enumerate(reader.pages):
                                    text += page.extract_text()
                                    if text and text.strip():
                                        docs.append(Document(
                                            page_content=text.strip(),
                                            metadata={"source": uploaded_file.name, "page": page_num + 1}
                                        ))
                                    text = "" # Reset for next page
                        except Exception as e:
                            st.warning(f"PyPDF2 failed for {uploaded_file.name}: {e}. Trying alternative...")
                            if PDFPLUMBER_AVAILABLE:
                                try:
                                    with pdfplumber.open(temp_file_path) as pdf:
                                        for page_num, page in enumerate(pdf.pages):
                                            text = page.extract_text()
                                            if text and text.strip():
                                                docs.append(Document(
                                                    page_content=text.strip(),
                                                    metadata={"source": uploaded_file.name, "page": page_num + 1}
                                                ))
                                except Exception as e:
                                    st.error(f"pdfplumber failed for {uploaded_file.name}: {e}")
                            elif PDFMINER_AVAILABLE:
                                try:
                                    text = pdfminer_extract(temp_file_path)
                                    if text and text.strip():
                                        docs.append(Document(
                                            page_content=text.strip(),
                                            metadata={"source": uploaded_file.name, "page": "All"}
                                        ))
                                except Exception as e:
                                    st.error(f"pdfminer failed for {uploaded_file.name}: {e}")
                    
                    if docs:
                        chunks = st.session_state.agent.text_splitter.split_documents(docs)
                        st.session_state.agent.documents = chunks
                        
                        # Initialize Vector Store and Retrievers
                        st.session_state.agent.vector_store = Chroma.from_documents(
                            chunks, st.session_state.agent.embeddings
                        )
                        st.session_state.agent.bm25_retriever = BM25Retriever.from_documents(chunks)
                        st.session_state.agent.vector_store_retriever = st.session_state.agent.vector_store.as_retriever(
                            search_kwargs={"k": 5}
                        )
                        st.session_state.agent.ensemble_retriever = EnsembleRetriever(
                            retrievers=[
                                st.session_state.agent.bm25_retriever, 
                                st.session_state.agent.vector_store_retriever
                            ],
                            weights=[0.5, 0.5]
                        )
                        st.session_state.rag_enabled = True
                        st.success(f"Processed {len(chunks)} text chunks and configured RAG system!")
                    else:
                        st.warning("No text extracted from the uploaded PDFs. Please try different files.")
                except Exception as e:
                    st.error(f"An unexpected error occurred during document processing: {e}")
        
        st.subheader("Multimodal Models")
        if st.button("Load Vision Models"):
            st.session_state.agent.setup_vision_models()
        
    # Main chat interface
    st.subheader("Chat with your Car Manual")
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"], unsafe_allow_html=True)
    
    # User input
    user_input = st.chat_input("Ask a question about your car manual...")
    uploaded_image = st.file_uploader("Upload an image for analysis", type=["png", "jpg", "jpeg"])
    
    if user_input or uploaded_image:
        # Prepare image data if uploaded
        image_data = None
        if uploaded_image:
            image_bytes = uploaded_image.getvalue()
            image_data = base64.b64encode(image_bytes).decode('utf-8')
            
            # Display the uploaded image
            st.session_state.messages.append({"role": "user", "content": "Uploaded image."})
            with st.chat_message("user"):
                st.image(uploaded_image, caption="Uploaded Image", use_column_width=True)
            user_input = user_input if user_input else "Analyze this image."
            
        # Display user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
            
        # Run the agentic workflow
        if not st.session_state.rag_enabled:
            st.error("Please upload and process at least one PDF manual first.")
        elif not st.session_state.agent.llm:
            st.error("Please provide a valid Google API Key first.")
        else:
            with st.spinner("Thinking..."):
                response_state = st.session_state.agent.run_agentic_workflow(user_input, image_data)
            
            # Display agent's thought process
            with st.status("Agent's thought process...", expanded=False):
                st.markdown("### Agent Reasoning Log")
                for step in response_state["agent_reasoning"]:
                    st.info(step)
                st.success("Workflow finished.")
            
            # Display the final response
            with st.chat_message("assistant"):
                # Handle clarification state
                if response_state.get("clarification_needed"):
                    clarification_response = "I need a little more information to help. Can you clarify your request?"
                    if response_state["follow_up_questions"]:
                        clarification_response += " For example:"
                        for q in response_state["follow_up_questions"]:
                            clarification_response += f"\n- {q}"
                    st.markdown(clarification_response)
                    st.session_state.messages.append({"role": "assistant", "content": clarification_response})
                    
                else:
                    # Display final answer
                    st.markdown(response_state["final_answer"])
                    st.session_state.messages.append({"role": "assistant", "content": response_state["final_answer"]})
                    
                    # Display follow-up questions
                    if response_state["follow_up_questions"]:
                        st.markdown("---")
                        st.markdown("### What's next?")
                        for q in response_state["follow_up_questions"]:
                            st.button(q)
                            
                    # Display manual sections used
                    if response_state["manual_sections"]:
                        st.markdown("---")
                        with st.expander("📚 Sources from the manual"):
                            for section in response_state["manual_sections"]:
                                st.write(f"**Source:** {section['source']} (Page: {section['page']})")
                                st.markdown(f"**Content Preview:** {section['content_preview']}")
                                st.markdown("---")
                            
                    # Display image analysis if performed
                    if response_state.get("image_analysis"):
                        analysis = json.loads(response_state["image_analysis"])
                        st.markdown("---")
                        with st.expander("📸 Image Analysis Details"):
                            st.json(analysis)
                            
                    # Display voice feedback if applicable
                    if response_state.get("user_input_type") == "voice" and response_state.get("voice_feedback"):
                        st.markdown("---")
                        with st.container():
                            st.markdown('<div class="voice-feedback">', unsafe_allow_html=True)
                            st.markdown("🔊 **Voice Assistant Feedback:**")
                            for feedback in response_state["voice_feedback"]:
                                st.write(f"- {feedback}")
                            st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()