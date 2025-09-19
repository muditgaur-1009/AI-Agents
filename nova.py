# Motivational Agent System - Complete Implementation
# requirements.txt:
# langchain==0.1.0
# langgraph==0.0.20
# tavily-python==0.3.0
# openai==1.0.0
# streamlit==1.28.0
# speech-recognition==3.10.0
# pyttsx3==2.90
# python-decouple==3.8

import os
import json
import sqlite3
from datetime import datetime, timedelta
from collections import deque
from typing import Dict, List, Any, Optional, TypedDict
from dataclasses import dataclass, asdict
from enum import Enum

# LangGraph and LangChain imports
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain.tools import BaseTool
from langchain.schema import HumanMessage, AIMessage
from langchain.prompts import ChatPromptTemplate

# External APIs
import requests
from tavily import TavilyClient
import speech_recognition as sr
import pyttsx3
import streamlit as st
import threading
import queue

# Configuration
class Config:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
    YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
    DB_PATH = "motivator_agent.db"
    BUFFER_SIZE = 20

# Data Models
@dataclass
class Goal:
    id: str
    title: str
    description: str
    category: str
    target_date: str
    progress: float
    milestones: List[str]
    created_at: str

@dataclass
class PersonalityProfile:
    motivation_style: str  # intrinsic, extrinsic, mixed
    learning_preference: str  # visual, auditory, kinesthetic
    goal_orientation: str  # achievement, mastery, performance
    communication_style: str  # direct, supportive, challenging
    stress_response: str  # approach, avoidance, mixed
    last_updated: str

class ConversationState(TypedDict):
    user_input: str
    conversation_history: List[Dict]
    current_goals: List[Dict]
    personality_profile: Dict
    gathered_resources: List[Dict]
    recommended_actions: List[str]
    emotional_state: str
    progress_metrics: Dict
    response: str

# Memory Management System
class MotivatorMemory:
    def __init__(self, db_path: str, buffer_size: int = 20):
        self.db_path = db_path
        self.buffer_size = buffer_size
        self.conversation_buffer = deque(maxlen=buffer_size)
        self.init_database()
    
    def init_database(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY,
                user_message TEXT,
                ai_response TEXT,
                timestamp TEXT,
                emotional_state TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS goals (
                id TEXT PRIMARY KEY,
                title TEXT,
                description TEXT,
                category TEXT,
                target_date TEXT,
                progress REAL,
                milestones TEXT,
                created_at TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS personality (
                id INTEGER PRIMARY KEY,
                motivation_style TEXT,
                learning_preference TEXT,
                goal_orientation TEXT,
                communication_style TEXT,
                stress_response TEXT,
                last_updated TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def add_conversation(self, user_message: str, ai_response: str, emotional_state: str):
        # Add to buffer
        conversation = {
            "user_message": user_message,
            "ai_response": ai_response,
            "timestamp": datetime.now().isoformat(),
            "emotional_state": emotional_state
        }
        self.conversation_buffer.append(conversation)
        
        # Save to database
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO conversations (user_message, ai_response, timestamp, emotional_state)
            VALUES (?, ?, ?, ?)
        ''', (user_message, ai_response, conversation["timestamp"], emotional_state))
        conn.commit()
        conn.close()
    
    def get_recent_conversations(self, limit: int = None) -> List[Dict]:
        if limit is None:
            limit = self.buffer_size
        return list(self.conversation_buffer)[-limit:]
    
    def save_goal(self, goal: Goal):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT OR REPLACE INTO goals 
            (id, title, description, category, target_date, progress, milestones, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (goal.id, goal.title, goal.description, goal.category, 
              goal.target_date, goal.progress, json.dumps(goal.milestones), goal.created_at))
        conn.commit()
        conn.close()
    
    def get_goals(self) -> List[Goal]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM goals')
        rows = cursor.fetchall()
        conn.close()
        
        goals = []
        for row in rows:
            goals.append(Goal(
                id=row[0], title=row[1], description=row[2], category=row[3],
                target_date=row[4], progress=row[5], 
                milestones=json.loads(row[6]), created_at=row[7]
            ))
        return goals
    
    def update_personality(self, profile: PersonalityProfile):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT OR REPLACE INTO personality 
            (id, motivation_style, learning_preference, goal_orientation, 
             communication_style, stress_response, last_updated)
            VALUES (1, ?, ?, ?, ?, ?, ?)
        ''', (profile.motivation_style, profile.learning_preference, 
              profile.goal_orientation, profile.communication_style,
              profile.stress_response, profile.last_updated))
        conn.commit()
        conn.close()

# Tools for Resource Gathering
class TavilySearchTool(BaseTool):
    name = "tavily_search"
    description = "Search for motivational content and resources on the web"
    
    def __init__(self):
        self.client = TavilyClient(api_key=Config.TAVILY_API_KEY)
    
    def _run(self, query: str) -> str:
        try:
            response = self.client.search(
                query=f"motivation {query} personal development",
                search_depth="advanced",
                max_results=5
            )
            return json.dumps(response.get("results", []))
        except Exception as e:
            return f"Search error: {str(e)}"

class YouTubeSearchTool(BaseTool):
    name = "youtube_search"
    description = "Find motivational videos on YouTube"
    
    def _run(self, query: str) -> str:
        try:
            url = "https://www.googleapis.com/youtube/v3/search"
            params = {
                "part": "snippet",
                "q": f"motivation {query}",
                "type": "video",
                "maxResults": 5,
                "key": Config.YOUTUBE_API_KEY
            }
            response = requests.get(url, params=params)
            data = response.json()
            
            results = []
            for item in data.get("items", []):
                results.append({
                    "title": item["snippet"]["title"],
                    "description": item["snippet"]["description"][:200],
                    "url": f"https://youtube.com/watch?v={item['id']['videoId']}"
                })
            return json.dumps(results)
        except Exception as e:
            return f"YouTube search error: {str(e)}"

class QuoteGeneratorTool(BaseTool):
    name = "motivational_quote"
    description = "Generate personalized motivational quotes"
    
    def _run(self, personality_type: str, goal_category: str) -> str:
        quotes_db = {
            "achievement": [
                "Success is not final, failure is not fatal: it is the courage to continue that counts.",
                "The only way to do great work is to love what you do."
            ],
            "health": [
                "Take care of your body. It's the only place you have to live.",
                "A healthy outside starts from the inside."
            ],
            "career": [
                "Your career is a marathon, not a sprint.",
                "Opportunities don't happen. You create them."
            ]
        }
        
        category_quotes = quotes_db.get(goal_category, quotes_db["achievement"])
        import random
        return random.choice(category_quotes)

# Emotional State Detection
class EmotionAnalyzer:
    @staticmethod
    def analyze_emotion(text: str) -> str:
        # Simple keyword-based emotion detection
        positive_words = ["happy", "excited", "motivated", "confident", "great", "awesome"]
        negative_words = ["sad", "frustrated", "tired", "overwhelmed", "stressed", "difficult"]
        neutral_words = ["okay", "fine", "normal", "usual"]
        
        text_lower = text.lower()
        
        positive_count = sum(1 for word in positive_words if word in text_lower)
        negative_count = sum(1 for word in negative_words if word in text_lower)
        
        if positive_count > negative_count:
            return "positive"
        elif negative_count > positive_count:
            return "negative"
        else:
            return "neutral"

# LangGraph Implementation
class MotivatorAgent:
    def __init__(self):
        self.memory = MotivatorMemory(Config.DB_PATH, Config.BUFFER_SIZE)
        self.llm = ChatOpenAI(
            api_key=Config.OPENAI_API_KEY,
            model="gpt-4-turbo-preview",
            temperature=0.7
        )
        self.tools = {
            "search": TavilySearchTool(),
            "youtube": YouTubeSearchTool(),
            "quote": QuoteGeneratorTool()
        }
        self.graph = self.create_graph()
    
    def create_graph(self) -> StateGraph:
        graph = StateGraph(ConversationState)
        
        # Add nodes
        graph.add_node("input_processing", self.process_input)
        graph.add_node("memory_retrieval", self.retrieve_memory)
        graph.add_node("resource_gathering", self.gather_resources)
        graph.add_node("personalization", self.personalize_response)
        graph.add_node("response_generation", self.generate_response)
        graph.add_node("memory_update", self.update_memory)
        
        # Add edges
        graph.add_edge("input_processing", "memory_retrieval")
        graph.add_edge("memory_retrieval", "resource_gathering")
        graph.add_edge("resource_gathering", "personalization")
        graph.add_edge("personalization", "response_generation")
        graph.add_edge("response_generation", "memory_update")
        graph.add_edge("memory_update", END)
        
        # Set entry point
        graph.set_entry_point("input_processing")
        
        return graph.compile()
    
    def process_input(self, state: ConversationState) -> ConversationState:
        """Process and analyze user input"""
        user_input = state["user_input"]
        
        # Detect emotional state
        emotional_state = EmotionAnalyzer.analyze_emotion(user_input)
        state["emotional_state"] = emotional_state
        
        return state
    
    def retrieve_memory(self, state: ConversationState) -> ConversationState:
        """Retrieve relevant conversation history and goals"""
        # Get recent conversations
        recent_conversations = self.memory.get_recent_conversations(10)
        state["conversation_history"] = recent_conversations
        
        # Get current goals
        goals = self.memory.get_goals()
        state["current_goals"] = [asdict(goal) for goal in goals]
        
        return state
    
    def gather_resources(self, state: ConversationState) -> ConversationState:
        """Gather relevant resources based on user input and goals"""
        user_input = state["user_input"]
        resources = []
        
        try:
            # Search for relevant content
            search_results = self.tools["search"]._run(user_input)
            resources.append({"type": "web_search", "content": search_results})
            
            # Get motivational quote
            goal_category = "achievement"  # Default, could be inferred
            quote = self.tools["quote"]._run("achievement", goal_category)
            resources.append({"type": "quote", "content": quote})
            
        except Exception as e:
            resources.append({"type": "error", "content": f"Resource gathering error: {str(e)}"})
        
        state["gathered_resources"] = resources
        return state
    
    def personalize_response(self, state: ConversationState) -> ConversationState:
        """Personalize response based on user profile and emotional state"""
        emotional_state = state["emotional_state"]
        
        # Generate personalized recommendations
        recommendations = []
        
        if emotional_state == "negative":
            recommendations.extend([
                "Take a 5-minute break and practice deep breathing",
                "Listen to your favorite uplifting music",
                "Review your recent achievements"
            ])
        elif emotional_state == "positive":
            recommendations.extend([
                "This is a great time to tackle a challenging task",
                "Consider setting a new ambitious goal",
                "Share your positive energy with someone"
            ])
        else:
            recommendations.extend([
                "Review your daily goals and priorities",
                "Take a moment to appreciate your progress",
                "Plan something you're looking forward to"
            ])
        
        state["recommended_actions"] = recommendations
        return state
    
    def generate_response(self, state: ConversationState) -> ConversationState:
        """Generate personalized motivational response"""
        user_input = state["user_input"]
        emotional_state = state["emotional_state"]
        recommendations = state["recommended_actions"]
        resources = state["gathered_resources"]
        
        # Create context for the LLM
        context = f"""
        User input: {user_input}
        Emotional state: {emotional_state}
        Recent conversations: {len(state['conversation_history'])} messages
        Current goals: {len(state['current_goals'])} active goals
        Recommendations: {', '.join(recommendations[:3])}
        """
        
        # Get quote from resources
        quote = ""
        for resource in resources:
            if resource["type"] == "quote":
                quote = resource["content"]
                break
        
        prompt = ChatPromptTemplate.from_template("""
        You are a personalized motivational agent. Based on the user's input and context, 
        provide an encouraging, actionable response that:
        
        1. Acknowledges their current emotional state
        2. Provides specific, actionable advice
        3. References their goals when relevant
        4. Maintains a supportive but not overly cheerful tone
        
        Context: {context}
        
        Include this motivational quote naturally in your response: "{quote}"
        
        Keep your response conversational, under 200 words, and focused on practical next steps.
        """)
        
        messages = prompt.format_messages(context=context, quote=quote)
        response = self.llm.invoke(messages)
        
        state["response"] = response.content
        return state
    
    def update_memory(self, state: ConversationState) -> ConversationState:
        """Update conversation memory"""
        self.memory.add_conversation(
            user_message=state["user_input"],
            ai_response=state["response"],
            emotional_state=state["emotional_state"]
        )
        return state
    
    def chat(self, user_input: str) -> str:
        """Main chat interface"""
        initial_state = ConversationState(
            user_input=user_input,
            conversation_history=[],
            current_goals=[],
            personality_profile={},
            gathered_resources=[],
            recommended_actions=[],
            emotional_state="neutral",
            progress_metrics={},
            response=""
        )
        
        final_state = self.graph.invoke(initial_state)
        return final_state["response"]

# Voice Interface
class VoiceInterface:
    def __init__(self, agent: MotivatorAgent):
        self.agent = agent
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        self.tts_engine = pyttsx3.init()
        self.listening = False
        self.audio_queue = queue.Queue()
    
    def listen_for_wake_word(self):
        """Listen for wake word activation"""
        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source)
        
        while True:
            try:
                with self.microphone as source:
                    audio = self.recognizer.listen(source, timeout=1, phrase_time_limit=3)
                
                text = self.recognizer.recognize_google(audio).lower()
                if "hey motivator" in text or "motivator" in text:
                    self.handle_voice_input()
                    
            except sr.WaitTimeoutError:
                pass
            except sr.UnknownValueError:
                pass
            except Exception as e:
                print(f"Voice recognition error: {e}")
    
    def handle_voice_input(self):
        """Handle voice input after wake word detection"""
        self.speak("I'm listening, how can I motivate you today?")
        
        try:
            with self.microphone as source:
                audio = self.recognizer.listen(source, timeout=10, phrase_time_limit=15)
            
            user_input = self.recognizer.recognize_google(audio)
            print(f"User said: {user_input}")
            
            response = self.agent.chat(user_input)
            self.speak(response)
            
        except sr.WaitTimeoutError:
            self.speak("I didn't hear anything. Try again when you're ready.")
        except sr.UnknownValueError:
            self.speak("I couldn't understand that. Could you repeat?")
        except Exception as e:
            self.speak("Sorry, I had trouble processing that.")
            print(f"Voice processing error: {e}")
    
    def speak(self, text: str):
        """Convert text to speech"""
        self.tts_engine.say(text)
        self.tts_engine.runAndWait()
    
    def start_listening(self):
        """Start continuous listening in background thread"""
        self.listening = True
        listening_thread = threading.Thread(target=self.listen_for_wake_word)
        listening_thread.daemon = True
        listening_thread.start()

# Streamlit GUI
def create_streamlit_app():
    st.set_page_config(
        page_title="Personal Motivator Agent",
        page_icon="🚀",
        layout="wide"
    )
    
    # Initialize agent
    if "agent" not in st.session_state:
        st.session_state.agent = MotivatorAgent()
    
    if "voice_interface" not in st.session_state:
        st.session_state.voice_interface = VoiceInterface(st.session_state.agent)
    
    # UI Layout
    st.title("🚀 Personal Motivator Agent")
    st.markdown("Your AI companion for motivation and personal growth")
    
    # Sidebar for controls
    with st.sidebar:
        st.header("Controls")
        
        if st.button("🎤 Start Voice Mode"):
            st.session_state.voice_interface.start_listening()
            st.success("Voice mode activated! Say 'Hey Motivator' to interact.")
        
        st.header("Goals")
        with st.form("goal_form"):
            goal_title = st.text_input("Goal Title")
            goal_desc = st.text_area("Description")
            goal_category = st.selectbox("Category", ["Career", "Health", "Personal", "Financial"])
            target_date = st.date_input("Target Date")
            
            if st.form_submit_button("Add Goal"):
                goal = Goal(
                    id=f"goal_{datetime.now().timestamp()}",
                    title=goal_title,
                    description=goal_desc,
                    category=goal_category.lower(),
                    target_date=target_date.isoformat(),
                    progress=0.0,
                    milestones=[],
                    created_at=datetime.now().isoformat()
                )
                st.session_state.agent.memory.save_goal(goal)
                st.success("Goal added successfully!")
        
        # Display current goals
        goals = st.session_state.agent.memory.get_goals()
        if goals:
            st.header("Current Goals")
            for goal in goals:
                with st.expander(goal.title):
                    st.write(f"**Category:** {goal.category}")
                    st.write(f"**Description:** {goal.description}")
                    st.write(f"**Progress:** {goal.progress:.1%}")
                    st.write(f"**Target Date:** {goal.target_date}")
    
    # Main chat interface
    st.header("💬 Chat with Your Motivator")
    
    # Chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    # Display chat history
    for chat in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(chat["user"])
        with st.chat_message("assistant"):
            st.write(chat["assistant"])
    
    # Chat input
    user_input = st.chat_input("Share what's on your mind...")
    
    if user_input:
        # Add user message to history
        with st.chat_message("user"):
            st.write(user_input)
        
        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = st.session_state.agent.chat(user_input)
                st.write(response)
        
        # Update chat history
        st.session_state.chat_history.append({
            "user": user_input,
            "assistant": response
        })

# CLI Interface
class CLIInterface:
    def __init__(self, agent: MotivatorAgent):
        self.agent = agent
        self.voice_interface = VoiceInterface(agent)
    
    def run(self):
        print("🚀 Personal Motivator Agent CLI")
        print("Commands: chat, voice, goals, quit")
        
        while True:
            command = input("\n> ").strip().lower()
            
            if command == "quit":
                break
            elif command == "chat":
                self.chat_mode()
            elif command == "voice":
                self.voice_mode()
            elif command == "goals":
                self.show_goals()
            else:
                print("Unknown command. Try: chat, voice, goals, quit")
    
    def chat_mode(self):
        print("💬 Chat mode (type 'back' to return)")
        while True:
            user_input = input("You: ").strip()
            if user_input.lower() == "back":
                break
            
            response = self.agent.chat(user_input)
            print(f"Motivator: {response}")
    
    def voice_mode(self):
        print("🎤 Voice mode activated. Say 'Hey Motivator' to interact.")
        print("Press Ctrl+C to stop")
        try:
            self.voice_interface.start_listening()
            input("Press Enter to stop voice mode...")
        except KeyboardInterrupt:
            print("\nVoice mode stopped.")
    
    def show_goals(self):
        goals = self.agent.memory.get_goals()
        if not goals:
            print("No goals set yet.")
            return
        
        print("\n📋 Your Goals:")
        for i, goal in enumerate(goals, 1):
            print(f"{i}. {goal.title} ({goal.category})")
            print(f"   Progress: {goal.progress:.1%}")
            print(f"   Target: {goal.target_date}")

# Main execution
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "gui":
        # Run Streamlit GUI
        create_streamlit_app()
    else:
        # Run CLI interface
        agent = MotivatorAgent()
        cli = CLIInterface(agent)
        cli.run()

# Example usage and testing
"""
To run this system:

1. Install dependencies:
   pip install langchain langgraph tavily-python openai streamlit speech-recognition pyttsx3

2. Set environment variables:
   export OPENAI_API_KEY="your_openai_key"
   export TAVILY_API_KEY="your_tavily_key"
   export YOUTUBE_API_KEY="your_youtube_key"

3. Run CLI version:
   python motivator_agent.py

4. Run GUI version:
   python motivator_agent.py gui
   or
   streamlit run motivator_agent.py

5. Test the system:
   - CLI: Type commands like "chat", "voice", "goals"
   - GUI: Use the web interface for chat and goal management
   - Voice: Say "Hey Motivator" followed by your message
"""