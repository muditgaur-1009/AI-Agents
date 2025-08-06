from typing import TypedDict, List, Dict, Optional
from langchain.llms import OpenAI
from langchain.memory import ConversationBufferMemory, VectorStoreRetrieverMemory
from langchain.chains import ConversationChain
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langgraph.graph import StateGraph, START, END
from datetime import datetime
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import OllamaLLM
import json
import os

# ----------------------------
# Define Agent State
# ----------------------------
class AgentState(TypedDict):
    input: str
    result: str
    working_memory: dict
    episodic_memory: List[Dict]
    semantic_memory: Dict[str, str]

# ----------------------------
# Initialize Components
# ----------------------------
llm = OllamaLLM(model="llama3.2:1b")

# Short-Term Memory
short_term_memory = ConversationBufferMemory(return_messages=True)

# Long-Term Memory (VectorStore) - Create or Load
embedding_model = OllamaEmbeddings(model="all-minilm")

# Vector store file path in current directory
vector_store_path = "vector_memory"

def initialize_vector_store():
    """Initialize or load the vector store"""
    if os.path.exists(vector_store_path):
        try:
            # Try to load existing vector store
            vectorstore = FAISS.load_local(vector_store_path, embedding_model, allow_dangerous_deserialization=True)
            print("Loaded existing vector store.")
            return vectorstore
        except Exception as e:
            print(f"Error loading vector store: {e}")
            print("Creating new vector store...")
    
    # Create new vector store with some initial documents
    initial_docs = [
        "This is the beginning of our conversation memory.",
        "I am an AI assistant with multiple types of memory systems.",
        "I can remember our conversations and learn from them."
    ]
    
    vectorstore = FAISS.from_texts(initial_docs, embedding_model)
    
    # Save the vector store
    try:
        vectorstore.save_local(vector_store_path)
        print("Created and saved new vector store.")
    except Exception as e:
        print(f"Warning: Could not save vector store: {e}")
    
    return vectorstore

# Initialize vector store
vectorstore = initialize_vector_store()
retriever_memory = VectorStoreRetrieverMemory(retriever=vectorstore.as_retriever())

# Episodic Memory Manager
class EpisodicMemoryManager:
    def __init__(self, path="episodic_memory.json"):
        self.path = path

    def save_episode(self, input_text, output_text):
        entry = {
            "timestamp": datetime.now().isoformat(),
            "input": input_text,
            "output": output_text
        }
        history = self.load()
        history.append(entry)
        try:
            with open(self.path, "w") as f:
                json.dump(history, f, indent=4)
        except Exception as e:
            print(f"Warning: Could not save episode: {e}")

    def load(self):
        if not os.path.exists(self.path):
            return []
        try:
            with open(self.path, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: Could not load episodes: {e}")
            return []

episodic_manager = EpisodicMemoryManager()

# Semantic Memory (dictionary-based)
semantic_memory = {
    "Paris": "Capital of France",
    "LangGraph": "A LangChain library for multi-step workflows",
    "BOB": "An AI engineer working on financial and legal agents"
}

# Procedural Memory (skill storage)
class ProceduralMemory:
    def __init__(self):
        self.skills = {
            "make_tea": ["Boil water", "Add tea leaves", "Steep", "Serve"],
            "greet": ["Say Hello", "Ask how the user is doing"],
            "code": ["Understand requirements", "Write code", "Test code", "Debug if needed"]
        }

    def perform(self, task):
        # Clean the task string
        task = task.replace("perform", "").strip()
        for skill_name in self.skills:
            if skill_name in task.lower():
                return self.skills[skill_name]
        return ["Unknown task - no procedure found"]

procedural_memory = ProceduralMemory()

# ----------------------------
# LangGraph Node Function
# ----------------------------
def memory_node(state: AgentState) -> AgentState:
    user_input = state["input"]

    try:
        # Short-term + long-term conversation
        convo = ConversationChain(
            llm=llm,
            memory=short_term_memory,
            verbose=False
        )
        output = convo.run(user_input)

        # Save to episodic memory
        episodic_manager.save_episode(user_input, output)

        # Update working memory
        state["working_memory"]["last_input"] = user_input
        state["working_memory"]["last_output"] = output
        state["working_memory"]["timestamp"] = datetime.now().isoformat()

        # Check semantic memory if relevant
        semantic_additions = []
        for key in semantic_memory:
            if key.lower() in user_input.lower():
                semantic_additions.append(f"Semantic Fact: {key} - {semantic_memory[key]}")
        
        if semantic_additions:
            output += "\n" + "\n".join(semantic_additions)

        # Try procedural if user asks to 'perform' something
        if "perform" in user_input.lower():
            steps = procedural_memory.perform(user_input)
            output += f"\nProcedural Steps: {' → '.join(steps)}"

        # Add to vector store for long-term memory
        try:
            vectorstore.add_texts([f"User: {user_input}\nAssistant: {output}"])
            vectorstore.save_local(vector_store_path)
        except Exception as e:
            print(f"Warning: Could not update vector store: {e}")

        state["result"] = output
        state["episodic_memory"] = episodic_manager.load()

    except Exception as e:
        error_msg = f"Error processing request: {str(e)}"
        print(error_msg)
        state["result"] = error_msg

    return state

# ----------------------------
# Build LangGraph
# ----------------------------
graph = StateGraph(AgentState)
graph.add_node("memory_node", memory_node)
graph.set_entry_point("memory_node")
graph.set_finish_point("memory_node")
app = graph.compile()

# ----------------------------
# Helper Functions
# ----------------------------
def show_memory_stats():
    """Display current memory statistics"""
    episodes = episodic_manager.load()
    print(f"\n--- Memory Statistics ---")
    print(f"Episodic memories: {len(episodes)}")
    print(f"Semantic facts: {len(semantic_memory)}")
    print(f"Procedural skills: {len(procedural_memory.skills)}")
    if episodes:
        print(f"First episode: {episodes[0]['timestamp']}")
        print(f"Last episode: {episodes[-1]['timestamp']}")

def add_semantic_fact(key, value):
    """Add a new semantic memory fact"""
    semantic_memory[key] = value
    print(f"Added semantic fact: {key} -> {value}")

# ----------------------------
# Run the LangGraph App
# ----------------------------
if __name__ == "__main__":
    print("Memory-Enhanced AI Agent Started!")
    print("Commands: 'exit'/'quit' to stop, 'stats' for memory info, 'add fact <key> <value>' to add semantic memory")
    print("-" * 50)
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ["exit", "quit"]:
                print("Goodbye!")
                break
            
            if user_input.lower() == "stats":
                show_memory_stats()
                continue
            
            if user_input.lower().startswith("add fact"):
                parts = user_input[8:].strip().split(" ", 1)
                if len(parts) == 2:
                    add_semantic_fact(parts[0], parts[1])
                else:
                    print("Usage: add fact <key> <value>")
                continue

            if not user_input:
                continue

            init_state = AgentState(
                input=user_input,
                result="",
                working_memory={},
                episodic_memory=[],
                semantic_memory=semantic_memory
            )

            output = app.invoke(init_state)
            print(f"Agent: {output['result']}")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")
            continue