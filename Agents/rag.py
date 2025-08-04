import streamlit as st
import os
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, ToolMessage
from operator import add as add_messages
from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
import graphviz
from pydantic import BaseModel

load_dotenv()

# Validate API key
if "GOOGLE_API_KEY" not in os.environ or not os.environ["GOOGLE_API_KEY"]:
    st.error("GOOGLE_API_KEY not found. Set it in your .env file.")
    st.stop()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2
)

embeddings = OllamaEmbeddings(model="all-minilm")

retriever = None

persist_directory = "E:\\AGENTS\\Agents"
collection_name = "Stock_Market"

# ---- Tool Definition ----

class RetrieverInput(BaseModel):
    query: str

@tool
def retriever_tool(input_data: RetrieverInput) -> str:
    """
    Search the documents using a query and return relevant information.
    """
    global retriever
    if not retriever:
        return "Retriever not initialized. Please upload a document first!"
    
    query = input_data.query
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant information found."

    return "\n\n".join([f"Document {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])

tools = [retriever_tool]
llm = llm.bind(tools=tools)

# ---- Agent State and Logic ----

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

def should_continue(state: AgentState):
    result = state['messages'][-1]
    return hasattr(result, 'tool_calls') and len(result.tool_calls) > 0

system_prompt = """
You are a highly intelligent assistant built using Retrieval-Augmented Generation (RAG). You are connected to a document retriever that supplies you with relevant context.

Your job is to:
1. Carefully read the retrieved documents.
2. Extract the most accurate and relevant information.
3. Combine facts logically without making things up (no hallucinations).
4. Clearly cite or reflect which part of the context your answer is based on.
5. If the answer cannot be found in the provided context, respond with "The answer is not available in the retrieved information."

Always answer as concisely and factually as possible. Use markdown for formatting and structure.
"""

tools_dict = {t.name: t for t in tools}

def call_llm(state: AgentState) -> AgentState:
    messages = [SystemMessage(content=system_prompt)] + list(state['messages'])
    message = llm.invoke(messages)
    return {'messages': [message]}

def take_action(state: AgentState) -> AgentState:
    tool_calls = state['messages'][-1].tool_calls
    results = []
    for t in tool_calls:
        if t['name'] not in tools_dict:
            result = "Invalid tool name."
        else:
            result = tools_dict[t['name']].invoke({"query": t['args'].get('query', '')})
        results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))
    return {'messages': results}

graph = StateGraph(AgentState)
graph.add_node("llm", call_llm)
graph.add_node("retriever_agent", take_action)
graph.add_conditional_edges("llm", should_continue, {True: "retriever_agent", False: END})
graph.add_edge("retriever_agent", "llm")
graph.set_entry_point("llm")
rag_agent = graph.compile()

# ---- Streamlit UI ----

st.set_page_config(page_title="RAG Agent PDF", layout="wide")
st.title("📄 RAG Agent for Stock Market PDFs")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    pdf_path = os.path.join(persist_directory, uploaded_file.name)
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    try:
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
        st.success(f"Loaded PDF with {len(pages)} pages.")
    except Exception as e:
        st.error(f"Failed to load PDF: {e}")
        st.stop()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    pages_split = text_splitter.split_documents(pages)

    try:
        vectorstore = Chroma.from_documents(
            documents=pages_split,
            embedding=embeddings,
            persist_directory=persist_directory,
            collection_name=collection_name
        )
        st.success("✅ Vector store created.")
    except Exception as e:
        st.error(f"Vector store setup failed: {e}")
        st.stop()

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})

    st.divider()

    if 'conversation' not in st.session_state:
        st.session_state.conversation = []

    question = st.text_input("💬 Ask something about this PDF:", "")

    if question:
        st.session_state.conversation.append(HumanMessage(content=question))
        result = rag_agent.invoke({"messages": st.session_state.conversation})
        agent_messages = result['messages']
        st.session_state.conversation += agent_messages

        st.markdown("### 🤖 Agent Response")
        st.markdown(agent_messages[-1].content)

    # ---- Visualization ----

    def visualize_agent_execution_path(conversation):
        dot = graphviz.Digraph(format="png")
        dot.attr(rankdir='LR', size='8,5')

        dot.node("llm", "LLM", shape="box", style="filled", fillcolor="lightblue")
        dot.node("retriever_agent", "Retriever Tool", shape="box", style="filled", fillcolor="lightgreen")
        dot.node("END", "End", shape="doublecircle", style="filled", fillcolor="lightgrey")

        dot.edge("llm", "retriever_agent", label="tool_calls present")
        dot.edge("llm", "END", label="no tool_calls")
        dot.edge("retriever_agent", "llm", label="returns tool output")

        if len(conversation) >= 2:
            last_messages = conversation[-2:]
            llm_response = last_messages[-1]
            if hasattr(llm_response, "tool_calls") and len(llm_response.tool_calls) > 0:
                dot.edge("llm", "retriever_agent", color="red", penwidth="2")
                dot.edge("retriever_agent", "llm", color="red", penwidth="2")
            else:
                dot.edge("llm", "END", color="red", penwidth="2")

        st.graphviz_chart(dot)

    st.markdown("### 📊 Agent Execution Flow")
    visualize_agent_execution_path(st.session_state.conversation)

    # ---- Logs ----

    st.markdown("### 📝 Message Log")
    for i, msg in enumerate(st.session_state.conversation):
        role = msg.type.capitalize()
        content = msg.content if hasattr(msg, "content") else str(msg)
        with st.expander(f"{role} Message {i+1}"):
            st.markdown(content)

else:
    st.info("Upload a PDF file to begin using the RAG agent.")
