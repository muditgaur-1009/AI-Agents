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
import networkx as nx
import matplotlib.pyplot as plt
from dotenv import load_dotenv

load_dotenv()  # Load .env variables


########### Setup and Helpers ###########

# Validate GOOGLE_API_KEY
if "GOOGLE_API_KEY" not in os.environ or not os.environ["GOOGLE_API_KEY"]:
    st.error("GOOGLE_API_KEY not found in your environment. Please set it in your .env file or export it.")
    st.stop()


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2
)

embeddings = OllamaEmbeddings(model="all-minilm")


# Tool retriever placeholder, will be set after PDF upload & vector store build
retriever = None

persist_directory = "E:\\AGENTS\\Agents"
collection_name = "Stock_Market"


@tool
def retriever_tool(query: str) -> str:
    """Search the documents and return info."""
    global retriever

    if not retriever:
        return "Retriever not initialized. Please upload a document first!"

    docs = retriever.invoke(query)
    if not docs:
        return "I found no relevant information in the documents."

    results = []
    for i, doc in enumerate(docs):
        results.append(f"Document {i + 1}:\n{doc.page_content}")
    return "\n\n".join(results)


tools = [retriever_tool]
llm = llm.bind(tools=tools)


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

Always answer as concisely and factually as possible. Do not invent or assume information. Prioritize helpfulness, honesty, and factual accuracy.

Use markdown for formatting and structure if needed.
"""

tools_dict = {our_tool.name: our_tool for our_tool in tools}  # Name->tool mapping


def call_llm(state: AgentState) -> AgentState:
    messages = list(state['messages'])
    messages = [SystemMessage(content=system_prompt)] + messages
    message = llm.invoke(messages)
    return {'messages': [message]}


def take_action(state: AgentState) -> AgentState:
    tool_calls = state['messages'][-1].tool_calls
    results = []
    for t in tool_calls:
        if not t['name'] in tools_dict:
            result = "Incorrect Tool Name, Please Retry and Select tool from List of Available tools."
        else:
            result = tools_dict[t['name']].invoke(t['args'].get('query', ''))

        results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))

    return {'messages': results}


graph = StateGraph(AgentState)
graph.add_node("llm", call_llm)
graph.add_node("retriever_agent", take_action)
graph.add_conditional_edges("llm", should_continue, {True: "retriever_agent", False: END})
graph.add_edge("retriever_agent", "llm")
graph.set_entry_point("llm")
rag_agent = graph.compile()


########### STREAMLIT INTERFACE ###########

st.title("📄 RAG Agent Interactive for Stock Market PDFs")

uploaded_file = st.file_uploader("Upload PDF Document", type=["pdf"])

if uploaded_file is not None:
    # Save uploaded file temporarily
    pdf_path = os.path.join(persist_directory, uploaded_file.name)
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Load PDF and split text chunks
    try:
        pdf_loader = PyPDFLoader(pdf_path)
        pages = pdf_loader.load()
        st.success(f"PDF Loaded: {uploaded_file.name} with {len(pages)} pages.")
    except Exception as e:
        st.error(f"Error loading PDF: {e}")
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
        st.success("ChromaDB vector store created!")
    except Exception as e:
        st.error(f"Error setting up DB: {e}")
        st.stop()

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    # Allow questions to be asked
    user_question = st.text_input("Ask a question about the document:", "")

    if 'conversation' not in st.session_state:
        st.session_state.conversation = []

    if user_question:
        st.session_state.conversation.append(HumanMessage(content=user_question))

        # Invoke rag agent with conversation so far
        result = rag_agent.invoke({"messages": st.session_state.conversation})
        LLMMessages = result['messages']

        # Append agent response
        st.session_state.conversation += LLMMessages

        # Display the last LLM message content
        st.markdown("### Agent Response:")
        st.write(LLMMessages[-1].content)

    # Visualize the agent graph and current state graphically
    st.markdown("### Agent Execution Graph")

    # Draw graph with networkx
    G = nx.DiGraph()

    # Add nodes
    G.add_node("llm", label="LLM Node")
    G.add_node("retriever_agent", label="Retriever Node")
    G.add_node("END", label="End")

    # Add edges with labels
    G.add_edge("llm", "retriever_agent", label="if tool_calls present")
    G.add_edge("llm", "END", label="if no tool_calls")
    G.add_edge("retriever_agent", "llm")

    pos = nx.spring_layout(G)

    plt.figure(figsize=(8, 5))
    nx.draw_networkx_nodes(G, pos, node_size=1500, node_color="skyblue")
    nx.draw_networkx_edges(G, pos, arrowstyle='-|>', arrowsize=20)
    nx.draw_networkx_labels(G, pos, font_size=10)

    edge_labels = nx.get_edge_attributes(G, 'label')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red', font_size=8)

    st.pyplot(plt)


else:
    st.info("Please upload a PDF file to start the agent.")

