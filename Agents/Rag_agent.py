import os 
from langgraph.graph import StateGraph,END
from typing import TypedDict,Annotated,Sequence
from langchain_core.messages import BaseMessage,SystemMessage,HumanMessage,ToolMessage
from operator import add as add_messages
from langchain_ollama import OllamaLLM
from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.tools import tool
import getpass
import os
from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv
load_dotenv()  # this loads variables from .env into os.environ

if "GOOGLE_API_KEY" not in os.environ or not os.environ["GOOGLE_API_KEY"]:
    raise ValueError("GOOGLE_API_KEY not found in your environment. Please set it in your .env file or export it.")

# Now you can continue initializing your LLM etc.

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2
)


embeddings=OllamaEmbeddings(model="all-minilm")

pdf_path=r"E:\AGENTS\Agents\mudit_gaur_2025.pdf"

if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"File not found")

pdf_loader=PyPDFLoader(pdf_path)

try:
    pages=pdf_loader.load()
    print(f"PDF has been loaded and has {len(pages)} pages")
except Exception as e:
    print(f"Error Loading pdf: {e}")
    raise

text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200

)
pages_split=text_splitter.split_documents(pages)


persist_directory="E:\AGENTS\Agents"
collection_name="Stock_Market"

if not os.path.exists(persist_directory):
    os.makedirs(persist_directory)


try:
    vectorstore=Chroma.from_documents(
        documents=pages_split,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name   
    )
    print(f"Created ChromaDB vector store !!")

except Exception as e:
    print(f"Error setting up DB : {str(e)}")
    raise


retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)


@tool
def retriever_tool(query:str)->str:
    """    
    This tool searches and returns the information from the document.
    """

    docs=retriever.invoke(query)

    if not docs:
        return "I found no relevant information in the documents"
    

    results=[]
    for i, doc in enumerate(docs):
        results.append(f"Documents {i+1}: \n {doc.page_content}")

        return "\n\n".join(results)
    

tools=[retriever_tool]

llm=llm.bind(tools=tools)

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


def should_continue(state: AgentState):
    """check if th last message contains the tool call"""
    result=state['messages'][-1]
    return hasattr(result,'tool_calls') and len(result.tool_calls) >0



system_prompt = """
You are an intelligent AI assistant who answers questions about Stock Market Performance in 2024 based on the PDF document loaded into your knowledge base.
Use the retriever tool available to answer questions about the stock market performance data. You can make multiple calls if needed.
If you need to look up some information before asking a follow up question, you are allowed to do that!
Please always cite the specific parts of the documents you use in your answers.
"""


tools_dict = {our_tool.name: our_tool for our_tool in tools} # Creating a dictionary of our tools

def call_llm(state: AgentState) ->AgentState:
    """function to call the LLM with the current state."""
    messages=list(state['messages'])
    messages = [SystemMessage(content=system_prompt)] + messages
    message = llm.invoke(messages)
    return {'messages': [message]}


def take_action(state: AgentState) -> AgentState:
    """Execute tool calls from the LLM's response."""

    tool_calls = state['messages'][-1].tool_calls
    results = []
    for t in tool_calls:
        print(f"Calling Tool: {t['name']} with query: {t['args'].get('query', 'No query provided')}")
        
        if not t['name'] in tools_dict: # Checks if a valid tool is present
            print(f"\nTool: {t['name']} does not exist.")
            result = "Incorrect Tool Name, Please Retry and Select tool from List of Available tools."
        
        else:
            result = tools_dict[t['name']].invoke(t['args'].get('query', ''))
            print(f"Result length: {len(str(result))}")
            

        # Appends the Tool Message
        results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))

    print("Tools Execution Complete. Back to the model!")
    return {'messages': results}


graph=StateGraph(AgentState)

graph.add_node("llm",call_llm)
graph.add_node("retriever_agent",take_action)

graph.add_conditional_edges(
    "llm",
    should_continue,
    {True: "retriever_agent",False:END}
)

graph.add_edge("retriever_agent","llm")
graph.set_entry_point("llm")


rag_agent=graph.compile()

def running_agent():
    print("\n=== RAG AGENT===")
    
    while True:
        user_input = input("\nWhat is your question: ")
        if user_input.lower() in ['exit', 'quit']:
            break
            
        messages = [HumanMessage(content=user_input)] # converts back to a HumanMessage type

        result = rag_agent.invoke({"messages": messages})
        
        print("\n=== ANSWER ===")
        print(result['messages'][-1].content)


running_agent()