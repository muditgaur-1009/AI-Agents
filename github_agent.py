"""
GitHub MCP Server Agent using LangGraph
A coding assistant that interacts with GitHub repositories
"""

import os
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
import requests
from datetime import datetime

# GitHub API Configuration
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
GITHUB_API_BASE = "https://api.github.com"

# Agent State Definition
class AgentState(TypedDict):
    messages: Annotated[list, "The messages in the conversation"]
    next: str

# GitHub Tools
@tool
def search_github_repos(query: str, max_results: int = 5) -> str:
    """Search for GitHub repositories by keyword."""
    headers = {"Authorization": f"token {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}
    url = f"{GITHUB_API_BASE}/search/repositories"
    params = {"q": query, "sort": "stars", "per_page": max_results}
    
    try:
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()
        data = response.json()
        
        results = []
        for repo in data.get("items", [])[:max_results]:
            results.append(f"- {repo['full_name']}: {repo['description']} (⭐{repo['stargazers_count']})")
        
        return "\n".join(results) if results else "No repositories found."
    except Exception as e:
        return f"Error searching repositories: {str(e)}"

@tool
def get_repo_info(owner: str, repo: str) -> str:
    """Get detailed information about a specific GitHub repository."""
    headers = {"Authorization": f"token {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}"
    
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        data = response.json()
        
        info = f"""
Repository: {data['full_name']}
Description: {data.get('description', 'No description')}
Language: {data.get('language', 'N/A')}
Stars: {data['stargazers_count']}
Forks: {data['forks_count']}
Open Issues: {data['open_issues_count']}
Created: {data['created_at']}
Last Updated: {data['updated_at']}
License: {data.get('license', {}).get('name', 'No license')}
URL: {data['html_url']}
"""
        return info.strip()
    except Exception as e:
        return f"Error getting repository info: {str(e)}"

@tool
def search_code(query: str, repo: str = "", max_results: int = 5) -> str:
    """Search for code snippets on GitHub."""
    headers = {"Authorization": f"token {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}
    url = f"{GITHUB_API_BASE}/search/code"
    
    search_query = query
    if repo:
        search_query += f" repo:{repo}"
    
    params = {"q": search_query, "per_page": max_results}
    
    try:
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()
        data = response.json()
        
        results = []
        for item in data.get("items", [])[:max_results]:
            results.append(f"- {item['repository']['full_name']}/{item['path']}\n  URL: {item['html_url']}")
        
        return "\n".join(results) if results else "No code found."
    except Exception as e:
        return f"Error searching code: {str(e)}"

@tool
def get_repo_issues(owner: str, repo: str, state: str = "open", max_results: int = 5) -> str:
    """Get issues from a GitHub repository."""
    headers = {"Authorization": f"token {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/issues"
    params = {"state": state, "per_page": max_results}
    
    try:
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()
        data = response.json()
        
        results = []
        for issue in data[:max_results]:
            if "pull_request" not in issue:  # Skip PRs
                results.append(f"#{issue['number']}: {issue['title']}\n  State: {issue['state']} | Comments: {issue['comments']}\n  URL: {issue['html_url']}")
        
        return "\n".join(results) if results else f"No {state} issues found."
    except Exception as e:
        return f"Error getting issues: {str(e)}"

@tool
def get_file_content(owner: str, repo: str, path: str, branch: str = "main") -> str:
    """Get the content of a file from a GitHub repository."""
    headers = {"Authorization": f"token {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/contents/{path}"
    params = {"ref": branch}
    
    try:
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()
        data = response.json()
        
        if data.get("type") == "file":
            import base64
            content = base64.b64decode(data["content"]).decode("utf-8")
            return f"File: {path}\nSize: {data['size']} bytes\n\n{content[:2000]}{'...' if len(content) > 2000 else ''}"
        else:
            return f"Error: {path} is not a file"
    except Exception as e:
        return f"Error getting file content: {str(e)}"

# Initialize LLM with tools
llm = ChatAnthropic(model="claude-sonnet-4-5-20250929", temperature=0)
tools = [search_github_repos, get_repo_info, search_code, get_repo_issues, get_file_content]
llm_with_tools = llm.bind_tools(tools)

# Agent Node Functions
def agent_node(state: AgentState) -> AgentState:
    """The agent decides what action to take next."""
    messages = state["messages"]
    
    # Add system message if not present
    if not any(isinstance(msg, SystemMessage) for msg in messages):
        system_msg = SystemMessage(content="""You are a helpful GitHub coding assistant. You can:
- Search for repositories
- Get repository information
- Search for code snippets
- View repository issues
- Read file contents from repositories

Help developers find code, understand repositories, and solve coding problems.
When using tools, be specific and extract owner/repo names carefully from user queries.""")
        messages = [system_msg] + messages
    
    response = llm_with_tools.invoke(messages)
    return {"messages": messages + [response]}

def should_continue(state: AgentState) -> Literal["tools", "end"]:
    """Determine if we should use tools or end."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "end"

# Create the graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("agent", agent_node)
workflow.add_node("tools", ToolNode(tools))

# Add edges
workflow.set_entry_point("agent")
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        "end": END
    }
)
workflow.add_edge("tools", "agent")

# Compile the graph
app = workflow.compile()

# Main interaction function
def chat(user_input: str, conversation_history: list = None):
    """Chat with the GitHub agent."""
    if conversation_history is None:
        conversation_history = []
    
    conversation_history.append(HumanMessage(content=user_input))
    
    result = app.invoke({"messages": conversation_history})
    
    assistant_message = result["messages"][-1]
    conversation_history.append(assistant_message)
    
    return assistant_message.content, conversation_history

# Example usage
if __name__ == "__main__":
    print("GitHub MCP Agent Started!")
    print("Example queries:")
    print("- Search for Python web frameworks")
    print("- Get info about facebook/react")
    print("- Show me issues in microsoft/vscode")
    print("- Search for 'authentication' code in django/django")
    print("-" * 50)
    
    conversation = []
    
    # Example interaction
    queries = [
        "Search for popular Python machine learning repositories",
        "Get detailed information about huggingface/transformers"
    ]
    
    for query in queries:
        print(f"\n🧑 User: {query}")
        response, conversation = chat(query, conversation)
        print(f"🤖 Agent: {response}")