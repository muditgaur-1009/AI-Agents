from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Optional


# Step 1: Define the state
class HumanLoopState(TypedDict):
    query: str
    ai_response: Optional[str]
    human_approved: Optional[bool]
    final_response: Optional[str]


# Step 2: AI suggestion node (simulate LLM output)
def ai_suggestion_node(state: HumanLoopState) -> HumanLoopState:
    query = state["query"]
    # Simulate AI response
    ai_response = f"AI Suggestion: Based on your query '{query}', you should consider diversifying your investments."
    print(f"\n[AI Node] Generated Response: {ai_response}")
    state["ai_response"] = ai_response
    return state


# Step 3: Human-in-the-loop node
def human_feedback_node(state: HumanLoopState) -> HumanLoopState:
    print(f"\n[Human Review] The AI responded: \n'{state['ai_response']}'")
    decision = input("Do you approve this response? (yes/no): ").strip().lower()

    if decision == 'yes':
        state["human_approved"] = True
        state["final_response"] = state["ai_response"]
    else:
        modified_response = input("Please provide your modified response: ")
        state["human_approved"] = False
        state["final_response"] = f"Modified by human: {modified_response}"

    return state


# Step 4: Build LangGraph flow
builder = StateGraph(HumanLoopState)

builder.add_node("ai_suggestion", ai_suggestion_node)
builder.add_node("human_feedback", human_feedback_node)

builder.set_entry_point("ai_suggestion")
builder.add_edge("ai_suggestion", "human_feedback")
builder.add_edge("human_feedback", END)

graph = builder.compile()


# Step 5: Run the graph
if __name__ == "__main__":
    print("==== Human-in-the-loop Agent ====")
    user_query = input("Enter your query: ")
    
    input_state = {
        "query": user_query,
        "ai_response": None,
        "human_approved": None,
        "final_response": None,
    }

    result = graph.invoke(input_state)

    print("\n✅ Final Output:")
    print(result["final_response"])
    print("\nApproval Status:", "Approved by Human" if result["human_approved"] else "Modified by Human")
