from typing import Dict, List, Optional, TypedDict, Annotated
import json
from datetime import datetime
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI  # or your preferred LLM

# Define the state structure
class CallbackState(TypedDict):
    messages: Annotated[list, add_messages]
    caller_name: Optional[str]
    caller_phone: Optional[str]
    reason_for_call: Optional[str]
    category: Optional[str]
    resolved: bool
    needs_callback: bool
    collected_info: Dict
    current_step: str

class CallbackAssistant:
    def __init__(self, llm=None):
        self.llm = llm or ChatOpenAI(model="gpt-3.5-turbo", temperature=0.1)
        
        # Preset answers for common inquiries
        self.preset_answers = {
            "business_hours": {
                "answer": "Our business hours are Monday-Friday 9 AM to 6 PM, and Saturday 10 AM to 4 PM. We're closed on Sundays.",
                "category": "general_info"
            },
            "location": {
                "answer": "We're located at 123 Main Street, Downtown. Free parking is available in our lot behind the building.",
                "category": "general_info"
            },
            "pricing": {
                "answer": "Our basic service starts at $99. Premium packages range from $199-$499. Would you like detailed pricing information sent to your email?",
                "category": "pricing"
            },
            "appointment_booking": {
                "answer": "I can help you schedule an appointment. Our next available slots are tomorrow at 2 PM or Thursday at 10 AM. Which works better for you?",
                "category": "scheduling"
            },
            "technical_support": {
                "answer": "For technical issues, I'll need to collect some details and have our tech team call you back within 2 hours.",
                "category": "support"
            },
            "billing_inquiry": {
                "answer": "For billing questions, I'll need to verify your account details and have our billing specialist return your call.",
                "category": "billing"
            }
        }
        
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(CallbackState)
        
        # Add nodes
        workflow.add_node("greet_caller", self.greet_caller)
        workflow.add_node("collect_basic_info", self.collect_basic_info)
        workflow.add_node("understand_reason", self.understand_reason)
        workflow.add_node("categorize_request", self.categorize_request)
        workflow.add_node("check_preset_answers", self.check_preset_answers)
        workflow.add_node("provide_answer", self.provide_answer)
        workflow.add_node("collect_detailed_info", self.collect_detailed_info)
        workflow.add_node("schedule_callback", self.schedule_callback)
        workflow.add_node("end_call", self.end_call)
        
        # Define the flow
        workflow.set_entry_point("greet_caller")
        
        workflow.add_edge("greet_caller", "collect_basic_info")
        workflow.add_edge("collect_basic_info", "understand_reason")
        workflow.add_edge("understand_reason", "categorize_request")
        workflow.add_edge("categorize_request", "check_preset_answers")
        
        # Conditional edges based on whether we have preset answers
        workflow.add_conditional_edges(
            "check_preset_answers",
            self._decide_next_step,
            {
                "provide_answer": "provide_answer",
                "collect_info": "collect_detailed_info"
            }
        )
        
        workflow.add_edge("provide_answer", "end_call")
        workflow.add_edge("collect_detailed_info", "schedule_callback")
        workflow.add_edge("schedule_callback", "end_call")
        workflow.add_edge("end_call", END)
        
        return workflow.compile()
    
    def greet_caller(self, state: CallbackState) -> CallbackState:
        """Initial greeting and introduction"""
        greeting_prompt = ChatPromptTemplate.from_template(
            "You are a friendly callback assistant. Greet the caller warmly and introduce yourself. "
            "Let them know you're here to help with their inquiry. Keep it brief and professional."
        )
        
        messages = [SystemMessage(content=greeting_prompt.format())]
        response = self.llm.invoke(messages)
        
        return {
            **state,
            "messages": [AIMessage(content=response.content)],
            "current_step": "greeting"
        }
    
    def collect_basic_info(self, state: CallbackState) -> CallbackState:
        """Collect caller's basic information"""
        info_prompt = ChatPromptTemplate.from_template(
            "Ask for the caller's name and confirm their phone number for the callback. "
            "Be polite and explain why you need this information. "
            "Keep the request simple and straightforward."
        )
        
        messages = [SystemMessage(content=info_prompt.format())]
        response = self.llm.invoke(messages)
        
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=response.content)],
            "current_step": "collecting_info"
        }
    
    def understand_reason(self, state: CallbackState) -> CallbackState:
        """Ask about the reason for their call"""
        reason_prompt = ChatPromptTemplate.from_template(
            "Now ask the caller about the reason for their call. "
            "Be open-ended to let them explain their needs fully. "
            "Ask something like 'What can I help you with today?' or 'What's the reason for your call?'"
        )
        
        messages = [SystemMessage(content=reason_prompt.format())]
        response = self.llm.invoke(messages)
        
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=response.content)],
            "current_step": "understanding_reason"
        }
    
    def categorize_request(self, state: CallbackState) -> CallbackState:
        """Categorize the caller's request based on their reason"""
        # Get the last human message (caller's reason)
        last_human_msg = None
        for msg in reversed(state["messages"]):
            if isinstance(msg, HumanMessage):
                last_human_msg = msg.content
                break
        
        if last_human_msg:
            category_prompt = ChatPromptTemplate.from_template(
                "Based on this caller's request: '{reason}', "
                "categorize it into one of these categories: "
                "business_hours, location, pricing, appointment_booking, technical_support, billing_inquiry, or other. "
                "Respond with just the category name."
            )
            
            messages = [SystemMessage(content=category_prompt.format(reason=last_human_msg))]
            response = self.llm.invoke(messages)
            category = response.content.strip().lower()
            
            return {
                **state,
                "reason_for_call": last_human_msg,
                "category": category,
                "current_step": "categorized"
            }
        
        return {
            **state,
            "category": "other",
            "current_step": "categorized"
        }
    
    def check_preset_answers(self, state: CallbackState) -> CallbackState:
        """Check if we have a preset answer for this category"""
        category = state.get("category", "other")
        
        if category in self.preset_answers:
            return {
                **state,
                "resolved": True,
                "current_step": "has_preset_answer"
            }
        else:
            return {
                **state,
                "resolved": False,
                "needs_callback": True,
                "current_step": "needs_more_info"
            }
    
    def provide_answer(self, state: CallbackState) -> CallbackState:
        """Provide the preset answer"""
        category = state.get("category", "")
        preset_info = self.preset_answers.get(category, {})
        answer = preset_info.get("answer", "I apologize, but I don't have that information readily available.")
        
        response_prompt = ChatPromptTemplate.from_template(
            "Provide this answer to the caller: '{answer}' "
            "Then ask if there's anything else you can help them with today. "
            "Be friendly and helpful."
        )
        
        messages = [SystemMessage(content=response_prompt.format(answer=answer))]
        response = self.llm.invoke(messages)
        
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=response.content)],
            "resolved": True,
            "current_step": "answer_provided"
        }
    
    def collect_detailed_info(self, state: CallbackState) -> CallbackState:
        """Collect detailed information for callback"""
        info_prompt = ChatPromptTemplate.from_template(
            "Let the caller know that you'll need to collect some additional details "
            "so the right person can call them back with the best assistance. "
            "Ask for specific details about their request, any relevant account numbers, "
            "preferred callback time, and any other pertinent information. "
            "Be thorough but not overwhelming."
        )
        
        messages = [SystemMessage(content=info_prompt.format())]
        response = self.llm.invoke(messages)
        
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=response.content)],
            "current_step": "collecting_detailed_info"
        }
    
    def schedule_callback(self, state: CallbackState) -> CallbackState:
        """Schedule the callback"""
        callback_prompt = ChatPromptTemplate.from_template(
            "Thank the caller for providing the information. "
            "Let them know that the appropriate specialist will call them back "
            "within [appropriate timeframe based on the request type]. "
            "Confirm their phone number one more time and provide a reference number "
            "for their request. Be reassuring and professional."
        )
        
        # Generate a simple reference number
        ref_number = f"CB{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        messages = [SystemMessage(content=callback_prompt.format())]
        response = self.llm.invoke(messages)
        
        # Add reference number to the response
        enhanced_response = f"{response.content}\n\nYour reference number is: {ref_number}"
        
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=enhanced_response)],
            "collected_info": {
                **state.get("collected_info", {}),
                "reference_number": ref_number,
                "callback_scheduled": True,
                "timestamp": datetime.now().isoformat()
            },
            "current_step": "callback_scheduled"
        }
    
    def end_call(self, state: CallbackState) -> CallbackState:
        """End the call professionally"""
        end_prompt = ChatPromptTemplate.from_template(
            "End the call on a positive note. Thank the caller, "
            "summarize what will happen next (if anything), "
            "and invite them to call back if they have other questions. "
            "Keep it brief and professional."
        )
        
        messages = [SystemMessage(content=end_prompt.format())]
        response = self.llm.invoke(messages)
        
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=response.content)],
            "current_step": "call_ended"
        }
    
    def _decide_next_step(self, state: CallbackState) -> str:
        """Decide whether to provide answer or collect more info"""
        if state.get("resolved", False):
            return "provide_answer"
        else:
            return "collect_info"
    
    def process_call(self, initial_message: str = None) -> Dict:
        """Process a complete call interaction"""
        initial_state = {
            "messages": [HumanMessage(content=initial_message)] if initial_message else [],
            "caller_name": None,
            "caller_phone": None,
            "reason_for_call": None,
            "category": None,
            "resolved": False,
            "needs_callback": False,
            "collected_info": {},
            "current_step": "start"
        }
        
        final_state = self.graph.invoke(initial_state)
        return final_state
    
    def get_call_summary(self, state: CallbackState) -> Dict:
        """Generate a summary of the call for record keeping"""
        return {
            "caller_name": state.get("caller_name"),
            "caller_phone": state.get("caller_phone"),
            "reason_for_call": state.get("reason_for_call"),
            "category": state.get("category"),
            "resolved": state.get("resolved", False),
            "needs_callback": state.get("needs_callback", False),
            "reference_number": state.get("collected_info", {}).get("reference_number"),
            "timestamp": datetime.now().isoformat(),
            "conversation_length": len(state.get("messages", [])),
            "final_step": state.get("current_step")
        }

# Example usage
if __name__ == "__main__":
    # Initialize the callback assistant
    assistant = CallbackAssistant()
    
    # Example 1: Simple inquiry that can be resolved
    print("=== Example 1: Business Hours Inquiry ===")
    result1 = assistant.process_call("Hi, I wanted to know what your business hours are?")
    
    for message in result1["messages"]:
        if isinstance(message, AIMessage):
            print(f"Assistant: {message.content}")
        elif isinstance(message, HumanMessage):
            print(f"Caller: {message.content}")
    
    summary1 = assistant.get_call_summary(result1)
    print(f"\nCall Summary: {json.dumps(summary1, indent=2)}")
    
    print("\n" + "="*50 + "\n")
    
    # Example 2: Complex inquiry requiring callback
    print("=== Example 2: Technical Support Request ===")
    result2 = assistant.process_call("I'm having issues with my account login and need technical help")
    
    for message in result2["messages"]:
        if isinstance(message, AIMessage):
            print(f"Assistant: {message.content}")
        elif isinstance(message, HumanMessage):
            print(f"Caller: {message.content}")
    
    summary2 = assistant.get_call_summary(result2)
    print(f"\nCall Summary: {json.dumps(summary2, indent=2)}")