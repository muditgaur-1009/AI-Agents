import operator
import asyncio
import json
from typing import TypedDict, Annotated, List, Dict, Any, Optional

from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_ollama import OllamaLLM   # Change to langchain_openai import if needed

# ---------------- State Definition ---------------- #
class SystemDesignState(TypedDict):
    messages: Annotated[List[Any], operator.add]
    requirements_document: Optional[str]
    analysis_phase: str
    design_decisions: Dict[str, Any]
    questions_to_ask: List[str]
    pending_clarifications: List[Dict[str, str]]
    components: Dict[str, Any]
    tech_stack: Dict[str, Any]
    architecture_decisions: List[Dict[str, Any]]
    current_step: int
    needs_clarification: bool
    user_responses: Dict[str, str]

# ---------------- Prompt ---------------- #
SYSTEM_DESIGN_PROMPT = """
# Expert System Design Engineer - Chain of Thought Prompt
You are a very experienced software/system architect.
You analyse requirements, ask clarifying questions when needed,
and produce scalable, maintainable, resilient, and secure designs.

When you need clarification, reply with:
CLARIFICATION_NEEDED
<question list>
"""

# ---------------- Agent Class ---------------- #
class SystemDesignAgent:
    def __init__(self, model_name: str = "llama3.1:8b"):
        # Swap to ChatOpenAI if you want to use OpenAI
        self.llm = OllamaLLM(model=model_name, temperature=0.1)
        self.memory = MemorySaver()
        self.graph = self._create_graph()

    def _create_graph(self) -> StateGraph:
        workflow = StateGraph(SystemDesignState)

        workflow.add_node("analyze_requirements", self._analyze_requirements)
        workflow.add_node("ask_questions", self._ask_questions)
        workflow.add_node("wait_for_user", self._wait_for_user)
        workflow.add_node("domain_modeling", self._domain_modeling)
        workflow.add_node("architecture_design", self._architecture_design)
        workflow.add_node("tech_stack_selection", self._tech_stack_selection)
        workflow.add_node("detailed_design", self._detailed_design)
        workflow.add_node("implementation_strategy", self._implementation_strategy)
        workflow.add_node("generate_documentation", self._generate_documentation)

        workflow.add_edge(START, "analyze_requirements")
        workflow.add_conditional_edges("analyze_requirements", self._should_ask_questions,
                                       {"ask_questions": "ask_questions", "continue": "domain_modeling"})
        workflow.add_edge("ask_questions", "wait_for_user")
        workflow.add_conditional_edges("wait_for_user", self._determine_next_step, {
            1: "domain_modeling", 2: "architecture_design", 
            3: "tech_stack_selection", 4: "detailed_design"
        })
        workflow.add_conditional_edges("domain_modeling", self._should_ask_questions,
                                       {"ask_questions": "ask_questions", "continue": "architecture_design"})
        workflow.add_conditional_edges("architecture_design", self._should_ask_questions,
                                       {"ask_questions": "ask_questions", "continue": "tech_stack_selection"})
        workflow.add_conditional_edges("tech_stack_selection", self._should_ask_questions,
                                       {"ask_questions": "ask_questions", "continue": "detailed_design"})
        workflow.add_conditional_edges("detailed_design", self._should_ask_questions,
                                       {"ask_questions": "ask_questions", "continue": "implementation_strategy"})
        workflow.add_edge("implementation_strategy", "generate_documentation")
        workflow.add_edge("generate_documentation", END)

        return workflow.compile(checkpointer=self.memory, interrupt_before=["wait_for_user"])

    # ---------- Helpers ---------- #
    def _ensure_ai_message(self, response):
        if isinstance(response, str):
            return AIMessage(content=response)
        return response

    def _should_ask_questions(self, state: SystemDesignState) -> str:
        return "ask_questions" if state.get("needs_clarification", False) else "continue"

    def _determine_next_step(self, state: SystemDesignState) -> str:
        mapping = {1: "domain_modeling", 2: "architecture_design", 
                   3: "tech_stack_selection", 4: "detailed_design",
                   5: "implementation_strategy"}
        return mapping.get(state.get("current_step", 1), "domain_modeling")

    def _extract_questions(self, content: str) -> List[str]:
        lines = content.split("\n")
        questions = []
        capture = False
        for line in lines:
            if "CLARIFICATION_NEEDED" in line:
                capture = True
                continue
            if capture and line.strip().endswith("?"):
                questions.append(line.strip())
        return questions

    def _process_analysis_response(self, content: str) -> Dict[str, Any]:
        return {"analysis": content, "timestamp": "now"}

    def _process_domain_response(self, content: str) -> Dict[str, Any]:
        return {"domain_model": content, "timestamp": "now"}

    def _process_architecture_response(self, content: str) -> List[Dict[str, Any]]:
        return [{"architecture": content, "timestamp": "now"}]

    def _process_tech_stack_response(self, content: str) -> Dict[str, Any]:
        return {"tech_stack": content, "timestamp": "now"}

    # ---------- Steps ---------- #
    async def _analyze_requirements(self, state: SystemDesignState) -> SystemDesignState:
        print("🔍 Analyzing Requirements...")
        messages = [
            SystemMessage(content=SYSTEM_DESIGN_PROMPT),
            HumanMessage(content=f"Requirements:\n{state.get('requirements_document', '')}")
        ]
        response = self._ensure_ai_message(await self.llm.ainvoke(messages))
        if "CLARIFICATION_NEEDED" in response.content:
            return {**state, "messages": state["messages"] + [response],
                    "analysis_phase": "requirements_analysis",
                    "questions_to_ask": self._extract_questions(response.content),
                    "needs_clarification": True, "current_step": 1}
        return {**state, "messages": state["messages"] + [response],
                "analysis_phase": "requirements_complete",
                "design_decisions": self._process_analysis_response(response.content),
                "needs_clarification": False, "current_step": 2}

    async def _domain_modeling(self, state: SystemDesignState) -> SystemDesignState:
        print("🏗️ Domain Modeling...")
        response = self._ensure_ai_message(await self.llm.ainvoke([
            SystemMessage(content=SYSTEM_DESIGN_PROMPT),
            HumanMessage(content="Create domain model from previous decisions.")
        ]))
        if "CLARIFICATION_NEEDED" in response.content:
            return {**state, "messages": state["messages"] + [response],
                    "questions_to_ask": self._extract_questions(response.content),
                    "needs_clarification": True, "current_step": 2}
        return {**state, "messages": state["messages"] + [response],
                "components": self._process_domain_response(response.content),
                "needs_clarification": False, "current_step": 3}

    async def _architecture_design(self, state: SystemDesignState) -> SystemDesignState:
        print("🏛️ Architecture Design...")
        response = self._ensure_ai_message(await self.llm.ainvoke([
            SystemMessage(content=SYSTEM_DESIGN_PROMPT),
            HumanMessage(content="High-level architecture design...")
        ]))
        if "CLARIFICATION_NEEDED" in response.content:
            return {**state, "messages": state["messages"] + [response],
                    "questions_to_ask": self._extract_questions(response.content),
                    "needs_clarification": True, "current_step": 3}
        return {**state, "messages": state["messages"] + [response],
                "architecture_decisions": self._process_architecture_response(response.content),
                "needs_clarification": False, "current_step": 4}

    async def _tech_stack_selection(self, state: SystemDesignState) -> SystemDesignState:
        print("⚡ Tech Stack Selection...")
        response = self._ensure_ai_message(await self.llm.ainvoke([
            SystemMessage(content=SYSTEM_DESIGN_PROMPT),
            HumanMessage(content="Select technology stack...")
        ]))
        if "CLARIFICATION_NEEDED" in response.content:
            return {**state, "messages": state["messages"] + [response],
                    "questions_to_ask": self._extract_questions(response.content),
                    "needs_clarification": True, "current_step": 4}
        return {**state, "messages": state["messages"] + [response],
                "tech_stack": self._process_tech_stack_response(response.content),
                "needs_clarification": False, "current_step": 5}

    async def _detailed_design(self, state: SystemDesignState) -> SystemDesignState:
        print("🔧 Detailed Design...")
        response = self._ensure_ai_message(await self.llm.ainvoke([
            SystemMessage(content=SYSTEM_DESIGN_PROMPT),
            HumanMessage(content="Create detailed design...")
        ]))
        if "CLARIFICATION_NEEDED" in response.content:
            return {**state, "messages": state["messages"] + [response],
                    "questions_to_ask": self._extract_questions(response.content),
                    "needs_clarification": True, "current_step": 5}
        return {**state, "messages": state["messages"] + [response],
                "needs_clarification": False, "current_step": 6}

    async def _implementation_strategy(self, state: SystemDesignState) -> SystemDesignState:
        print("🚀 Implementation Strategy...")
        response = self._ensure_ai_message(await self.llm.ainvoke([
            SystemMessage(content=SYSTEM_DESIGN_PROMPT),
            HumanMessage(content="Implementation strategy...")
        ]))
        return {**state, "messages": state["messages"] + [response], "current_step": 7}

    async def _generate_documentation(self, state: SystemDesignState) -> SystemDesignState:
        print("📚 Generating Documentation...")
        response = self._ensure_ai_message(await self.llm.ainvoke([
            SystemMessage(content=SYSTEM_DESIGN_PROMPT),
            HumanMessage(content="Generate final design documentation...")
        ]))
        return {**state, "messages": state["messages"] + [response], "current_step": 8}

    async def _ask_questions(self, state: SystemDesignState) -> SystemDesignState:
        questions = state.get("questions_to_ask", [])
        msg = AIMessage(content="I need clarification:\n" +
                                  "\n".join([f"{i+1}. {q}" for i, q in enumerate(questions)]))
        return {**state, "messages": state["messages"] + [msg],
                "pending_clarifications": [{"question": q, "answer": ""} for q in questions]}

    async def _wait_for_user(self, state: SystemDesignState) -> SystemDesignState:
        return state

    # ---------- Session Control ---------- #
    async def run_design_session(self, requirements: str, thread_id: str = "default"):
        init_state = {
            "messages": [],
            "requirements_document": requirements,
            "analysis_phase": "starting",
            "design_decisions": {},
            "questions_to_ask": [],
            "pending_clarifications": [],
            "components": {},
            "tech_stack": {},
            "architecture_decisions": [],
            "current_step": 1,
            "needs_clarification": False,
            "user_responses": {}
        }
        config = {"configurable": {"thread_id": thread_id}}

        async for event in self.graph.astream(init_state, config):
            for node_name, node_state in event.items():
                if node_name != "__end__":
                    print(f"✅ Completed: {node_name}")
                    if node_name == "ask_questions":
                        return {"status": "awaiting_input", "thread_id": thread_id,
                                "questions": node_state.get("questions_to_ask", []),
                                "current_step": node_state.get("current_step", 1)}

        final_state = self.graph.get_state(config)
        return {"status": "complete",
                "final_design": final_state.values.get("messages", [])[-1].content,
                "thread_id": thread_id}

    async def continue_with_answers(self, thread_id: str, user_answers: Dict[str, str]):
        config = {"configurable": {"thread_id": thread_id}}
        current_state = self.graph.get_state(config)
        if not current_state:
            return {"status": "error", "error": "No active session"}

        updated_state = {
            **current_state.values,
            "user_responses": {**current_state.values.get("user_responses", {}), **user_answers},
            "needs_clarification": False
        }

        async for event in self.graph.astream(updated_state, config):
            for node_name, node_state in event.items():
                if node_name != "__end__":
                    print(f"✅ Completed: {node_name}")
                    if node_name == "ask_questions":
                        return {"status": "awaiting_input", "thread_id": thread_id,
                                "questions": node_state.get("questions_to_ask", []),
                                "current_step": node_state.get("current_step", 1)}

        final_state = self.graph.get_state(config)
        return {"status": "complete",
                "final_design": final_state.values.get("messages", [])[-1].content,
                "thread_id": thread_id}

# ----------- Interactive CLI for user proposal ----------- #
async def interactive_system_design():
    print("💡 Describe the system you want to design:")
    user_input = input("> ")

    agent = SystemDesignAgent()
    result = await agent.run_design_session(user_input, thread_id="user_session")

    while result["status"] == "awaiting_input":
        print("\n🤖 The agent has some questions:")
        answers = {}
        for q in result["questions"]:
            ans = input(f"{q}\n> ")
            answers[q] = ans
        result = await agent.continue_with_answers(result["thread_id"], answers)

    if result["status"] == "complete":
        print("\n📄 Final System Design:\n")
        print(result["final_design"])
    else:
        print("❌ Error:", result["error"])

if __name__ == "__main__":
    asyncio.run(interactive_system_design())
