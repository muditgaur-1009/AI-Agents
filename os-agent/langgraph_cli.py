#!/usr/bin/env python3
"""
LangGraph-powered Natural Language → OS Commands CLI

This CLI uses a LangGraph workflow to:
- Parse natural language → intent
- (Optionally) confirm risky actions
- Execute via the existing OSAgent
- Summarize results

Usage:
  pip install langgraph
  python os-agent/langgraph_cli.py [--workspace PATH] [--unsafe] [--command "..." ]
"""

import sys
import os
import argparse
from pathlib import Path
from typing import TypedDict, Optional, Dict, Any

# Ensure local imports work whether run from repo root or os-agent/
CURRENT_DIR = Path(__file__).parent.resolve()
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from langgraph.graph import StateGraph, END

try:
    from app import OSAgent, CommandIntent
except Exception as e:
    raise RuntimeError("Failed to import OSAgent from os-agent/app.py. Ensure you run this script from the repository root or inside the os-agent directory.") from e


class OSCommandState(TypedDict, total=False):
    user_input: str
    intent: CommandIntent
    requires_confirmation: bool
    confirmed: bool
    result: Dict[str, Any]
    error: str


def build_workflow(agent: OSAgent) -> StateGraph:
    workflow = StateGraph(OSCommandState)

    def parse_intent_node(state: OSCommandState) -> OSCommandState:
        user_input = state.get("user_input", "").strip()
        if not user_input:
            state["error"] = "Empty input"
            return state

        intent = agent.parse_intent(user_input)
        state["intent"] = intent

        # If we are not confident in parsing, let execution handle help output
        # Mark potentially risky intents for confirmation when in safe mode
        risky_actions = {"delete_file", "move_file", "change_permissions"}
        requires_confirmation = agent.safe_mode and (intent.action in risky_actions)
        state["requires_confirmation"] = requires_confirmation
        return state

    def confirmation_node(state: OSCommandState) -> OSCommandState:
        if not state.get("requires_confirmation"):
            state["confirmed"] = True
            return state

        intent = state.get("intent")
        target = getattr(intent, "target", None) if intent else None
        prompt = f"This action may change or delete files. Proceed with '{intent.action}' on '{target}'? [y/N]: "
        try:
            answer = input(prompt).strip().lower()
            state["confirmed"] = answer in {"y", "yes"}
        except EOFError:
            state["confirmed"] = False
        return state

    def execute_node(state: OSCommandState) -> OSCommandState:
        if state.get("requires_confirmation") and not state.get("confirmed"):
            state["result"] = {
                "success": False,
                "error": "Operation cancelled by user",
                "output": "",
            }
            return state

        intent = state.get("intent")
        if not intent:
            state["result"] = {"success": False, "error": "No intent parsed", "output": ""}
            return state

        result = agent.execute_command(intent)
        state["result"] = result
        return state

    def summarize_node(state: OSCommandState) -> OSCommandState:
        # No-op here; printing is handled by CLI loop. Keep node for completeness/future logging.
        return state

    workflow.add_node("parse", parse_intent_node)
    workflow.add_node("confirm", confirmation_node)
    workflow.add_node("execute", execute_node)
    workflow.add_node("summarize", summarize_node)

    workflow.set_entry_point("parse")
    workflow.add_edge("parse", "confirm")
    workflow.add_edge("confirm", "execute")
    workflow.add_edge("execute", "summarize")
    workflow.add_edge("summarize", END)

    return workflow


def print_banner():
    banner = """
╔══════════════════════════════════════════════════════════════╗
║           🤖 LangGraph OS Agent (Natural Language CLI)        ║
║                                                              ║
║  Type 'help' to see available commands.                      ║
║  Type 'quit' or press Ctrl+C to exit.                        ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(banner)


def main():
    parser = argparse.ArgumentParser(description="LangGraph-powered Natural Language OS Agent")
    parser.add_argument('--workspace', '-w', default=None, help='Set workspace directory (default: current directory)')
    parser.add_argument('--unsafe', action='store_true', help='Disable safe mode (allows dangerous operations)')
    parser.add_argument('--command', '-c', help='Execute a single command and exit')
    args = parser.parse_args()

    agent = OSAgent(safe_mode=not args.unsafe, workspace=args.workspace)
    app = build_workflow(agent).compile()

    if args.command:
        state: OSCommandState = {"user_input": args.command}
        result_state = app.invoke(state)
        result = result_state.get("result", {"success": False, "error": "No result"})
        if result.get("success"):
            print(result.get("output", ""))
            sys.exit(0)
        else:
            print(f"Error: {result.get('error','Unknown error')}", file=sys.stderr)
            sys.exit(1)

    # Interactive mode
    print_banner()
    try:
        while True:
            user_input = input(f"\n🤖 [{os.path.basename(os.getcwd())}]> ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"quit", "exit", "q", "bye"}:
                print("👋 Goodbye!")
                break

            print(f"🔄 Processing: {user_input}")
            state: OSCommandState = {"user_input": user_input}
            result_state = app.invoke(state)
            result = result_state.get("result", {"success": False, "error": "No result"})

            if result.get("success"):
                print(f"✅ {result.get('output','')}")
                data = result.get("data") or {}
                if isinstance(data, dict):
                    if "files" in data and isinstance(data["files"], list):
                        print(f"📊 Found {len(data['files'])} items")
                    elif "bytes_written" in data:
                        print(f"📝 Wrote {data['bytes_written']} bytes")
            else:
                print(f"❌ Error: {result.get('error','Unknown error')}")

    except (KeyboardInterrupt, EOFError):
        print("\n👋 Goodbye!")


if __name__ == "__main__":
    main()


