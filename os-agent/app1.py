#!/usr/bin/env python3
"""
LangGraph CLI Agent - Natural Language to OS Commands
Converts natural language instructions to OS commands and executes them safely.
"""

import os
import sys
import subprocess
import platform
from typing import Dict, Any, List, Optional, Union, TypedDict
from dataclasses import dataclass
from pathlib import Path
import json
import re
from enum import Enum

try:
    from langgraph.graph import StateGraph, END
    from langgraph.prebuilt import ToolExecutor
    import openai
    from langchain.tools import BaseTool
    from langchain.schema import AgentAction
except ImportError as e:
    print("Required packages not installed. Install with:")
    print("pip install langgraph langchain openai")
    sys.exit(1)


class CommandType(Enum):
    FILE_OPERATION = "file_operation"
    DIRECTORY_OPERATION = "directory_operation"
    SYSTEM_INFO = "system_info"
    PROCESS_MANAGEMENT = "process_management"
    NETWORK = "network"
    SEARCH = "search"
    UNKNOWN = "unknown"


class OSType(Enum):
    WINDOWS = "windows"
    LINUX = "linux"
    MACOS = "macos"


@dataclass
class CommandResult:
    success: bool
    output: str
    error: str
    command: str
    working_directory: str


class AgentState(TypedDict):
    user_input: str
    parsed_intent: Dict[str, Any]
    generated_command: str
    execution_result: Optional[CommandResult]
    current_directory: str
    target_directory: Optional[str]
    command_type: CommandType
    requires_confirmation: bool
    messages: List[Dict[str, str]]


class OSCommandGenerator:
    """Generates OS-specific commands from natural language."""
    
    def __init__(self):
        self.os_type = self._detect_os()
        self.dangerous_commands = {
            'rm -rf', 'del /q', 'format', 'fdisk', 'mkfs',
            'shutdown', 'reboot', 'halt', 'poweroff'
        }
    
    def _detect_os(self) -> OSType:
        system = platform.system().lower()
        if system == "windows":
            return OSType.WINDOWS
        elif system == "darwin":
            return OSType.MACOS
        else:
            return OSType.LINUX
    
    def parse_natural_language(self, user_input: str) -> Dict[str, Any]:
        """Parse natural language input to extract intent and parameters."""
        user_input = user_input.lower().strip()
        
        # Directory patterns
        directory_patterns = [
            r"in (?:the )?(?:directory )?['\"]?([^'\"]+)['\"]?",
            r"to (?:the )?(?:directory )?['\"]?([^'\"]+)['\"]?",
            r"inside ['\"]?([^'\"]+)['\"]?",
        ]
        
        target_directory = None
        for pattern in directory_patterns:
            match = re.search(pattern, user_input)
            if match:
                target_directory = match.group(1)
                break
        
        # Command type detection
        command_type = self._detect_command_type(user_input)
        
        # Extract file patterns
        file_patterns = re.findall(r'["\']([^"\']+)["\']', user_input)
        if not file_patterns:
            file_patterns = re.findall(r'(\w+\.\w+)', user_input)
        
        return {
            "intent": self._extract_intent(user_input),
            "target_directory": target_directory,
            "command_type": command_type,
            "file_patterns": file_patterns,
            "parameters": self._extract_parameters(user_input)
        }
    
    def _detect_command_type(self, user_input: str) -> CommandType:
        """Detect the type of command based on keywords."""
        if any(word in user_input for word in ['list', 'show', 'ls', 'dir']):
            return CommandType.DIRECTORY_OPERATION
        elif any(word in user_input for word in ['create', 'mkdir', 'make', 'new']):
            return CommandType.DIRECTORY_OPERATION
        elif any(word in user_input for word in ['copy', 'move', 'delete', 'remove', 'cp', 'mv', 'rm']):
            return CommandType.FILE_OPERATION
        elif any(word in user_input for word in ['find', 'search', 'locate']):
            return CommandType.SEARCH
        elif any(word in user_input for word in ['ps', 'kill', 'process', 'task']):
            return CommandType.PROCESS_MANAGEMENT
        elif any(word in user_input for word in ['ping', 'curl', 'wget', 'download']):
            return CommandType.NETWORK
        elif any(word in user_input for word in ['system', 'info', 'version', 'uname']):
            return CommandType.SYSTEM_INFO
        else:
            return CommandType.UNKNOWN
    
    def _extract_intent(self, user_input: str) -> str:
        """Extract the main intent from user input."""
        intent_mapping = {
            'list': ['list', 'show', 'display', 'ls', 'dir'],
            'create': ['create', 'make', 'mkdir', 'new', 'add'],
            'delete': ['delete', 'remove', 'rm', 'del'],
            'copy': ['copy', 'cp', 'duplicate'],
            'move': ['move', 'mv', 'rename'],
            'find': ['find', 'search', 'locate', 'grep'],
            'edit': ['edit', 'modify', 'change', 'update'],
            'view': ['view', 'cat', 'type', 'read', 'open'],
        }
        
        for intent, keywords in intent_mapping.items():
            if any(keyword in user_input for keyword in keywords):
                return intent
        
        return 'unknown'
    
    def _extract_parameters(self, user_input: str) -> Dict[str, Any]:
        """Extract additional parameters like flags, options, etc."""
        params = {}
        
        # Recursive flag
        if any(word in user_input for word in ['recursive', 'recursively', 'all subdirectories']):
            params['recursive'] = True
        
        # Hidden files
        if any(word in user_input for word in ['hidden', 'all files', 'including hidden']):
            params['show_hidden'] = True
        
        # Force flag
        if any(word in user_input for word in ['force', 'forcefully', 'without confirmation']):
            params['force'] = True
        
        # Size-related
        if 'size' in user_input:
            params['show_size'] = True
        
        return params
    
    def generate_command(self, parsed_intent: Dict[str, Any], current_dir: str) -> str:
        """Generate OS-specific command based on parsed intent."""
        intent = parsed_intent['intent']
        command_type = parsed_intent['command_type']
        target_dir = parsed_intent.get('target_directory', current_dir)
        params = parsed_intent.get('parameters', {})
        file_patterns = parsed_intent.get('file_patterns', [])
        
        if self.os_type == OSType.WINDOWS:
            return self._generate_windows_command(intent, command_type, target_dir, params, file_patterns)
        else:
            return self._generate_unix_command(intent, command_type, target_dir, params, file_patterns)
    
    def _generate_windows_command(self, intent: str, command_type: CommandType, 
                                target_dir: str, params: Dict, file_patterns: List) -> str:
        """Generate Windows-specific commands."""
        if command_type == CommandType.DIRECTORY_OPERATION:
            if intent == 'list':
                cmd = f'dir "{target_dir}"'
                if params.get('show_hidden'):
                    cmd += ' /a'
                if params.get('show_size'):
                    cmd += ' /-c'
                return cmd
            elif intent == 'create':
                if file_patterns:
                    return f'mkdir "{os.path.join(target_dir, file_patterns[0])}"'
                return f'mkdir "{target_dir}"'
        
        elif command_type == CommandType.FILE_OPERATION:
            if intent == 'copy' and len(file_patterns) >= 2:
                return f'copy "{file_patterns[0]}" "{file_patterns[1]}"'
            elif intent == 'delete' and file_patterns:
                cmd = f'del "{file_patterns[0]}"'
                if params.get('force'):
                    cmd += ' /f'
                return cmd
        
        elif command_type == CommandType.SEARCH:
            if file_patterns:
                return f'dir "{target_dir}" /s /b | findstr "{file_patterns[0]}"'
            return f'dir "{target_dir}" /s'
        
        return f'echo "Command not recognized for Windows"'
    
    def _generate_unix_command(self, intent: str, command_type: CommandType,
                             target_dir: str, params: Dict, file_patterns: List) -> str:
        """Generate Unix/Linux/macOS commands."""
        if command_type == CommandType.DIRECTORY_OPERATION:
            if intent == 'list':
                cmd = f'ls "{target_dir}"'
                if params.get('show_hidden'):
                    cmd += ' -la'
                elif params.get('show_size'):
                    cmd += ' -lh'
                else:
                    cmd += ' -l'
                return cmd
            elif intent == 'create':
                if file_patterns:
                    return f'mkdir -p "{os.path.join(target_dir, file_patterns[0])}"'
                return f'mkdir -p "{target_dir}"'
        
        elif command_type == CommandType.FILE_OPERATION:
            if intent == 'copy' and len(file_patterns) >= 2:
                cmd = f'cp "{file_patterns[0]}" "{file_patterns[1]}"'
                if params.get('recursive'):
                    cmd = f'cp -r "{file_patterns[0]}" "{file_patterns[1]}"'
                return cmd
            elif intent == 'move' and len(file_patterns) >= 2:
                return f'mv "{file_patterns[0]}" "{file_patterns[1]}"'
            elif intent == 'delete' and file_patterns:
                cmd = f'rm "{file_patterns[0]}"'
                if params.get('recursive'):
                    cmd += ' -r'
                if params.get('force'):
                    cmd += ' -f'
                return cmd
            elif intent == 'view' and file_patterns:
                return f'cat "{file_patterns[0]}"'
        
        elif command_type == CommandType.SEARCH:
            if file_patterns:
                return f'find "{target_dir}" -name "*{file_patterns[0]}*" -type f'
            return f'find "{target_dir}" -type f'
        
        elif command_type == CommandType.SYSTEM_INFO:
            return 'uname -a && whoami && pwd'
        
        elif command_type == CommandType.PROCESS_MANAGEMENT:
            if intent == 'list':
                return 'ps aux'
        
        return f'echo "Command not recognized for Unix systems"'
    
    def is_dangerous_command(self, command: str) -> bool:
        """Check if a command is potentially dangerous."""
        return any(dangerous in command.lower() for dangerous in self.dangerous_commands)


class CommandExecutor:
    """Safely executes OS commands with proper error handling."""
    
    def __init__(self):
        self.command_history = []
    
    def execute_command(self, command: str, working_directory: str) -> CommandResult:
        """Execute a command and return the result."""
        try:
            # Change to the target directory
            original_dir = os.getcwd()
            if working_directory and os.path.exists(working_directory):
                os.chdir(working_directory)
            
            # Execute the command
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=30  # 30-second timeout
            )
            
            # Store command in history
            self.command_history.append({
                'command': command,
                'directory': working_directory,
                'success': result.returncode == 0
            })
            
            return CommandResult(
                success=result.returncode == 0,
                output=result.stdout,
                error=result.stderr,
                command=command,
                working_directory=working_directory
            )
        
        except subprocess.TimeoutExpired:
            return CommandResult(
                success=False,
                output="",
                error="Command timed out after 30 seconds",
                command=command,
                working_directory=working_directory
            )
        except Exception as e:
            return CommandResult(
                success=False,
                output="",
                error=str(e),
                command=command,
                working_directory=working_directory
            )
        finally:
            # Restore original directory
            os.chdir(original_dir)


class LangGraphCLIAgent:
    """Main LangGraph agent for CLI operations."""
    
    def __init__(self):
        self.command_generator = OSCommandGenerator()
        self.command_executor = CommandExecutor()
        self.graph = self._create_graph()
    
    def _create_graph(self) -> StateGraph:
        """Create the LangGraph state graph."""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("parse_input", self.parse_input_node)
        workflow.add_node("generate_command", self.generate_command_node)
        workflow.add_node("confirm_command", self.confirm_command_node)
        workflow.add_node("execute_command", self.execute_command_node)
        workflow.add_node("format_output", self.format_output_node)
        
        # Add edges
        workflow.set_entry_point("parse_input")
        workflow.add_edge("parse_input", "generate_command")
        workflow.add_conditional_edges(
            "generate_command",
            self.should_confirm,
            {
                "confirm": "confirm_command",
                "execute": "execute_command"
            }
        )
        workflow.add_edge("confirm_command", "execute_command")
        workflow.add_edge("execute_command", "format_output")
        workflow.add_edge("format_output", END)
        
        return workflow.compile()
    
    def parse_input_node(self, state: AgentState) -> AgentState:
        """Parse the natural language input."""
        parsed_intent = self.command_generator.parse_natural_language(state["user_input"])
        
        # Determine target directory
        target_dir = parsed_intent.get("target_directory")
        if target_dir and not os.path.isabs(target_dir):
            target_dir = os.path.join(state["current_directory"], target_dir)
        
        state["parsed_intent"] = parsed_intent
        state["target_directory"] = target_dir
        state["command_type"] = parsed_intent["command_type"]
        
        return state
    
    def generate_command_node(self, state: AgentState) -> AgentState:
        """Generate the OS command."""
        working_dir = state["target_directory"] or state["current_directory"]
        command = self.command_generator.generate_command(
            state["parsed_intent"], 
            working_dir
        )
        
        state["generated_command"] = command
        state["requires_confirmation"] = self.command_generator.is_dangerous_command(command)
        
        return state
    
    def should_confirm(self, state: AgentState) -> str:
        """Decide whether to confirm the command."""
        return "confirm" if state["requires_confirmation"] else "execute"
    
    def confirm_command_node(self, state: AgentState) -> AgentState:
        """Ask for user confirmation for dangerous commands."""
        print(f"⚠️  WARNING: The following command may be dangerous:")
        print(f"Command: {state['generated_command']}")
        print(f"Working Directory: {state['target_directory'] or state['current_directory']}")
        
        while True:
            confirmation = input("Do you want to proceed? (y/N): ").lower().strip()
            if confirmation in ['y', 'yes']:
                break
            elif confirmation in ['n', 'no', '']:
                state["execution_result"] = CommandResult(
                    success=False,
                    output="",
                    error="Command cancelled by user",
                    command=state["generated_command"],
                    working_directory=state["target_directory"] or state["current_directory"]
                )
                return state
            else:
                print("Please enter 'y' for yes or 'n' for no.")
        
        return state
    
    def execute_command_node(self, state: AgentState) -> AgentState:
        """Execute the generated command."""
        if state.get("execution_result") is None:  # Only execute if not already cancelled
            working_dir = state["target_directory"] or state["current_directory"]
            result = self.command_executor.execute_command(
                state["generated_command"],
                working_dir
            )
            state["execution_result"] = result
        
        return state
    
    def format_output_node(self, state: AgentState) -> AgentState:
        """Format the final output."""
        result = state["execution_result"]
        
        if result.success:
            print(f"✅ Command executed successfully:")
            print(f"📁 Directory: {result.working_directory}")
            print(f"🔧 Command: {result.command}")
            if result.output.strip():
                print(f"📄 Output:\n{result.output}")
        else:
            print(f"❌ Command failed:")
            print(f"📁 Directory: {result.working_directory}")
            print(f"🔧 Command: {result.command}")
            if result.error.strip():
                print(f"🚨 Error:\n{result.error}")
        
        return state
    
    def run(self, user_input: str, current_directory: str = None) -> None:
        """Run the agent with user input."""
        if current_directory is None:
            current_directory = os.getcwd()
        
        initial_state = AgentState(
            user_input=user_input,
            parsed_intent={},
            generated_command="",
            execution_result=None,
            current_directory=current_directory,
            target_directory=None,
            command_type=CommandType.UNKNOWN,
            requires_confirmation=False,
            messages=[]
        )
        
        self.graph.invoke(initial_state)


def main():
    """Main CLI interface."""
    print("🤖 LangGraph CLI Agent - Natural Language to OS Commands")
    print("Type 'exit' to quit, 'help' for examples, or describe what you want to do.")
    print("-" * 60)
    
    agent = LangGraphCLIAgent()
    
    while True:
        try:
            user_input = input(f"\n💬 You ({os.path.basename(os.getcwd())}): ").strip()
            
            if user_input.lower() in ['exit', 'quit', 'q']:
                print("👋 Goodbye!")
                break
            elif user_input.lower() == 'help':
                print_help()
                continue
            elif not user_input:
                continue
            
            print(f"\n🔄 Processing: {user_input}")
            agent.run(user_input)
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}")


def print_help():
    """Print help examples."""
    examples = [
        "list files in current directory",
        "create a new folder called 'projects'",
        "copy file.txt to backup.txt",
        "find all python files in /home/user",
        "delete old_file.txt",
        "show system information",
        "list all processes",
        "create directory 'test' in /tmp",
    ]
    
    print("\n📚 Example commands you can try:")
    for i, example in enumerate(examples, 1):
        print(f"  {i}. {example}")
    print()


if __name__ == "__main__":
    main()