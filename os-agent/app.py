#!/usr/bin/env python3
"""
Natural Language CLI OS Agent
A powerful command-line agent that understands natural language and executes OS operations
"""

import os
import sys
import json
import shutil
import subprocess
import platform
import glob
import stat
import time
import socket
import threading
import signal
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import re
import argparse
from dataclasses import dataclass
import tempfile

# For more advanced NLP (optional - install with: pip install nltk spacy)
try:
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.corpus import stopwords
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

@dataclass
class CommandIntent:
    action: str
    target: Optional[str] = None
    source: Optional[str] = None
    options: Dict[str, Any] = None
    confidence: float = 0.0

class OSAgent:
    """Natural Language OS Agent with full OS module integration"""
    
    def __init__(self, safe_mode: bool = True, workspace: str = None):
        self.safe_mode = safe_mode
        self.workspace = Path(workspace) if workspace else Path.cwd()
        self.command_history = []
        self.session_start = datetime.now()
        
        # Initialize NLP components if available
        self.stopwords = set()
        if NLTK_AVAILABLE:
            try:
                self.stopwords = set(stopwords.words('english'))
            except:
                pass
        
        # Command patterns for intent recognition
        self.intent_patterns = self._load_intent_patterns()
        
        # OS module functionality mapping
        self.os_functions = self._map_os_functions()
        
        print(f"🤖 OS Agent initialized")
        print(f"📂 Workspace: {self.workspace}")
        print(f"🔒 Safe mode: {'ON' if self.safe_mode else 'OFF'}")
        print(f"💻 Platform: {platform.system()} {platform.release()}")
    
    def _load_intent_patterns(self) -> Dict[str, List[str]]:
        """Load natural language patterns for command intent recognition"""
        return {
            # File operations
            'create_file': [
                r'create\s+(a\s+)?file\s+(.+)',
                r'make\s+(a\s+)?file\s+(.+)', 
                r'new\s+file\s+(.+)',
                r'touch\s+(.+)'
            ],
            'create_directory': [
                r'create\s+(a\s+)?(?:directory|folder|dir)\s+(.+)',
                r'make\s+(a\s+)?(?:directory|folder|dir)\s+(.+)',
                r'mkdir\s+(.+)',
                r'new\s+(?:directory|folder)\s+(.+)'
            ],
            'list_files': [
                r'list\s+(?:files?|contents?)',
                r'show\s+(?:files?|contents?|directory)',
                r'ls\s*(.+)?',
                r'dir\s*(.+)?',
                r'what.*(?:files?|here)',
                r'show\s+me\s+(?:files?|contents?)'
            ],
            'copy_file': [
                r'copy\s+(.+?)\s+(?:to\s+)?(.+)',
                r'cp\s+(.+?)\s+(.+)',
                r'duplicate\s+(.+?)\s+(?:as\s+|to\s+)?(.+)'
            ],
            'move_file': [
                r'move\s+(.+?)\s+(?:to\s+)?(.+)',
                r'mv\s+(.+?)\s+(.+)',
                r'rename\s+(.+?)\s+(?:to\s+)?(.+)'
            ],
            'delete_file': [
                r'delete\s+(?:file\s+)?(.+)',
                r'remove\s+(?:file\s+)?(.+)',
                r'rm\s+(.+)',
                r'del\s+(.+)'
            ],
            'find_files': [
                r'find\s+(?:files?\s+)?(.+)',
                r'search\s+(?:for\s+)?(.+)',
                r'locate\s+(.+)',
                r'where\s+is\s+(.+)'
            ],
            'file_info': [
                r'(?:info|details|properties|stat)\s+(?:of\s+|about\s+|for\s+)?(.+)',
                r'what.*(?:size|permissions|info).*(.+)',
                r'ls\s+-l\s+(.+)',
                r'file\s+info\s+(.+)'
            ],
            
            # System operations
            'system_info': [
                r'system\s+(?:info|information|details)',
                r'os\s+(?:info|information|details)',
                r'platform\s+(?:info|information)',
                r'uname',
                r'what\s+(?:system|os|platform)',
                r'system\s+status'
            ],
            'process_list': [
                r'list\s+processes',
                r'show\s+processes',
                r'ps\s*(.+)?',
                r'running\s+processes',
                r'what.*running'
            ],
            'kill_process': [
                r'kill\s+(?:process\s+)?(.+)',
                r'stop\s+(?:process\s+)?(.+)',
                r'terminate\s+(.+)'
            ],
            'environment_vars': [
                r'(?:show|list|get)\s+(?:env|environment|variables)',
                r'env\s*(.+)?',
                r'what.*environment',
                r'environment\s+variables'
            ],
            'disk_usage': [
                r'disk\s+(?:usage|space|info)',
                r'df\s*(.+)?',
                r'how\s+much\s+(?:space|disk)',
                r'storage\s+(?:usage|info)',
                r'free\s+space'
            ],
            'current_directory': [
                r'(?:current|present|working)\s+directory',
                r'where\s+am\s+i',
                r'pwd',
                r'current\s+(?:location|path)',
                r'what.*directory'
            ],
            'change_directory': [
                r'(?:change|go)\s+(?:to\s+)?(?:directory\s+)?(.+)',
                r'cd\s+(.+)',
                r'navigate\s+to\s+(.+)',
                r'move\s+to\s+(?:directory\s+)?(.+)'
            ],
            
            # Network operations
            'network_info': [
                r'network\s+(?:info|information|status)',
                r'ip\s+(?:address|info)',
                r'hostname',
                r'what.*(?:ip|network)',
                r'network\s+status'
            ],
            'ping': [
                r'ping\s+(.+)',
                r'test\s+connection\s+(?:to\s+)?(.+)',
                r'check\s+(?:if\s+)?(.+)\s+(?:is\s+)?(?:online|reachable)'
            ],
            
            # Text operations
            'read_file': [
                r'(?:read|show|cat|display|view)\s+(?:file\s+)?(.+)',
                r'what.*(?:in|inside)\s+(.+)',
                r'content\s+(?:of\s+)?(.+)',
                r'open\s+(.+)'
            ],
            'write_file': [
                r'write\s+(.+?)\s+(?:to\s+(?:file\s+)?)?(.+)',
                r'echo\s+(.+?)\s+(?:>\s*|to\s+)(.+)',
                r'put\s+(.+?)\s+(?:in|into)\s+(.+)',
                r'save\s+(.+?)\s+(?:as|to)\s+(.+)'
            ],
            
            # Permission operations
            'change_permissions': [
                r'(?:change|set|modify)\s+permissions?\s+(?:of\s+|for\s+)?(.+?)(?:\s+to\s+(.+))?',
                r'chmod\s+(.+?)(?:\s+(.+))?',
                r'make\s+(.+?)\s+(?:executable|readable|writable)'
            ],
            
            # Archive operations
            'compress': [
                r'(?:compress|zip|archive)\s+(.+?)(?:\s+(?:as|to)\s+(.+))?',
                r'create\s+archive\s+(?:from\s+)?(.+?)(?:\s+(?:as|named)\s+(.+))?',
                r'tar\s+(.+?)(?:\s+(.+))?'
            ],
            'extract': [
                r'(?:extract|unzip|decompress|untar)\s+(.+?)(?:\s+(?:to\s+)?(.+))?',
                r'expand\s+(?:archive\s+)?(.+?)(?:\s+(?:to\s+)?(.+))?'
            ],
            
            # Help and meta operations
            'help': [
                r'help',
                r'what\s+can\s+you\s+do',
                r'commands?',
                r'usage',
                r'how\s+to'
            ],
            'history': [
                r'(?:command\s+)?history',
                r'previous\s+commands',
                r'what.*(?:did|executed)',
                r'show\s+history'
            ],
            'clear': [
                r'clear\s*(?:screen)?',
                r'cls'
            ]
        }
    
    def _map_os_functions(self) -> Dict[str, callable]:
        """Map OS module functions to our agent functions"""
        return {
            # File and directory operations
            'listdir': os.listdir,
            'getcwd': os.getcwd,
            'chdir': os.chdir,
            'mkdir': os.mkdir,
            'makedirs': os.makedirs,
            'remove': os.remove,
            'rmdir': os.rmdir,
            'rename': os.rename,
            'stat': os.stat,
            'chmod': os.chmod,
            'chown': getattr(os, 'chown', None),
            'utime': os.utime,
            'walk': os.walk,
            'path': os.path,
            
            # Environment and system
            'environ': os.environ,
            'getenv': os.getenv,
            'putenv': os.putenv,
            'unsetenv': getattr(os, 'unsetenv', None),
            'getpid': os.getpid,
            'getppid': getattr(os, 'getppid', None),
            'getuid': getattr(os, 'getuid', None),
            'getgid': getattr(os, 'getgid', None),
            'system': os.system,
            
            # Process operations
            'kill': getattr(os, 'kill', None),
            'killpg': getattr(os, 'killpg', None),
            'waitpid': getattr(os, 'waitpid', None),
            'spawnv': getattr(os, 'spawnv', None),
            
            # Path operations
            'abspath': os.path.abspath,
            'basename': os.path.basename,
            'dirname': os.path.dirname,
            'exists': os.path.exists,
            'isfile': os.path.isfile,
            'isdir': os.path.isdir,
            'islink': os.path.islink,
            'join': os.path.join,
            'split': os.path.split,
            'splitext': os.path.splitext,
            'expanduser': os.path.expanduser,
            'expandvars': os.path.expandvars,
            'getsize': os.path.getsize,
            'getmtime': os.path.getmtime,
            'getatime': os.path.getatime,
            'getctime': os.path.getctime,
        }
    
    def parse_intent(self, user_input: str) -> CommandIntent:
        """Parse natural language input into command intent"""
        user_input = user_input.strip().lower()
        
        best_intent = CommandIntent(action="unknown", confidence=0.0)
        
        for intent_name, patterns in self.intent_patterns.items():
            for pattern in patterns:
                match = re.search(pattern, user_input, re.IGNORECASE)
                if match:
                    confidence = len(match.group(0)) / len(user_input)
                    
                    if confidence > best_intent.confidence:
                        groups = match.groups()
                        target = groups[0].strip() if groups and groups[0] else None
                        source = groups[1].strip() if len(groups) > 1 and groups[1] else None
                        
                        # Clean up target and source
                        if target:
                            target = target.replace('called ', '').replace('named ', '').strip()
                        if source:
                            source = source.replace('called ', '').replace('named ', '').strip()
                        
                        best_intent = CommandIntent(
                            action=intent_name,
                            target=target,
                            source=source,
                            confidence=confidence
                        )
        
        return best_intent
    
    def execute_command(self, intent: CommandIntent) -> Dict[str, Any]:
        """Execute the parsed command intent"""
        result = {
            "success": False,
            "output": "",
            "error": "",
            "data": None,
            "intent": intent.action,
            "target": intent.target
        }
        
        try:
            if intent.action == "create_file":
                result = self._create_file(intent.target)
            elif intent.action == "create_directory":
                result = self._create_directory(intent.target)
            elif intent.action == "list_files":
                result = self._list_files(intent.target)
            elif intent.action == "copy_file":
                result = self._copy_file(intent.target, intent.source)
            elif intent.action == "move_file":
                result = self._move_file(intent.target, intent.source)
            elif intent.action == "delete_file":
                result = self._delete_file(intent.target)
            elif intent.action == "find_files":
                result = self._find_files(intent.target)
            elif intent.action == "file_info":
                result = self._file_info(intent.target)
            elif intent.action == "system_info":
                result = self._system_info()
            elif intent.action == "process_list":
                result = self._process_list()
            elif intent.action == "environment_vars":
                result = self._environment_vars(intent.target)
            elif intent.action == "disk_usage":
                result = self._disk_usage(intent.target)
            elif intent.action == "current_directory":
                result = self._current_directory()
            elif intent.action == "change_directory":
                result = self._change_directory(intent.target)
            elif intent.action == "network_info":
                result = self._network_info()
            elif intent.action == "ping":
                result = self._ping(intent.target)
            elif intent.action == "read_file":
                result = self._read_file(intent.target)
            elif intent.action == "write_file":
                result = self._write_file(intent.target, intent.source)
            elif intent.action == "change_permissions":
                result = self._change_permissions(intent.target, intent.source)
            elif intent.action == "compress":
                result = self._compress(intent.target, intent.source)
            elif intent.action == "extract":
                result = self._extract(intent.target, intent.source)
            elif intent.action == "help":
                result = self._help()
            elif intent.action == "history":
                result = self._history()
            elif intent.action == "clear":
                result = self._clear_screen()
            else:
                result["error"] = f"Unknown command: {intent.action}"
        
        except Exception as e:
            result["error"] = str(e)
        
        # Log command to history
        self.command_history.append({
            "timestamp": datetime.now().isoformat(),
            "input": intent,
            "result": result
        })
        
        return result
    
    # Implementation of all OS operations
    def _create_file(self, filename: str) -> Dict[str, Any]:
        if not filename:
            return {"success": False, "error": "Filename required"}
        
        filepath = self.workspace / filename
        try:
            filepath.touch()
            return {
                "success": True,
                "output": f"Created file: {filepath}",
                "data": {"filepath": str(filepath)}
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _create_directory(self, dirname: str) -> Dict[str, Any]:
        if not dirname:
            return {"success": False, "error": "Directory name required"}
        
        dirpath = self.workspace / dirname
        try:
            os.makedirs(dirpath, exist_ok=True)
            return {
                "success": True,
                "output": f"Created directory: {dirpath}",
                "data": {"dirpath": str(dirpath)}
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _list_files(self, path: str = None) -> Dict[str, Any]:
        target_path = Path(path) if path else self.workspace
        
        try:
            if not target_path.exists():
                return {"success": False, "error": f"Path does not exist: {target_path}"}
            
            if target_path.is_file():
                return {"success": False, "error": f"Path is a file, not a directory: {target_path}"}
            
            files = []
            for item in os.listdir(target_path):
                item_path = target_path / item
                stat_info = os.stat(item_path)
                
                files.append({
                    "name": item,
                    "type": "directory" if os.path.isdir(item_path) else "file",
                    "size": stat_info.st_size,
                    "modified": datetime.fromtimestamp(stat_info.st_mtime).isoformat(),
                    "permissions": oct(stat_info.st_mode)[-3:]
                })
            
            output = f"Contents of {target_path}:\n"
            for file in sorted(files, key=lambda x: (x['type'], x['name'])):
                size_str = f"{file['size']:>8}" if file['type'] == 'file' else "    <DIR>"
                output += f"{file['permissions']} {size_str} {file['name']}\n"
            
            return {
                "success": True,
                "output": output.strip(),
                "data": {"files": files, "path": str(target_path)}
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _copy_file(self, source: str, dest: str) -> Dict[str, Any]:
        if not source or not dest:
            return {"success": False, "error": "Source and destination required"}
        
        source_path = self._resolve_path(source)
        dest_path = self._resolve_path(dest)
        
        try:
            if os.path.isdir(source_path):
                shutil.copytree(source_path, dest_path)
            else:
                shutil.copy2(source_path, dest_path)
            
            return {
                "success": True,
                "output": f"Copied {source_path} to {dest_path}",
                "data": {"source": str(source_path), "dest": str(dest_path)}
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _move_file(self, source: str, dest: str) -> Dict[str, Any]:
        if not source or not dest:
            return {"success": False, "error": "Source and destination required"}
        
        source_path = self._resolve_path(source)
        dest_path = self._resolve_path(dest)
        
        try:
            shutil.move(str(source_path), str(dest_path))
            return {
                "success": True,
                "output": f"Moved {source_path} to {dest_path}",
                "data": {"source": str(source_path), "dest": str(dest_path)}
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _delete_file(self, target: str) -> Dict[str, Any]:
        if not target:
            return {"success": False, "error": "Target required"}
        
        target_path = self._resolve_path(target)
        
        if self.safe_mode:
            # In safe mode, ask for confirmation for important files
            if target_path.suffix in ['.py', '.js', '.html', '.css', '.json']:
                return {"success": False, "error": "Safe mode: Cannot delete code files without confirmation"}
        
        try:
            if os.path.isdir(target_path):
                shutil.rmtree(target_path)
            else:
                os.remove(target_path)
            
            return {
                "success": True,
                "output": f"Deleted: {target_path}",
                "data": {"deleted": str(target_path)}
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _find_files(self, pattern: str) -> Dict[str, Any]:
        if not pattern:
            return {"success": False, "error": "Search pattern required"}
        
        try:
            found_files = []
            
            # Use glob for pattern matching
            if '*' in pattern or '?' in pattern:
                glob_pattern = str(self.workspace / pattern)
                found_files = glob.glob(glob_pattern, recursive=True)
            else:
                # Search by name in workspace
                for root, dirs, files in os.walk(self.workspace):
                    for file in files + dirs:
                        if pattern.lower() in file.lower():
                            found_files.append(os.path.join(root, file))
            
            output = f"Found {len(found_files)} matches for '{pattern}':\n"
            for file in found_files[:20]:  # Limit to first 20 results
                output += f"  {file}\n"
            
            if len(found_files) > 20:
                output += f"  ... and {len(found_files) - 20} more"
            
            return {
                "success": True,
                "output": output.strip(),
                "data": {"files": found_files, "pattern": pattern}
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _file_info(self, filename: str) -> Dict[str, Any]:
        if not filename:
            return {"success": False, "error": "Filename required"}
        
        filepath = self._resolve_path(filename)
        
        try:
            if not os.path.exists(filepath):
                return {"success": False, "error": f"File does not exist: {filepath}"}
            
            stat_info = os.stat(filepath)
            
            info = {
                "path": str(filepath),
                "size": stat_info.st_size,
                "permissions": oct(stat_info.st_mode),
                "owner_uid": stat_info.st_uid,
                "group_gid": stat_info.st_gid,
                "created": datetime.fromtimestamp(stat_info.st_ctime).isoformat(),
                "modified": datetime.fromtimestamp(stat_info.st_mtime).isoformat(),
                "accessed": datetime.fromtimestamp(stat_info.st_atime).isoformat(),
                "is_file": os.path.isfile(filepath),
                "is_directory": os.path.isdir(filepath),
                "is_link": os.path.islink(filepath)
            }
            
            output = f"File information for {filepath}:\n"
            output += f"  Type: {'File' if info['is_file'] else 'Directory' if info['is_directory'] else 'Link'}\n"
            output += f"  Size: {info['size']} bytes\n"
            output += f"  Permissions: {info['permissions']}\n"
            output += f"  Modified: {info['modified']}\n"
            output += f"  Created: {info['created']}\n"
            
            return {
                "success": True,
                "output": output.strip(),
                "data": info
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _system_info(self) -> Dict[str, Any]:
        try:
            info = {
                "platform": platform.system(),
                "platform_release": platform.release(),
                "platform_version": platform.version(),
                "architecture": platform.machine(),
                "processor": platform.processor(),
                "python_version": platform.python_version(),
                "hostname": socket.gethostname(),
                "user": os.getenv('USER', os.getenv('USERNAME', 'unknown')),
                "home": os.path.expanduser('~'),
                "current_directory": os.getcwd(),
                "process_id": os.getpid(),
                "parent_process_id": os.getppid() if hasattr(os, 'getppid') else None
            }
            
            output = "System Information:\n"
            for key, value in info.items():
                if value is not None:
                    output += f"  {key.replace('_', ' ').title()}: {value}\n"
            
            return {
                "success": True,
                "output": output.strip(),
                "data": info
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _process_list(self) -> Dict[str, Any]:
        try:
            if platform.system() == "Windows":
                result = subprocess.run(["tasklist"], capture_output=True, text=True)
            else:
                result = subprocess.run(["ps", "aux"], capture_output=True, text=True)
            
            return {
                "success": True,
                "output": result.stdout,
                "data": {"processes": result.stdout.split('\n')}
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _environment_vars(self, var_name: str = None) -> Dict[str, Any]:
        try:
            if var_name:
                value = os.getenv(var_name)
                if value is not None:
                    return {
                        "success": True,
                        "output": f"{var_name}={value}",
                        "data": {var_name: value}
                    }
                else:
                    return {"success": False, "error": f"Environment variable '{var_name}' not found"}
            else:
                # Show all environment variables
                env_vars = dict(os.environ)
                output = "Environment Variables:\n"
                for key, value in sorted(env_vars.items()):
                    output += f"  {key}={value}\n"
                
                return {
                    "success": True,
                    "output": output.strip(),
                    "data": env_vars
                }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _disk_usage(self, path: str = None) -> Dict[str, Any]:
        target_path = path or self.workspace
        
        try:
            if platform.system() != "Windows":
                statvfs = os.statvfs(target_path)
                total = statvfs.f_frsize * statvfs.f_blocks
                free = statvfs.f_frsize * statvfs.f_available
                used = total - free
                
                info = {
                    "path": str(target_path),
                    "total_bytes": total,
                    "used_bytes": used,
                    "free_bytes": free,
                    "used_percentage": (used / total) * 100 if total > 0 else 0
                }
                
                output = f"Disk Usage for {target_path}:\n"
                output += f"  Total: {self._format_bytes(total)}\n"
                output += f"  Used:  {self._format_bytes(used)} ({info['used_percentage']:.1f}%)\n"
                output += f"  Free:  {self._format_bytes(free)}\n"
                
                return {
                    "success": True,
                    "output": output.strip(),
                    "data": info
                }
            else:
                # Windows - use shutil.disk_usage
                usage = shutil.disk_usage(target_path)
                info = {
                    "path": str(target_path),
                    "total_bytes": usage.total,
                    "used_bytes": usage.used,
                    "free_bytes": usage.free,
                    "used_percentage": (usage.used / usage.total) * 100 if usage.total > 0 else 0
                }
                
                output = f"Disk Usage for {target_path}:\n"
                output += f"  Total: {self._format_bytes(usage.total)}\n"
                output += f"  Used:  {self._format_bytes(usage.used)} ({info['used_percentage']:.1f}%)\n"
                output += f"  Free:  {self._format_bytes(usage.free)}\n"
                
                return {
                    "success": True,
                    "output": output.strip(),
                    "data": info
                }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _current_directory(self) -> Dict[str, Any]:
        try:
            current_dir = os.getcwd()
            return {
                "success": True,
                "output": f"Current directory: {current_dir}",
                "data": {"directory": current_dir}
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _change_directory(self, path: str) -> Dict[str, Any]:
        if not path:
            return {"success": False, "error": "Directory path required"}
        
        # Handle special cases
        if path == "~":
            path = os.path.expanduser("~")
        elif path == "..":
            path = os.path.dirname(os.getcwd())
        
        try:
            if not os.path.exists(path):
                return {"success": False, "error": f"Directory does not exist: {path}"}
            
            if not os.path.isdir(path):
                return {"success": False, "error": f"Path is not a directory: {path}"}
            
            os.chdir(path)
            new_dir = os.getcwd()
            
            return {
                "success": True,
                "output": f"Changed directory to: {new_dir}",
                "data": {"directory": new_dir}
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _network_info(self) -> Dict[str, Any]:
        try:
            hostname = socket.gethostname()
            local_ip = socket.gethostbyname(hostname)
            
            info = {
                "hostname": hostname,
                "local_ip": local_ip
            }
            
            # Try to get external IP (optional)
            try:
                # Create a socket to get the local IP that would be used to reach the internet
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.connect(("8.8.8.8", 80))
                local_ip_external = s.getsockname()[0]
                s.close()
                info["local_ip_external"] = local_ip_external
            except:
                pass
            
            output = "Network Information:\n"
            for key, value in info.items():
                output += f"  {key.replace('_', ' ').title()}: {value}\n"
            
            return {
                "success": True,
                "output": output.strip(),
                "data": info
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _ping(self, target: str) -> Dict[str, Any]:
        if not target:
            return {"success": False, "error": "Target host required"}
        
        try:
            # Determine ping command based on platform
            if platform.system() == "Windows":
                cmd = ["ping", "-n", "4", target]
            else:
                cmd = ["ping", "-c", "4", target]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            
            return {
                "success": result.returncode == 0,
                "output": result.stdout if result.stdout else result.stderr,
                "data": {
                    "target": target,
                    "return_code": result.returncode,
                    "reachable": result.returncode == 0
                }
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "error": f"Ping to {target} timed out"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _read_file(self, filename: str) -> Dict[str, Any]:
        if not filename:
            return {"success": False, "error": "Filename required"}
        
        filepath = self._resolve_path(filename)
        
        try:
            if not os.path.exists(filepath):
                return {"success": False, "error": f"File does not exist: {filepath}"}
            
            if not os.path.isfile(filepath):
                return {"success": False, "error": f"Path is not a file: {filepath}"}
            
            # Check file size to prevent reading huge files
            file_size = os.path.getsize(filepath)
            if file_size > 1024 * 1024:  # 1MB limit
                return {"success": False, "error": f"File too large to display: {self._format_bytes(file_size)}"}
            
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            return {
                "success": True,
                "output": f"Content of {filepath}:\n{'-' * 40}\n{content}\n{'-' * 40}",
                "data": {"content": content, "file": str(filepath), "size": file_size}
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _write_file(self, content: str, filename: str) -> Dict[str, Any]:
        if not content or not filename:
            return {"success": False, "error": "Content and filename required"}
        
        filepath = self._resolve_path(filename)
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            
            return {
                "success": True,
                "output": f"Written content to {filepath}",
                "data": {"file": str(filepath), "bytes_written": len(content.encode('utf-8'))}
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _change_permissions(self, target: str, permissions: str = None) -> Dict[str, Any]:
        if not target:
            return {"success": False, "error": "Target file/directory required"}
        
        filepath = self._resolve_path(target)
        
        if not os.path.exists(filepath):
            return {"success": False, "error": f"Path does not exist: {filepath}"}
        
        try:
            if permissions:
                # Convert string permissions to octal
                if permissions.isdigit() and len(permissions) == 3:
                    mode = int(permissions, 8)
                    os.chmod(filepath, mode)
                    return {
                        "success": True,
                        "output": f"Changed permissions of {filepath} to {permissions}",
                        "data": {"file": str(filepath), "permissions": permissions}
                    }
                else:
                    return {"success": False, "error": "Invalid permission format. Use 3-digit octal (e.g., 755)"}
            else:
                # Just show current permissions
                stat_info = os.stat(filepath)
                current_perms = oct(stat_info.st_mode)[-3:]
                return {
                    "success": True,
                    "output": f"Current permissions of {filepath}: {current_perms}",
                    "data": {"file": str(filepath), "permissions": current_perms}
                }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _compress(self, source: str, archive_name: str = None) -> Dict[str, Any]:
        if not source:
            return {"success": False, "error": "Source path required"}
        
        source_path = self._resolve_path(source)
        
        if not os.path.exists(source_path):
            return {"success": False, "error": f"Source does not exist: {source_path}"}
        
        # Default archive name
        if not archive_name:
            archive_name = f"{source_path.name}.zip"
        
        archive_path = self.workspace / archive_name
        
        try:
            import zipfile
            
            with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                if os.path.isfile(source_path):
                    zipf.write(source_path, source_path.name)
                else:
                    for root, dirs, files in os.walk(source_path):
                        for file in files:
                            file_path = os.path.join(root, file)
                            arcname = os.path.relpath(file_path, source_path.parent)
                            zipf.write(file_path, arcname)
            
            return {
                "success": True,
                "output": f"Created archive: {archive_path}",
                "data": {"archive": str(archive_path), "source": str(source_path)}
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _extract(self, archive: str, destination: str = None) -> Dict[str, Any]:
        if not archive:
            return {"success": False, "error": "Archive path required"}
        
        archive_path = self._resolve_path(archive)
        
        if not os.path.exists(archive_path):
            return {"success": False, "error": f"Archive does not exist: {archive_path}"}
        
        # Default destination
        if not destination:
            destination = self.workspace / archive_path.stem
        else:
            destination = self._resolve_path(destination)
        
        try:
            import zipfile
            import tarfile
            
            if archive_path.suffix.lower() == '.zip':
                with zipfile.ZipFile(archive_path, 'r') as zipf:
                    zipf.extractall(destination)
            elif archive_path.suffix.lower() in ['.tar', '.tar.gz', '.tgz']:
                with tarfile.open(archive_path, 'r:*') as tar:
                    tar.extractall(destination)
            else:
                return {"success": False, "error": "Unsupported archive format"}
            
            return {
                "success": True,
                "output": f"Extracted {archive_path} to {destination}",
                "data": {"archive": str(archive_path), "destination": str(destination)}
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _help(self) -> Dict[str, Any]:
        help_text = """
🤖 Natural Language OS Agent - Available Commands:

FILE OPERATIONS:
• "create file <name>" - Create a new file
• "create directory <name>" - Create a new directory  
• "list files [path]" - List files and directories
• "copy <source> to <dest>" - Copy files or directories
• "move <source> to <dest>" - Move/rename files or directories
• "delete <target>" - Delete files or directories
• "find files <pattern>" - Search for files by name/pattern
• "read file <name>" - Display file contents
• "write <content> to file <name>" - Write content to file
• "file info <name>" - Show file information and stats

DIRECTORY OPERATIONS:
• "current directory" / "where am i" - Show current directory
• "change directory <path>" / "go to <path>" - Change directory
• "go home" / "cd ~" - Go to home directory

SYSTEM INFORMATION:
• "system info" - Show system information
• "disk usage [path]" - Show disk usage information
• "list processes" - Show running processes
• "environment variables [var]" - Show environment variables

NETWORK:
• "network info" - Show network information
• "ping <host>" - Test network connectivity

PERMISSIONS:
• "change permissions <file> to <mode>" - Change file permissions
• "file info <file>" - Show current permissions

ARCHIVES:
• "compress <source> [as <name>]" - Create zip archive
• "extract <archive> [to <dest>]" - Extract archive

UTILITIES:
• "help" - Show this help message
• "history" - Show command history
• "clear" - Clear screen

EXAMPLES:
• "create file todo.txt"
• "list files in documents"
• "copy readme.txt to backup folder"
• "find files *.py"
• "what's my current directory?"
• "show me system information"
• "ping google.com"
• "compress my_project as backup.zip"

You can use natural language - the agent understands various ways to express the same command!
        """
        
        return {
            "success": True,
            "output": help_text.strip(),
            "data": {"commands": list(self.intent_patterns.keys())}
        }
    
    def _history(self) -> Dict[str, Any]:
        if not self.command_history:
            return {
                "success": True,
                "output": "No command history yet.",
                "data": {"history": []}
            }
        
        output = f"Command History ({len(self.command_history)} commands):\n"
        for i, entry in enumerate(self.command_history[-10:], 1):  # Show last 10
            timestamp = datetime.fromisoformat(entry['timestamp']).strftime("%H:%M:%S")
            intent = entry['input']
            success = "✅" if entry['result']['success'] else "❌"
            output += f"{i:2d}. [{timestamp}] {success} {intent.action}"
            if intent.target:
                output += f" '{intent.target}'"
            output += "\n"
        
        return {
            "success": True,
            "output": output.strip(),
            "data": {"history": self.command_history}
        }
    
    def _clear_screen(self) -> Dict[str, Any]:
        os.system('cls' if platform.system() == 'Windows' else 'clear')
        return {
            "success": True,
            "output": "Screen cleared",
            "data": {}
        }
    
    # Helper methods
    def _resolve_path(self, path: str) -> Path:
        """Resolve a path relative to the workspace or as absolute"""
        if not path:
            return self.workspace
        
        path = os.path.expanduser(path)
        path = os.path.expandvars(path)
        
        if os.path.isabs(path):
            return Path(path)
        else:
            return self.workspace / path
    
    def _format_bytes(self, bytes_size: int) -> str:
        """Format bytes into human readable format"""
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if bytes_size < 1024.0:
                return f"{bytes_size:.1f} {unit}"
            bytes_size /= 1024.0
        return f"{bytes_size:.1f} PB"


class CLIInterface:
    """Command Line Interface for the OS Agent"""
    
    def __init__(self, agent: OSAgent):
        self.agent = agent
        self.running = True
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle Ctrl+C gracefully"""
        print("\n\n👋 Goodbye!")
        self.running = False
        sys.exit(0)
    
    def print_banner(self):
        """Print startup banner"""
        banner = """
╔══════════════════════════════════════════════════════════════╗
║                   🤖 NATURAL LANGUAGE OS AGENT                ║
║                                                              ║
║  Speak naturally to your operating system!                  ║
║  Type 'help' to see available commands.                     ║
║  Type 'quit' or press Ctrl+C to exit.                       ║
╚══════════════════════════════════════════════════════════════╝
        """
        print(banner)
    
    def format_output(self, result: Dict[str, Any]) -> str:
        """Format command result for display"""
        if result['success']:
            return f"✅ {result['output']}"
        else:
            return f"❌ Error: {result['error']}"
    
    def run(self):
        """Main CLI loop"""
        self.print_banner()
        
        while self.running:
            try:
                # Get user input
                user_input = input(f"\n🤖 [{os.path.basename(os.getcwd())}]> ").strip()
                
                if not user_input:
                    continue
                
                # Check for exit commands
                if user_input.lower() in ['quit', 'exit', 'q', 'bye']:
                    print("👋 Goodbye!")
                    break
                
                # Parse and execute command
                print(f"🔄 Processing: {user_input}")
                
                intent = self.agent.parse_intent(user_input)
                
                if intent.confidence < 0.1:
                    print(f"❓ I'm not sure what you mean by '{user_input}'")
                    print("💡 Try typing 'help' to see available commands")
                    continue
                
                result = self.agent.execute_command(intent)
                print(self.format_output(result))
                
                # Show additional data if available and relevant
                if result.get('data') and result['success']:
                    data = result['data']
                    if 'files' in data and len(data['files']) > 0:
                        print(f"📊 Found {len(data['files'])} items")
                    elif 'bytes_written' in data:
                        print(f"📝 Wrote {data['bytes_written']} bytes")
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except EOFError:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Unexpected error: {e}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Natural Language OS Agent")
    parser.add_argument('--workspace', '-w', default=None,
                       help='Set workspace directory (default: current directory)')
    parser.add_argument('--unsafe', action='store_true',
                       help='Disable safe mode (allows dangerous operations)')
    parser.add_argument('--command', '-c', 
                       help='Execute single command and exit')
    
    args = parser.parse_args()
    
    # Initialize agent
    agent = OSAgent(
        safe_mode=not args.unsafe,
        workspace=args.workspace
    )
    
    if args.command:
        # Single command mode
        intent = agent.parse_intent(args.command)
        result = agent.execute_command(intent)
        
        if result['success']:
            print(result['output'])
            sys.exit(0)
        else:
            print(f"Error: {result['error']}", file=sys.stderr)
            sys.exit(1)
    else:
        # Interactive mode
        cli = CLIInterface(agent)
        cli.run()


if __name__ == "__main__":
    main()