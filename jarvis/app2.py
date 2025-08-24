
import json
import threading
import tkinter as tk
from tkinter import scrolledtext, ttk
import requests
import speech_recognition as sr
import pyttsx3
import pyaudio
import wave
import tempfile
import os
from transformers import pipeline
import subprocess
import webbrowser
from datetime import datetime
import psutil
import time
import numpy as np

class MiniJarvis:
    def __init__(self):
        # Initialize components
        self.setup_ui()
        self.setup_speech()
        self.setup_llm()
        self.setup_stt()
        
        # State management
        self.is_listening = False
        self.wake_word_active = True
        self.conversation_history = []
        
        # Wake word detection
        self.wake_words = ["hey jarvis", "jarvis", "wake up", "computer"]
        self.setup_wake_word_detection()
        
    def setup_ui(self):
        """Setup the GUI interface"""
        self.root = tk.Tk()
        self.root.title("Mini Jarvis - AI Assistant")
        self.root.geometry("800x700")
        self.root.configure(bg="#1e1e1e")
        
        # Style configuration
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Custom.TButton", foreground="white", background="#0078d4")
        style.configure("WakeWord.TButton", foreground="white", background="#ff6b6b")
        
        # Main frame
        main_frame = tk.Frame(self.root, bg="#1e1e1e")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Title
        title_label = tk.Label(main_frame, text="🤖 Mini Jarvis", 
                              font=("Arial", 24, "bold"), 
                              fg="#00d4ff", bg="#1e1e1e")
        title_label.pack(pady=(0, 20))
        
        # Wake word status
        self.wake_status_frame = tk.Frame(main_frame, bg="#1e1e1e")
        self.wake_status_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.wake_status_label = tk.Label(self.wake_status_frame, 
                                         text="🎯 Wake Word: ACTIVE - Say 'Hey Jarvis' to activate", 
                                         font=("Arial", 12, "bold"), 
                                         fg="#00ff00", bg="#1e1e1e")
        self.wake_status_label.pack(side=tk.LEFT)
        
        self.wake_toggle_button = ttk.Button(self.wake_status_frame, text="Disable Wake Word", 
                                           command=self.toggle_wake_word,
                                           style="WakeWord.TButton")
        self.wake_toggle_button.pack(side=tk.RIGHT)
        
        # Chat display
        self.chat_display = scrolledtext.ScrolledText(
            main_frame, 
            height=20, 
            bg="#2d2d2d", 
            fg="white",
            font=("Consolas", 11),
            insertbackground="white"
        )
        self.chat_display.pack(fill=tk.BOTH, expand=True, pady=(0, 20))
        
        # Input frame
        input_frame = tk.Frame(main_frame, bg="#1e1e1e")
        input_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.text_input = tk.Entry(input_frame, font=("Arial", 12), bg="#2d2d2d", 
                                  fg="white", insertbackground="white")
        self.text_input.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        self.text_input.bind("<Return>", self.handle_text_input)
        
        # Buttons frame
        button_frame = tk.Frame(main_frame, bg="#1e1e1e")
        button_frame.pack(fill=tk.X)
        
        self.send_button = ttk.Button(button_frame, text="Send", 
                                     command=self.handle_text_input,
                                     style="Custom.TButton")
        self.send_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.voice_button = ttk.Button(button_frame, text="🎤 Voice", 
                                      command=self.toggle_voice_input,
                                      style="Custom.TButton")
        self.voice_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.clear_button = ttk.Button(button_frame, text="Clear", 
                                      command=self.clear_chat,
                                      style="Custom.TButton")
        self.clear_button.pack(side=tk.LEFT)
        
        # Status label
        self.status_label = tk.Label(main_frame, text="Status: Ready", 
                                   font=("Arial", 10), 
                                   fg="#00ff00", bg="#1e1e1e")
        self.status_label.pack(pady=(10, 0))
        
    def setup_speech(self):
        """Setup text-to-speech"""
        self.tts = pyttsx3.init()
        voices = self.tts.getProperty('voices')
        if voices:
            self.tts.setProperty('voice', voices[0].id)
        self.tts.setProperty('rate', 180)
        self.tts.setProperty('volume', 0.8)
        
    def setup_llm(self):
        """Setup Ollama connection"""
        self.ollama_url = "http://localhost:11434/api/generate"
        self.model_name = "llama3.2:1b"  # Change to your preferred model
        
        # Test Ollama connection
        try:
            response = requests.get("http://localhost:11434/api/tags")
            if response.status_code == 200:
                self.log_message("✅ Ollama connection established")
            else:
                self.log_message("⚠️ Ollama connection failed")
        except Exception as e:
            self.log_message(f"❌ Ollama error: {str(e)}")
    
    def setup_stt(self):
        """Setup speech-to-text with Hugging Face"""
        try:
            # Set your Hugging Face token
            self.hf_token = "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"
            
            # Login to Hugging Face
            from huggingface_hub import login
            login(token=self.hf_token)
            
            # Create pipeline without deprecated parameter
            self.stt_pipeline = pipeline(
                "automatic-speech-recognition", 
                model="openai/whisper-tiny.en",  # Fast, lightweight model
                device=-1  # Use CPU
            )
            self.log_message("✅ Speech-to-Text model loaded with HF token")
        except Exception as e:
            self.log_message(f"❌ STT setup error: {str(e)}")
            self.stt_pipeline = None
    
    def setup_wake_word_detection(self):
        """Setup wake word detection system"""
        try:
            # Don't store microphone instance to avoid conflicts
            print("🎯 Initializing wake word detection...")
            
            # Start wake word detection thread
            self.wake_word_thread = threading.Thread(target=self.wake_word_loop, daemon=True)
            self.wake_word_thread.start()
            
            self.log_message("🎯 Wake word detection started! Say 'Hey Jarvis' to activate", "SYSTEM")
        except Exception as e:
            self.log_message(f"❌ Failed to start wake word detection: {e}", "SYSTEM")
            self.wake_word_active = False
    
    def wake_word_loop(self):
        """Continuous wake word detection loop"""
        print("🎯 Wake word detection loop started")
        consecutive_errors = 0
        max_consecutive_errors = 5
        
        while True:
            if not self.wake_word_active:
                time.sleep(0.5)
                continue
                
            try:
                # Create fresh recognizer and microphone instances to avoid conflicts
                recognizer = sr.Recognizer()
                recognizer.energy_threshold = 300
                recognizer.dynamic_energy_threshold = True
                recognizer.pause_threshold = 0.8
                
                with sr.Microphone() as source:
                    # Quick ambient noise adjustment
                    recognizer.adjust_for_ambient_noise(source, duration=0.1)
                    # Listen for audio with shorter timeout
                    audio = recognizer.listen(source, timeout=2, phrase_time_limit=4)
                
                # Reset error counter on successful audio capture
                consecutive_errors = 0
                
                # Use Google's speech recognition for wake word (faster)
                try:
                    text = recognizer.recognize_google(audio, language='en-US').lower()
                    print(f"🎤 Heard: '{text}'")  # Debug output
                    self.check_wake_word(text)
                    
                except sr.UnknownValueError:
                    # Could not understand audio - this is normal, continue
                    pass
                except sr.RequestError as e:
                    print(f"Google Speech Recognition error: {e}")
                    # Fallback to offline recognition if available
                    try:
                        if self.stt_pipeline:
                            text = self.transcribe_with_hf(audio).lower()
                            print(f"🎤 HF Heard: '{text}'")
                            self.check_wake_word(text)
                    except Exception as hf_error:
                        print(f"HF fallback error: {hf_error}")
                        
            except sr.WaitTimeoutError:
                # No audio detected - this is normal, continue
                pass
            except OSError as e:
                consecutive_errors += 1
                print(f"Audio device error (attempt {consecutive_errors}): {e}")
                if consecutive_errors >= max_consecutive_errors:
                    print("❌ Too many audio errors, disabling wake word detection")
                    self.wake_word_active = False
                    self.root.after(0, self.update_wake_word_ui_error)
                    break
                time.sleep(2)  # Wait longer after device errors
            except Exception as e:
                consecutive_errors += 1
                print(f"Wake word detection error (attempt {consecutive_errors}): {e}")
                if consecutive_errors >= max_consecutive_errors:
                    print("❌ Too many consecutive errors, disabling wake word detection")
                    self.wake_word_active = False
                    self.root.after(0, self.update_wake_word_ui_error)
                    break
                time.sleep(1)
                
        print("🎯 Wake word detection loop ended")
    
    def check_wake_word(self, text):
        """Check if wake word was detected"""
        for wake_word in self.wake_words:
            if wake_word in text:
                self.wake_word_detected()
                break
    
    def wake_word_detected(self):
        """Handle wake word detection"""
        if not self.is_listening:  # Only activate if not already listening
            print("🎯 Wake word detected! Processing...")
            self.root.after(0, lambda: self.log_message("🎯 Wake word detected! Listening for command...", "SYSTEM"))
            
            # Acknowledge activation
            threading.Thread(target=lambda: self.speak("Yes?"), daemon=True).start()
            
            # Set listening state
            self.is_listening = True
            self.root.after(0, lambda: self.voice_button.configure(text="🔴 Stop"))
            self.root.after(0, lambda: self.update_status("Wake word activated - Listening..."))
            
            # Listen for the actual command in a separate thread
            threading.Thread(target=self.post_wake_word_listen, daemon=True).start()
        else:
            print("🎯 Wake word detected but already listening, ignoring...")
    
    def post_wake_word_listen(self):
        """Listen for command after wake word detection"""
        try:
            with self.microphone as source:
                # Give user time to speak their command
                audio = self.recognizer.listen(source, timeout=10, phrase_time_limit=10)
            
            self.update_status("Processing command...")
            
            # Transcribe the command
            if self.stt_pipeline:
                transcript = self.transcribe_with_hf(audio)
            else:
                try:
                    transcript = self.recognizer.recognize_google(audio)
                except:
                    transcript = "Could not understand command"
            
            if transcript and transcript.strip() and "error" not in transcript.lower():
                self.log_message(f"[Wake Word Command] {transcript}", "USER")
                self.handle_user_input(transcript)
            else:
                self.speak("Sorry, I didn't understand that.")
                self.log_message("Could not understand wake word command", "SYSTEM")
                
        except sr.WaitTimeoutError:
            self.speak("I didn't hear anything. Going back to sleep.")
            self.log_message("No command received after wake word", "SYSTEM")
        except Exception as e:
            self.log_message(f"Error processing wake word command: {e}", "SYSTEM")
        finally:
            # Reset listening state
            self.is_listening = False
            self.voice_button.configure(text="🎤 Voice")
            self.update_status("Ready - Wake word active")
    
    def toggle_wake_word(self):
        """Toggle wake word detection on/off"""
        self.wake_word_active = not self.wake_word_active
        
        if self.wake_word_active:
            self.wake_status_label.configure(text="🎯 Wake Word: ACTIVE - Say 'Hey Jarvis' to activate", 
                                           fg="#00ff00")
            self.wake_toggle_button.configure(text="Disable Wake Word")
            self.log_message("Wake word detection enabled", "SYSTEM")
            self.update_status("Ready - Wake word active")
        else:
            self.wake_status_label.configure(text="🎯 Wake Word: DISABLED", 
                                           fg="#ff0000")
            self.wake_toggle_button.configure(text="Enable Wake Word")
            self.log_message("Wake word detection disabled", "SYSTEM")
            self.update_status("Ready - Wake word disabled")
    
    def log_message(self, message, speaker="SYSTEM"):
        """Log message to chat display"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        if speaker == "SYSTEM":
            color_tag = "system"
        elif speaker == "USER":
            color_tag = "user"
        else:
            color_tag = "jarvis"
            
        self.chat_display.configure(state=tk.NORMAL)
        
        # Configure tags for colors
        self.chat_display.tag_configure("system", foreground="#ffff00")
        self.chat_display.tag_configure("user", foreground="#00ff00")
        self.chat_display.tag_configure("jarvis", foreground="#00d4ff")
        
        self.chat_display.insert(tk.END, f"[{timestamp}] {speaker}: ", color_tag)
        self.chat_display.insert(tk.END, f"{message}\n\n")
        self.chat_display.configure(state=tk.DISABLED)
        self.chat_display.see(tk.END)
    
    def get_ollama_response(self, prompt):
        """Get response from Ollama"""
        try:
            # Add conversation context
            context = "\n".join([f"{msg['role']}: {msg['content']}" 
                               for msg in self.conversation_history[-5:]])  # Last 5 messages
            
            full_prompt = f"""You are Jarvis, a helpful AI assistant. You can help with tasks, answer questions, and control the computer when requested.

Context of recent conversation:
{context}

Current request: {prompt}

Please respond helpfully and concisely. If the user asks you to perform system tasks, acknowledge what you would do (even if you can't actually do it in this demo version)."""
            
            payload = {
                "model": self.model_name,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "max_tokens": 500
                }
            }
            
            response = requests.post(self.ollama_url, json=payload, timeout=30)
            
            if response.status_code == 200:
                return response.json().get('response', 'Sorry, no response received.')
            else:
                return f"Error: HTTP {response.status_code}"
                
        except requests.exceptions.RequestException as e:
            return f"Connection error: {str(e)}"
        except Exception as e:
            return f"Error: {str(e)}"
    
    def process_command(self, command):
        """Process system commands that Jarvis can actually execute"""
        command_lower = command.lower()
        
        # System information
        if "system info" in command_lower or "system status" in command_lower:
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            
            info = f"""System Status:
• CPU Usage: {cpu_percent}%
• Memory: {memory.percent}% used ({memory.available // (1024**3):.1f}GB free)
• Disk: {disk.percent}% used ({disk.free // (1024**3):.1f}GB free)"""
            return info
        
        # Open applications
        elif "open" in command_lower:
            if "browser" in command_lower or "chrome" in command_lower:
                webbrowser.open("https://www.google.com")
                return "Opening web browser..."
            elif "notepad" in command_lower and os.name == 'nt':
                subprocess.Popen(['notepad.exe'])
                return "Opening Notepad..."
            elif "calculator" in command_lower and os.name == 'nt':
                subprocess.Popen(['calc.exe'])
                return "Opening Calculator..."
        
        # Time and date
        elif "time" in command_lower or "date" in command_lower:
            now = datetime.now()
            return f"Current time: {now.strftime('%Y-%m-%d %H:%M:%S')}"
        
        # Sleep/shutdown commands
        elif "go to sleep" in command_lower or "sleep mode" in command_lower:
            self.speak("Going to sleep. Say Hey Jarvis to wake me up.")
            return "Jarvis is now in sleep mode. Use wake word to activate."
        
        return None  # No system command matched
    
    def handle_user_input(self, user_input):
        """Handle user input and generate response"""
        if not user_input.strip():
            return
            
        self.log_message(user_input, "USER")
        self.update_status("Processing...")
        
        # Add to conversation history
        self.conversation_history.append({"role": "user", "content": user_input})
        
        # Check for direct system commands first
        system_response = self.process_command(user_input)
        if system_response:
            self.log_message(system_response, "JARVIS")
            self.speak(system_response)
            self.conversation_history.append({"role": "assistant", "content": system_response})
        else:
            # Get AI response
            ai_response = self.get_ollama_response(user_input)
            self.log_message(ai_response, "JARVIS")
            self.speak(ai_response)
            self.conversation_history.append({"role": "assistant", "content": ai_response})
        
        # Limit conversation history
        if len(self.conversation_history) > 20:
            self.conversation_history = self.conversation_history[-20:]
            
        self.update_status("Ready - Wake word active" if self.wake_word_active else "Ready")
    
    def handle_text_input(self, event=None):
        """Handle text input from entry widget"""
        user_input = self.text_input.get()
        self.text_input.delete(0, tk.END)
        
        if user_input:
            threading.Thread(target=self.handle_user_input, args=(user_input,), daemon=True).start()
    
    def record_audio(self, duration=5):
        """Record audio from microphone"""
        try:
            recognizer = sr.Recognizer()
            with sr.Microphone() as source:
                self.update_status("Listening... Speak now!")
                recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio = recognizer.listen(source, timeout=duration, phrase_time_limit=duration)
                return audio
        except sr.WaitTimeoutError:
            self.update_status("No speech detected")
            return None
        except Exception as e:
            self.update_status(f"Recording error: {str(e)}")
            return None
    
    def transcribe_with_hf(self, audio_data):
        """Transcribe audio using Hugging Face model"""
        if not self.stt_pipeline:
            return "Speech-to-text not available"
            
        try:
            # Save audio to temporary file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                temp_file.write(audio_data.get_wav_data())
                temp_path = temp_file.name
            
            # Transcribe using Hugging Face pipeline
            result = self.stt_pipeline(temp_path)
            transcript = result["text"]
            
            # Clean up
            os.unlink(temp_path)
            
            return transcript
            
        except Exception as e:
            return f"Transcription error: {str(e)}"
    
    def toggle_voice_input(self):
        """Toggle voice input on/off"""
        if not self.is_listening:
            self.is_listening = True
            self.voice_button.configure(text="🔴 Stop")
            threading.Thread(target=self.voice_input_loop, daemon=True).start()
        else:
            self.is_listening = False
            self.voice_button.configure(text="🎤 Voice")
            self.update_status("Voice input stopped")
    
    def voice_input_loop(self):
        """Voice input loop"""
        while self.is_listening:
            audio = self.record_audio()
            if audio and self.is_listening:
                self.update_status("Transcribing...")
                transcript = self.transcribe_with_hf(audio)
                
                if transcript and transcript.strip() and "error" not in transcript.lower():
                    self.log_message(f"[Voice] {transcript}", "USER")
                    self.handle_user_input(transcript)
                else:
                    self.update_status("Could not understand speech")
            
            if self.is_listening:
                self.update_status("Listening... (Click Stop to end)")
    
    def speak(self, text):
        """Convert text to speech"""
        def speak_thread():
            try:
                self.tts.say(text)
                self.tts.runAndWait()
            except Exception as e:
                print(f"TTS Error: {e}")
        
        threading.Thread(target=speak_thread, daemon=True).start()
    
    def update_status(self, status):
        """Update status label"""
        self.status_label.configure(text=f"Status: {status}")
        self.root.update()
    
    def clear_chat(self):
        """Clear the chat display"""
        self.chat_display.configure(state=tk.NORMAL)
        self.chat_display.delete(1.0, tk.END)
        self.chat_display.configure(state=tk.DISABLED)
        self.conversation_history = []
        self.log_message("Chat cleared. How can I help you?", "JARVIS")
    
    def run(self):
        """Start the application"""
        self.log_message("Mini Jarvis initialized with wake word detection!", "SYSTEM")
        self.log_message("Wake words: 'Hey Jarvis', 'Jarvis', 'Wake up', 'Computer'", "SYSTEM")
        self.log_message("Try saying: 'Hey Jarvis, what time is it?'", "SYSTEM")
        self.log_message("Or use the interface normally!", "SYSTEM")
        
        self.root.mainloop()

if __name__ == "__main__":
    # Check dependencies
    required_packages = [
        "requests", "speechrecognition", "pyttsx3", "pyaudio", 
        "transformers", "torch", "psutil", "huggingface_hub", "numpy"
    ]
    
    print("🤖 Starting Mini Jarvis with Wake Word Detection...")
    print("📋 Required packages:", ", ".join(required_packages))
    print("🚀 Make sure Ollama is running on localhost:11434")
    print("🎯 Wake words: 'Hey Jarvis', 'Jarvis', 'Wake up', 'Computer'")
    print("-" * 50)
    
    try:
        app = MiniJarvis()
        app.run()
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"❌ Error starting Jarvis: {e}")