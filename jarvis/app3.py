import asyncio
import json
import threading
import tkinter as tk
from tkinter import scrolledtext, ttk
import requests
import speech_recognition as sr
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
import queue
import io
from scipy.io import wavfile
import torch
import torchaudio
import soundfile as sf

class MiniJarvis:
    def __init__(self):
        # Initialize components
        self.setup_ui()
        self.setup_speech()
        self.setup_llm()
        self.setup_stt()
        self.setup_tts()
        
        # State management
        self.is_listening = False
        self.wake_word_active = True
        self.conversation_history = []
        self.is_speaking = False
        self.stop_speaking = False
        
        # Audio settings
        self.sample_rate = 16000
        self.chunk_size = 1024
        self.audio_queue = queue.Queue()
        
        # Wake word detection
        self.wake_words = ["hey jarvis", "jarvis", "wake up", "computer"]
        self.setup_wake_word_detection()
        self.setup_vad()
        
    def setup_ui(self):
        """Setup the GUI interface"""
        self.root = tk.Tk()
        self.root.title("Mini Jarvis - Advanced AI Assistant")
        self.root.geometry("900x750")
        self.root.configure(bg="#1e1e1e")
        
        # Style configuration
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Custom.TButton", foreground="white", background="#0078d4")
        style.configure("WakeWord.TButton", foreground="white", background="#ff6b6b")
        style.configure("Interrupt.TButton", foreground="white", background="#ff9500")
        
        # Main frame
        main_frame = tk.Frame(self.root, bg="#1e1e1e")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Title
        title_label = tk.Label(main_frame, text="🤖 Mini Jarvis Advanced", 
                              font=("Arial", 24, "bold"), 
                              fg="#00d4ff", bg="#1e1e1e")
        title_label.pack(pady=(0, 15))
        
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
        
        # Interrupt button
        self.interrupt_button = ttk.Button(self.wake_status_frame, text="🛑 Interrupt", 
                                         command=self.interrupt_speech,
                                         style="Interrupt.TButton")
        self.interrupt_button.pack(side=tk.RIGHT, padx=(0, 10))
        
        # Audio status indicators
        self.audio_status_frame = tk.Frame(main_frame, bg="#1e1e1e")
        self.audio_status_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.vad_status = tk.Label(self.audio_status_frame, text="🎙️ VAD: Ready", 
                                  font=("Arial", 10), fg="#00ff00", bg="#1e1e1e")
        self.vad_status.pack(side=tk.LEFT)
        
        self.tts_status = tk.Label(self.audio_status_frame, text="🔊 TTS: Ready", 
                                  font=("Arial", 10), fg="#00ff00", bg="#1e1e1e")
        self.tts_status.pack(side=tk.RIGHT)
        
        # Chat display
        self.chat_display = scrolledtext.ScrolledText(
            main_frame, 
            height=18, 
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
        """Setup basic speech components"""
        # Will be replaced by Coqui TTS
        pass
        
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
        """Setup speech-to-text with distil-whisper"""
        try:
            # Set your Hugging Face token
            self.hf_token = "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"
            
            # Login to Hugging Face
            from huggingface_hub import login
            login(token=self.hf_token)
            
            # Use distil-whisper for better speed/accuracy balance
            self.stt_pipeline = pipeline(
                "automatic-speech-recognition", 
                model="distil-whisper/distil-small.en",
                device=-1,  # Use CPU, change to 0 for GPU
                torch_dtype=torch.float32
            )
            
            # Also setup streaming STT
            self.streaming_stt = pipeline(
                "automatic-speech-recognition",
                model="distil-whisper/distil-small.en", 
                device=-1,
                chunk_length_s=30,
                return_timestamps=True
            )
            
            self.log_message("✅ Advanced STT models loaded (Distil-Whisper)")
        except Exception as e:
            self.log_message(f"❌ STT setup error: {str(e)}")
            self.stt_pipeline = None
            self.streaming_stt = None
    
    def setup_tts(self):
        """Setup Coqui TTS"""
        try:
            from TTS.api import TTS
            
            # Initialize Coqui TTS with a good English model
            self.tts_model = TTS(model_name="tts_models/en/ljspeech/tacotron2-DDC", progress_bar=False)
            
            # TTS control
            self.tts_thread = None
            self.tts_queue = queue.Queue()
            
            self.log_message("✅ Coqui TTS initialized")
            self.update_tts_status("Ready")
            
        except Exception as e:
            self.log_message(f"❌ TTS setup error: {str(e)}")
            self.log_message("📝 Install with: pip install TTS", "SYSTEM")
            # Fallback to pyttsx3
            import pyttsx3
            self.tts_fallback = pyttsx3.init()
            self.tts_fallback.setProperty('rate', 180)
            self.tts_model = None
    
    def setup_vad(self):
        """Setup Voice Activity Detection"""
        try:
            # Simple energy-based VAD parameters
            self.vad_threshold = 500  # Adjust based on your mic sensitivity
            self.silence_duration = 1.5  # Seconds of silence to stop
            self.min_speech_duration = 0.5  # Minimum speech duration
            
            self.log_message("✅ VAD (Voice Activity Detection) initialized")
            self.update_vad_status("Ready")
        except Exception as e:
            self.log_message(f"❌ VAD setup error: {str(e)}")
    
    def setup_wake_word_detection(self):
        """Setup wake word detection system"""
        try:
            print("🎯 Initializing advanced wake word detection...")
            
            # Start wake word detection thread
            self.wake_word_thread = threading.Thread(target=self.wake_word_loop, daemon=True)
            self.wake_word_thread.start()
            
            self.log_message("🎯 Advanced wake word detection started!", "SYSTEM")
        except Exception as e:
            self.log_message(f"❌ Failed to start wake word detection: {e}", "SYSTEM")
            self.wake_word_active = False
    
    def detect_voice_activity(self, audio_data, sample_rate=16000):
        """Simple energy-based Voice Activity Detection"""
        try:
            # Convert audio to numpy array
            audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
            
            # Calculate energy
            energy = np.sqrt(np.mean(audio_np**2))
            
            # Check if energy exceeds threshold
            return energy > self.vad_threshold
        except Exception as e:
            print(f"VAD error: {e}")
            return False
    
    def stream_audio_recognition(self, duration=10):
        """Stream audio with real-time VAD and interruption"""
        try:
            self.update_vad_status("Listening...")
            
            # Audio recording parameters
            FORMAT = pyaudio.paInt16
            CHANNELS = 1
            RATE = self.sample_rate
            CHUNK = self.chunk_size
            
            p = pyaudio.PyAudio()
            stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE,
                           input=True, frames_per_buffer=CHUNK)
            
            frames = []
            silence_start = None
            speech_detected = False
            start_time = time.time()
            
            while (time.time() - start_time) < duration and self.is_listening:
                try:
                    data = stream.read(CHUNK, exception_on_overflow=False)
                    frames.append(data)
                    
                    # Voice Activity Detection
                    has_voice = self.detect_voice_activity(data)
                    
                    if has_voice:
                        speech_detected = True
                        silence_start = None
                        self.update_vad_status("🎤 Voice detected")
                    else:
                        if speech_detected and silence_start is None:
                            silence_start = time.time()
                        elif silence_start and (time.time() - silence_start) > self.silence_duration:
                            # Enough silence detected, stop recording
                            break
                    
                except Exception as e:
                    print(f"Audio stream error: {e}")
                    break
            
            stream.stop_stream()
            stream.close()
            p.terminate()
            
            self.update_vad_status("Processing...")
            
            if frames and speech_detected:
                # Combine all audio frames
                audio_data = b''.join(frames)
                return self.process_streamed_audio(audio_data)
            else:
                return None
                
        except Exception as e:
            print(f"Stream audio error: {e}")
            return None
        finally:
            self.update_vad_status("Ready")
    
    def process_streamed_audio(self, audio_data):
        """Process streamed audio with distil-whisper"""
        try:
            # Save audio to temporary file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                # Convert raw audio to WAV format
                audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
                sf.write(temp_file.name, audio_np, self.sample_rate)
                temp_path = temp_file.name
            
            # Transcribe using streaming STT
            if self.streaming_stt:
                result = self.streaming_stt(temp_path)
                if isinstance(result, dict) and 'text' in result:
                    transcript = result['text']
                elif isinstance(result, list) and len(result) > 0:
                    transcript = result[0]['text'] if 'text' in result[0] else str(result[0])
                else:
                    transcript = str(result)
            else:
                # Fallback to regular STT
                result = self.stt_pipeline(temp_path)
                transcript = result["text"] if isinstance(result, dict) else str(result)
            
            # Clean up
            os.unlink(temp_path)
            
            return transcript.strip()
            
        except Exception as e:
            print(f"Stream processing error: {e}")
            return None
    
    def wake_word_loop(self):
        """Advanced wake word detection with VAD"""
        print("🎯 Advanced wake word detection loop started")
        consecutive_errors = 0
        max_consecutive_errors = 3
        
        while True:
            if not self.wake_word_active:
                time.sleep(0.5)
                continue
                
            try:
                # Create fresh recognizer instance
                recognizer = sr.Recognizer()
                recognizer.energy_threshold = 300
                recognizer.dynamic_energy_threshold = True
                recognizer.pause_threshold = 0.5
                
                with sr.Microphone(sample_rate=self.sample_rate) as source:
                    recognizer.adjust_for_ambient_noise(source, duration=0.1)
                    # Shorter listening for better responsiveness
                    audio = recognizer.listen(source, timeout=2, phrase_time_limit=3)
                
                consecutive_errors = 0
                
                # Fast wake word detection with Google (fallback to HF)
                try:
                    text = recognizer.recognize_google(audio, language='en-US').lower()
                    print(f"🎤 Wake detection heard: '{text}'")
                    self.check_wake_word(text)
                except (sr.UnknownValueError, sr.RequestError):
                    # Fallback to local model for wake word
                    try:
                        if self.stt_pipeline:
                            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                                temp_file.write(audio.get_wav_data())
                                temp_path = temp_file.name
                            
                            result = self.stt_pipeline(temp_path)
                            text = result["text"].lower()
                            os.unlink(temp_path)
                            print(f"🎤 HF Wake detection: '{text}'")
                            self.check_wake_word(text)
                    except Exception as hf_e:
                        print(f"HF wake word error: {hf_e}")
                        
            except sr.WaitTimeoutError:
                pass  # Normal - no audio detected
            except Exception as e:
                consecutive_errors += 1
                print(f"Wake word error (attempt {consecutive_errors}): {e}")
                if consecutive_errors >= max_consecutive_errors:
                    print("❌ Disabling wake word due to errors")
                    self.wake_word_active = False
                    self.root.after(0, self.update_wake_word_ui_error)
                    break
                time.sleep(1)
    
    def check_wake_word(self, text):
        """Check if wake word was detected"""
        for wake_word in self.wake_words:
            if wake_word in text:
                self.wake_word_detected()
                break
    
    def wake_word_detected(self):
        """Handle wake word detection with interruption"""
        if not self.is_listening:
            print("🎯 Wake word detected! Processing...")
            
            # Interrupt any ongoing speech
            self.interrupt_speech()
            
            self.root.after(0, lambda: self.log_message("🎯 Wake word detected! Listening...", "SYSTEM"))
            
            # Quick acknowledgment
            self.speak_interruptible("Yes?")
            
            # Set listening state
            self.is_listening = True
            self.root.after(0, lambda: self.voice_button.configure(text="🔴 Stop"))
            self.root.after(0, lambda: self.update_status("Wake word activated - Listening..."))
            
            # Use streaming recognition for the command
            threading.Thread(target=self.post_wake_word_stream_listen, daemon=True).start()
    
    def post_wake_word_stream_listen(self):
        """Listen for command with streaming recognition"""
        try:
            print("🎙️ Starting streaming command recognition...")
            transcript = self.stream_audio_recognition(duration=8)
            
            if transcript and len(transcript.strip()) > 2:
                print(f"📝 Streaming command: '{transcript}'")
                self.root.after(0, lambda: self.log_message(f"[Wake+Stream] {transcript}", "USER"))
                self.handle_user_input(transcript)
            else:
                self.speak_interruptible("Sorry, I didn't understand that.")
                self.root.after(0, lambda: self.log_message("Could not understand streaming command", "SYSTEM"))
                
        except Exception as e:
            print(f"Streaming command error: {e}")
            self.root.after(0, lambda: self.log_message(f"Streaming error: {e}", "SYSTEM"))
        finally:
            # Reset listening state
            self.is_listening = False
            self.root.after(0, lambda: self.voice_button.configure(text="🎤 Voice"))
            self.root.after(0, lambda: self.update_status("Ready - Wake word active" if self.wake_word_active else "Ready"))
    
    def setup_tts(self):
        """Setup Coqui TTS"""
        try:
            from TTS.api import TTS
            
            # List available models
            print("📥 Loading Coqui TTS model...")
            
            # Use a fast, high-quality English model
            self.tts_model = TTS(model_name="tts_models/en/ljspeech/glow-tts", progress_bar=False)
            
            self.log_message("✅ Coqui TTS initialized (Glow-TTS)")
            self.update_tts_status("Ready")
            
        except Exception as e:
            self.log_message(f"❌ Coqui TTS error: {str(e)}")
            self.log_message("📝 Install with: pip install TTS", "SYSTEM")
            # Fallback to pyttsx3
            try:
                import pyttsx3
                self.tts_fallback = pyttsx3.init()
                self.tts_fallback.setProperty('rate', 200)
                self.tts_fallback.setProperty('volume', 0.9)
                self.tts_model = None
                self.log_message("✅ Fallback TTS (pyttsx3) initialized")
            except Exception as fallback_e:
                self.log_message(f"❌ Fallback TTS error: {fallback_e}")
    
    def speak_interruptible(self, text):
        """Speak with interruption capability"""
        # Stop any ongoing speech
        self.interrupt_speech()
        
        self.stop_speaking = False
        self.is_speaking = True
        self.update_tts_status("Speaking...")
        
        def speak_thread():
            try:
                if self.tts_model and not self.stop_speaking:
                    # Use Coqui TTS
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                        self.tts_model.tts_to_file(text=text, file_path=temp_file.name)
                        
                        if not self.stop_speaking:
                            # Play audio with interruption capability
                            self.play_audio_interruptible(temp_file.name)
                        
                        os.unlink(temp_file.name)
                        
                elif hasattr(self, 'tts_fallback') and not self.stop_speaking:
                    # Fallback TTS
                    self.tts_fallback.say(text)
                    self.tts_fallback.runAndWait()
                    
            except Exception as e:
                print(f"TTS Error: {e}")
            finally:
                self.is_speaking = False
                self.update_tts_status("Ready")
        
        self.tts_thread = threading.Thread(target=speak_thread, daemon=True)
        self.tts_thread.start()
    
    def play_audio_interruptible(self, audio_file):
        """Play audio file with interruption capability"""
        try:
            import pygame
            pygame.mixer.init()
            
            sound = pygame.mixer.Sound(audio_file)
            sound.play()
            
            # Wait for completion or interruption
            while pygame.mixer.get_busy() and not self.stop_speaking:
                time.sleep(0.1)
                
            if self.stop_speaking:
                pygame.mixer.stop()
                
        except Exception as e:
            print(f"Audio playback error: {e}")
            # Fallback: just wait a bit
            time.sleep(len(audio_file) * 0.1)
    
    def interrupt_speech(self):
        """Interrupt ongoing speech"""
        if self.is_speaking:
            print("🛑 Interrupting speech...")
            self.stop_speaking = True
            
            # Stop pygame mixer if running
            try:
                import pygame
                pygame.mixer.stop()
            except:
                pass
            
            # Stop pyttsx3 if running
            try:
                if hasattr(self, 'tts_fallback'):
                    self.tts_fallback.stop()
            except:
                pass
            
            self.is_speaking = False
            self.update_tts_status("Interrupted")
            self.log_message("🛑 Speech interrupted", "SYSTEM")
    
    def speak(self, text):
        """Legacy speak method - now uses interruptible speech"""
        self.speak_interruptible(text)
    
    def update_vad_status(self, status):
        """Update VAD status indicator"""
        colors = {"Ready": "#00ff00", "Listening...": "#ffff00", "🎤 Voice detected": "#00d4ff", "Processing...": "#ff9500"}
        color = colors.get(status, "#ffffff")
        self.vad_status.configure(text=f"🎙️ VAD: {status}", fg=color)
        self.root.update()
    
    def update_tts_status(self, status):
        """Update TTS status indicator"""
        colors = {"Ready": "#00ff00", "Speaking...": "#00d4ff", "Interrupted": "#ff6b6b"}
        color = colors.get(status, "#ffffff")
        self.tts_status.configure(text=f"🔊 TTS: {status}", fg=color)
        self.root.update()
    
    def get_ollama_response(self, prompt):
        """Get response from Ollama"""
        try:
            context = "\n".join([f"{msg['role']}: {msg['content']}" 
                               for msg in self.conversation_history[-5:]])
            
            full_prompt = f"""You are Jarvis, an advanced AI assistant with voice capabilities. You help with tasks, answer questions, and control the computer.

Context: {context}
Request: {prompt}

Respond helpfully and concisely. Keep responses under 100 words for better voice interaction."""
            
            payload = {
                "model": self.model_name,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "max_tokens": 300
                }
            }
            
            response = requests.post(self.ollama_url, json=payload, timeout=30)
            
            if response.status_code == 200:
                return response.json().get('response', 'Sorry, no response received.')
            else:
                return f"Error: HTTP {response.status_code}"
                
        except Exception as e:
            return f"Connection error: {str(e)}"
    
    def process_command(self, command):
        """Process system commands"""
        command_lower = command.lower()
        
        if "system info" in command_lower or "system status" in command_lower:
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            return f"CPU: {cpu_percent}%, Memory: {memory.percent}% used, Disk: {disk.percent}% used"
        
        elif "open" in command_lower:
            if "browser" in command_lower:
                webbrowser.open("https://www.google.com")
                return "Opening browser"
            elif "notepad" in command_lower and os.name == 'nt':
                subprocess.Popen(['notepad.exe'])
                return "Opening Notepad"
            elif "calculator" in command_lower and os.name == 'nt':
                subprocess.Popen(['calc.exe'])
                return "Opening Calculator"
        
        elif "time" in command_lower or "date" in command_lower:
            now = datetime.now()
            return f"It's {now.strftime('%I:%M %p on %B %d, %Y')}"
        
        elif "stop talking" in command_lower or "be quiet" in command_lower:
            self.interrupt_speech()
            return "Speech interrupted"
        
        return None
    
    def handle_user_input(self, user_input):
        """Handle user input and generate response"""
        if not user_input.strip():
            return
            
        self.log_message(user_input, "USER")
        self.update_status("Processing...")
        
        self.conversation_history.append({"role": "user", "content": user_input})
        
        # Check for system commands first
        system_response = self.process_command(user_input)
        if system_response:
            self.log_message(system_response, "JARVIS")
            self.speak_interruptible(system_response)
            self.conversation_history.append({"role": "assistant", "content": system_response})
        else:
            # Get AI response
            ai_response = self.get_ollama_response(user_input)
            self.log_message(ai_response, "JARVIS")
            self.speak_interruptible(ai_response)
            self.conversation_history.append({"role": "assistant", "content": ai_response})
        
        # Limit conversation history
        if len(self.conversation_history) > 20:
            self.conversation_history = self.conversation_history[-20:]
            
        self.update_status("Ready - Wake word active" if self.wake_word_active else "Ready")
    
    def handle_text_input(self, event=None):
        """Handle text input"""
        user_input = self.text_input.get()
        self.text_input.delete(0, tk.END)
        
        if user_input:
            threading.Thread(target=self.handle_user_input, args=(user_input,), daemon=True).start()
    
    def toggle_voice_input(self):
        """Toggle manual voice input with streaming"""
        if not self.is_listening:
            self.is_listening = True
            self.voice_button.configure(text="🔴 Stop")
            threading.Thread(target=self.manual_voice_input, daemon=True).start()
        else:
            self.is_listening = False
            self.voice_button.configure(text="🎤 Voice")
            self.update_status("Voice input stopped")
    
    def manual_voice_input(self):
        """Manual voice input with streaming"""
        transcript = self.stream_audio_recognition(duration=10)
        
        if transcript and transcript.strip():
            self.log_message(f"[Streaming Voice] {transcript}", "USER")
            self.handle_user_input(transcript)
        else:
            self.update_status("No speech detected")
        
        # Reset button state
        self.is_listening = False
        self.root.after(0, lambda: self.voice_button.configure(text="🎤 Voice"))
    
    def toggle_wake_word(self):
        """Toggle wake word detection"""
        self.wake_word_active = not self.wake_word_active
        
        if self.wake_word_active: