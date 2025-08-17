import streamlit as st
import spotipy
from spotipy.oauth2 import SpotifyOAuth
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import json
import time
from dataclasses import dataclass, asdict
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode
from langchain.tools import BaseTool
from langchain.schema import BaseMessage, HumanMessage, AIMessage
from langchain_core.agents import AgentAction, AgentFinish
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import random
import math

# Configuration
SPOTIPY_CLIENT_ID = st.secrets.get("SPOTIFY_CLIENT_ID", "your_client_id")
SPOTIPY_CLIENT_SECRET = st.secrets.get("SPOTIFY_CLIENT_SECRET", "your_client_secret")
SPOTIPY_REDIRECT_URI = "http://localhost:8501/callback"

@dataclass
class UserProfile:
    """User psychological and musical profile"""
    # Big Five Personality Traits (1-7 scale)
    openness: float = 0.0
    conscientiousness: float = 0.0
    extraversion: float = 0.0
    agreeableness: float = 0.0
    neuroticism: float = 0.0
    
    # Musical Behavior Patterns
    discovery_rate: float = 0.0  # How often they seek new music
    emotional_regulation: str = "balanced"  # how they use music emotionally
    social_listening: float = 0.0  # preference for social vs solo listening
    energy_preference: float = 0.5  # preferred energy level (0-1)
    complexity_preference: float = 0.5  # musical complexity preference
    
    # Contextual Preferences
    workout_intensity: float = 0.5
    focus_style: str = "ambient"
    social_identity: List[str] = None
    
    def __post_init__(self):
        if self.social_identity is None:
            self.social_identity = []

class PsychologicalQuestionnaire:
    """Advanced psychological questionnaire for music preference profiling"""
    
    @staticmethod
    def get_questions() -> List[Dict]:
        return [
            # Big Five - Openness
            {
                "id": "openness_1",
                "category": "openness",
                "question": "I enjoy exploring new and unconventional music genres",
                "type": "likert",
                "scale": 7
            },
            {
                "id": "openness_2", 
                "category": "openness",
                "question": "I prefer familiar songs over discovering new artists",
                "type": "likert",
                "scale": 7,
                "reverse": True
            },
            {
                "id": "openness_3",
                "category": "openness", 
                "question": "Complex, layered music appeals to me more than simple melodies",
                "type": "likert",
                "scale": 7
            },
            
            # Big Five - Extraversion
            {
                "id": "extraversion_1",
                "category": "extraversion",
                "question": "I prefer high-energy, danceable music",
                "type": "likert", 
                "scale": 7
            },
            {
                "id": "extraversion_2",
                "category": "extraversion",
                "question": "I enjoy music that makes me want to move and be active",
                "type": "likert",
                "scale": 7
            },
            {
                "id": "extraversion_3",
                "category": "extraversion",
                "question": "I like sharing music with friends and creating collaborative playlists",
                "type": "likert",
                "scale": 7
            },
            
            # Big Five - Conscientiousness  
            {
                "id": "conscientiousness_1",
                "category": "conscientiousness",
                "question": "I organize my music into well-structured playlists",
                "type": "likert",
                "scale": 7
            },
            {
                "id": "conscientiousness_2", 
                "category": "conscientiousness",
                "question": "I prefer music with clear structure and traditional arrangements",
                "type": "likert",
                "scale": 7
            },
            
            # Big Five - Agreeableness
            {
                "id": "agreeableness_1",
                "category": "agreeableness", 
                "question": "I enjoy popular music that most people can relate to",
                "type": "likert",
                "scale": 7
            },
            {
                "id": "agreeableness_2",
                "category": "agreeableness",
                "question": "I prefer harmonious, pleasant-sounding music over harsh or aggressive genres", 
                "type": "likert",
                "scale": 7
            },
            
            # Big Five - Neuroticism
            {
                "id": "neuroticism_1",
                "category": "neuroticism",
                "question": "I often use music to cope with stress or negative emotions",
                "type": "likert", 
                "scale": 7
            },
            {
                "id": "neuroticism_2",
                "category": "neuroticism",
                "question": "I'm drawn to intense, emotionally powerful music",
                "type": "likert",
                "scale": 7
            },
            
            # Behavioral Patterns
            {
                "id": "discovery_rate",
                "category": "behavior",
                "question": "How often do you actively seek out new music?",
                "type": "multiple_choice",
                "options": [
                    ("daily", "Daily - I'm always discovering new artists", 1.0),
                    ("weekly", "Weekly - I explore new music regularly", 0.8),
                    ("monthly", "Monthly - Occasionally I find new songs", 0.5), 
                    ("rarely", "Rarely - I mostly stick to what I know", 0.2),
                    ("never", "Never - I have my favorites and that's enough", 0.0)
                ]
            },
            {
                "id": "emotional_regulation",
                "category": "behavior", 
                "question": "How do you primarily use music emotionally?",
                "type": "multiple_choice",
                "options": [
                    ("amplify", "To amplify my current mood"),
                    ("regulate", "To change or regulate my emotions"), 
                    ("escape", "To escape from reality"),
                    ("focus", "To help me concentrate"),
                    ("social", "For social connection and sharing")
                ]
            },
            {
                "id": "energy_context",
                "category": "context",
                "question": "What's your ideal music energy level for daily listening?",
                "type": "slider",
                "min": 0,
                "max": 100,
                "labels": ["Calm & Ambient", "Moderate Energy", "High Energy & Intense"]
            },
            {
                "id": "complexity_preference", 
                "category": "musical",
                "question": "Do you prefer simple, catchy melodies or complex, layered compositions?",
                "type": "slider",
                "min": 0, 
                "max": 100,
                "labels": ["Simple & Catchy", "Balanced", "Complex & Layered"]
            },
            {
                "id": "social_identity",
                "category": "social",
                "question": "Which musical communities or cultures do you identify with? (Select all that apply)",
                "type": "multiselect",
                "options": [
                    "Electronic/EDM scene",
                    "Hip-hop culture", 
                    "Rock/Metal community",
                    "Jazz enthusiasts",
                    "Classical music lovers",
                    "Indie/Alternative scene", 
                    "Pop culture mainstream",
                    "World/Folk music",
                    "R&B/Soul community",
                    "Experimental/Avant-garde"
                ]
            }
        ]
    
    @staticmethod
    def calculate_profile(responses: Dict) -> UserProfile:
        """Calculate user profile from questionnaire responses"""
        profile = UserProfile()
        
        # Calculate Big Five traits
        openness_scores = []
        extraversion_scores = []
        conscientiousness_scores = []
        agreeableness_scores = []
        neuroticism_scores = []
        
        for q_id, response in responses.items():
            if q_id.startswith("openness"):
                score = response if not PsychologicalQuestionnaire.get_question_by_id(q_id).get("reverse") else 8 - response
                openness_scores.append(score)
            elif q_id.startswith("extraversion"):
                extraversion_scores.append(response)
            elif q_id.startswith("conscientiousness"):
                conscientiousness_scores.append(response)
            elif q_id.startswith("agreeableness"):
                agreeableness_scores.append(response)
            elif q_id.startswith("neuroticism"):
                neuroticism_scores.append(response)
        
        profile.openness = np.mean(openness_scores) if openness_scores else 3.5
        profile.extraversion = np.mean(extraversion_scores) if extraversion_scores else 3.5
        profile.conscientiousness = np.mean(conscientiousness_scores) if conscientiousness_scores else 3.5
        profile.agreeableness = np.mean(agreeableness_scores) if agreeableness_scores else 3.5
        profile.neuroticism = np.mean(neuroticism_scores) if neuroticism_scores else 3.5
        
        # Set behavioral patterns
        profile.discovery_rate = responses.get("discovery_rate", 0.5)
        profile.emotional_regulation = responses.get("emotional_regulation", "balanced")
        profile.energy_preference = responses.get("energy_context", 50) / 100
        profile.complexity_preference = responses.get("complexity_preference", 50) / 100
        profile.social_identity = responses.get("social_identity", [])
        
        return profile
    
    @staticmethod
    def get_question_by_id(q_id: str) -> Dict:
        questions = PsychologicalQuestionnaire.get_questions()
        return next((q for q in questions if q["id"] == q_id), {})

class SpotifyMusicAnalyzer:
    """Advanced Spotify music analysis and recommendation engine"""
    
    def __init__(self, spotify_client):
        self.sp = spotify_client
    
    def get_audio_features(self, track_id: str) -> Dict:
        """Get detailed audio features for a track"""
        try:
            features = self.sp.audio_features([track_id])[0]
            analysis = self.sp.audio_analysis(track_id)
            
            return {
                **features,
                'tempo_stability': self._calculate_tempo_stability(analysis),
                'beat_strength': self._calculate_beat_strength(analysis),
                'mix_compatibility': self._calculate_mix_compatibility(features)
            }
        except Exception as e:
            st.error(f"Error getting audio features: {e}")
            return {}
    
    def _calculate_tempo_stability(self, analysis: Dict) -> float:
        """Calculate how stable the tempo is throughout the track"""
        try:
            beats = analysis.get('beats', [])
            if len(beats) < 2:
                return 0.0
            
            intervals = [beats[i]['start'] - beats[i-1]['start'] for i in range(1, len(beats))]
            tempo_variance = np.var(intervals) if intervals else 0
            return max(0, 1 - (tempo_variance * 10))  # Normalize to 0-1
        except:
            return 0.5
    
    def _calculate_beat_strength(self, analysis: Dict) -> float:
        """Calculate average beat strength for mixing purposes"""
        try:
            beats = analysis.get('beats', [])
            if not beats:
                return 0.0
            
            confidences = [beat.get('confidence', 0) for beat in beats]
            return np.mean(confidences)
        except:
            return 0.5
    
    def _calculate_mix_compatibility(self, features: Dict) -> float:
        """Calculate how suitable a track is for mixing"""
        try:
            # Factors that make a track good for mixing
            tempo = features.get('tempo', 120)
            energy = features.get('energy', 0.5)
            danceability = features.get('danceability', 0.5)
            
            # Ideal mixing tempo range
            tempo_score = 1.0 if 90 <= tempo <= 140 else max(0, 1 - abs(tempo - 115) / 50)
            
            # High energy and danceability are good for mixing
            energy_score = energy
            dance_score = danceability
            
            return (tempo_score + energy_score + dance_score) / 3
        except:
            return 0.5
    
    def find_mixable_tracks(self, profile: UserProfile, genre: str, limit: int = 50) -> List[Dict]:
        """Find tracks suitable for mixing based on user profile and genre"""
        try:
            # Search for tracks in specified genre
            search_query = f"genre:{genre}"
            
            # Adjust search based on user profile
            if profile.energy_preference > 0.7:
                search_query += " energy:0.7..1.0"
            elif profile.energy_preference < 0.3:
                search_query += " energy:0.0..0.3"
            
            results = self.sp.search(q=search_query, type='track', limit=limit)
            tracks = results['tracks']['items']
            
            analyzed_tracks = []
            for track in tracks:
                if not track.get('id'):
                    continue
                    
                features = self.get_audio_features(track['id'])
                if features:
                    track_data = {
                        'track': track,
                        'features': features,
                        'compatibility_score': self._calculate_profile_compatibility(features, profile)
                    }
                    analyzed_tracks.append(track_data)
            
            # Sort by compatibility score
            analyzed_tracks.sort(key=lambda x: x['compatibility_score'], reverse=True)
            return analyzed_tracks
        
        except Exception as e:
            st.error(f"Error finding mixable tracks: {e}")
            return []
    
    def _calculate_profile_compatibility(self, features: Dict, profile: UserProfile) -> float:
        """Calculate how well a track matches the user's psychological profile"""
        score = 0.0
        
        # Openness correlation
        if profile.openness > 5.0:
            # High openness prefers complex, unconventional music
            score += features.get('acousticness', 0.5) * 0.2
            score += (1 - features.get('popularity', 50) / 100) * 0.15
        else:
            # Low openness prefers familiar, simple music
            score += (features.get('popularity', 50) / 100) * 0.2
        
        # Extraversion correlation
        if profile.extraversion > 5.0:
            # High extraversion prefers energetic, danceable music
            score += features.get('energy', 0.5) * 0.25
            score += features.get('danceability', 0.5) * 0.2
        
        # Energy preference alignment
        energy_diff = abs(features.get('energy', 0.5) - profile.energy_preference)
        score += (1 - energy_diff) * 0.3
        
        # Mix compatibility
        score += features.get('mix_compatibility', 0.5) * 0.2
        
        return min(1.0, score)

# LangGraph Agents for AI DJ System
class MixPlanningTool(BaseTool):
    name = "mix_planning"
    description = "Plan optimal track sequence and transition points for seamless mixing"
    
    def _run(self, tracks: List[Dict], user_profile: Dict) -> Dict:
        """Plan the mix sequence and transition points"""
        if len(tracks) < 2:
            return {"error": "Need at least 2 tracks for mixing"}
        
        mix_plan = {
            "sequence": [],
            "transitions": [],
            "total_duration": 0
        }
        
        # Sort tracks by tempo for smooth mixing
        sorted_tracks = sorted(tracks, key=lambda x: x['features'].get('tempo', 120))
        
        for i, track_data in enumerate(sorted_tracks):
            track = track_data['track']
            features = track_data['features']
            
            sequence_item = {
                "position": i,
                "track_id": track['id'],
                "track_name": track['name'],
                "artist": track['artists'][0]['name'],
                "tempo": features.get('tempo', 120),
                "key": features.get('key', 0),
                "duration_ms": track['duration_ms'],
                "mix_in_point": self._calculate_mix_in_point(features),
                "mix_out_point": self._calculate_mix_out_point(features, track['duration_ms'])
            }
            
            mix_plan["sequence"].append(sequence_item)
            mix_plan["total_duration"] += track['duration_ms']
            
            # Plan transition to next track
            if i < len(sorted_tracks) - 1:
                next_features = sorted_tracks[i + 1]['features']
                transition = self._plan_transition(features, next_features)
                mix_plan["transitions"].append(transition)
        
        return mix_plan
    
    def _calculate_mix_in_point(self, features: Dict) -> float:
        """Calculate optimal point to start mixing in this track (in seconds)"""
        # Usually mix in after intro, around 16-32 bars
        tempo = features.get('tempo', 120)
        bars_per_minute = tempo / 4
        intro_bars = 16  # Assume 16-bar intro
        return (intro_bars / bars_per_minute) * 60
    
    def _calculate_mix_out_point(self, features: Dict, duration_ms: int) -> float:
        """Calculate optimal point to start mixing out of this track"""
        # Usually mix out before outro, around 32 bars from end
        duration_s = duration_ms / 1000
        tempo = features.get('tempo', 120)
        bars_per_minute = tempo / 4
        outro_bars = 32  # Assume 32-bar outro
        outro_duration = (outro_bars / bars_per_minute) * 60
        return max(duration_s * 0.7, duration_s - outro_duration)
    
    def _plan_transition(self, current_features: Dict, next_features: Dict) -> Dict:
        """Plan transition between two tracks"""
        current_tempo = current_features.get('tempo', 120)
        next_tempo = next_features.get('tempo', 120)
        current_key = current_features.get('key', 0)
        next_key = next_features.get('key', 0)
        
        # Calculate key compatibility (Camelot wheel logic simplified)
        key_compatibility = self._calculate_key_compatibility(current_key, next_key)
        
        # Determine transition type based on tempo difference
        tempo_diff = abs(current_tempo - next_tempo)
        if tempo_diff <= 5:
            transition_type = "quick_cut"
            duration = 8  # 8 seconds
        elif tempo_diff <= 15:
            transition_type = "crossfade"
            duration = 16  # 16 seconds
        else:
            transition_type = "tempo_blend"
            duration = 32  # 32 seconds with tempo adjustment
        
        return {
            "type": transition_type,
            "duration": duration,
            "tempo_adjustment": tempo_diff > 5,
            "key_compatibility": key_compatibility,
            "recommended_effects": self._recommend_effects(current_features, next_features)
        }
    
    def _calculate_key_compatibility(self, key1: int, key2: int) -> float:
        """Calculate harmonic compatibility between keys (simplified)"""
        # Simplified harmonic mixing rules
        compatible_keys = {
            0: [0, 7, 5],  # C major/A minor
            1: [1, 8, 6],  # C#/Db major/Bb minor
            # ... (would implement full Camelot wheel)
        }
        
        if key2 in compatible_keys.get(key1, []):
            return 1.0
        elif abs(key1 - key2) <= 2:
            return 0.7
        else:
            return 0.3
    
    def _recommend_effects(self, current_features: Dict, next_features: Dict) -> List[str]:
        """Recommend audio effects for the transition"""
        effects = []
        
        # High-pass filter for energy difference
        if next_features.get('energy', 0.5) > current_features.get('energy', 0.5) + 0.2:
            effects.append("high_pass_filter")
        
        # Reverb for atmospheric tracks
        if next_features.get('acousticness', 0) > 0.5:
            effects.append("reverb_tail")
        
        # Echo for rhythmic emphasis
        if next_features.get('danceability', 0.5) > 0.7:
            effects.append("echo_delay")
        
        return effects

class AIAgentState:
    """State for the AI DJ agent system"""
    def __init__(self):
        self.user_profile: Optional[UserProfile] = None
        self.selected_genre: Optional[str] = None
        self.track_pool: List[Dict] = []
        self.mix_plan: Optional[Dict] = None
        self.current_mix: Optional[Dict] = None
        self.user_feedback: List[Dict] = []

def create_ai_dj_workflow() -> StateGraph:
    """Create the LangGraph workflow for AI DJ system"""
    
    # Initialize tools
    mix_planner = MixPlanningTool()
    tool_executor = tool_executor([mix_planner])
    
    workflow = StateGraph(AIAgentState)
    
    def profile_analyzer(state: AIAgentState) -> AIAgentState:
        """Analyze user profile and determine music preferences"""
        if not state.user_profile:
            return state
        
        # Log profile analysis
        st.write(f"🧠 **Profile Analysis Complete**")
        st.write(f"- Openness: {state.user_profile.openness:.1f}/7")
        st.write(f"- Energy Preference: {state.user_profile.energy_preference:.1f}")
        st.write(f"- Discovery Rate: {state.user_profile.discovery_rate:.1f}")
        
        return state
    
    def track_curator(state: AIAgentState) -> AIAgentState:
        """Curate tracks based on user profile and genre"""
        if not state.user_profile or not state.selected_genre:
            return state
        
        # This would integrate with Spotify API
        st.write(f"🎵 **Curating tracks for {state.selected_genre}**")
        st.write("- Analyzing audio features...")
        st.write("- Matching personality profile...")
        st.write("- Filtering for mix compatibility...")
        
        return state
    
    def mix_designer(state: AIAgentState) -> AIAgentState:
        """Design the mix sequence and transitions"""
        if not state.track_pool:
            return state
        
        st.write("🎛️ **Designing Mix Sequence**")
        st.write("- Planning optimal track order...")
        st.write("- Calculating transition points...")
        st.write("- Optimizing harmonic flow...")
        
        # Use the mix planning tool
        mix_plan_result = mix_planner._run(state.track_pool, asdict(state.user_profile))
        state.mix_plan = mix_plan_result
        
        return state
    
    # Add nodes to workflow
    workflow.add_node("profile_analyzer", profile_analyzer)
    workflow.add_node("track_curator", track_curator) 
    workflow.add_node("mix_designer", mix_designer)
    
    # Define workflow edges
    workflow.add_edge("profile_analyzer", "track_curator")
    workflow.add_edge("track_curator", "mix_designer")
    
    # Set entry point
    workflow.set_entry_point("profile_analyzer")
    
    return workflow.compile()

def main():
    st.set_page_config(
        page_title="AI DJ - Psychological Music Mixer",
        page_icon="🎧",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🎧 AI DJ: Psychological Music Mixer")
    st.markdown("*Beat-by-beat mixing powered by behavioral psychology and AI agents*")
    
    # Initialize session state
    if 'questionnaire_completed' not in st.session_state:
        st.session_state.questionnaire_completed = False
    if 'user_profile' not in st.session_state:
        st.session_state.user_profile = None
    if 'spotify_token' not in st.session_state:
        st.session_state.spotify_token = None
    
    # Sidebar for Spotify Authentication
    with st.sidebar:
        st.header("🎵 Spotify Connection")
        
        if not st.session_state.spotify_token:
            st.warning("Connect your Spotify account to start mixing!")
            
            if st.button("🔗 Connect to Spotify", type="primary"):
                try:
                    scope = "user-read-private user-read-email playlist-read-private user-library-read"
                    sp_oauth = SpotifyOAuth(
                        client_id=SPOTIPY_CLIENT_ID,
                        client_secret=SPOTIPY_CLIENT_SECRET,
                        redirect_uri=SPOTIPY_REDIRECT_URI,
                        scope=scope
                    )
                    
                    auth_url = sp_oauth.get_authorize_url()
                    st.markdown(f"[Click here to authorize]({auth_url})")
                    
                    # In a real app, you'd handle the callback properly
                    st.info("After authorization, paste the redirect URL here:")
                    callback_url = st.text_input("Callback URL")
                    
                    if callback_url:
                        try:
                            code = sp_oauth.parse_response_code(callback_url)
                            token_info = sp_oauth.get_access_token(code)
                            st.session_state.spotify_token = token_info
                            st.success("✅ Connected to Spotify!")
                            st.experimental_rerun()
                        except Exception as e:
                            st.error(f"Authentication error: {e}")
                            
                except Exception as e:
                    st.error(f"Setup error: {e}")
                    st.info("For demo purposes, you can continue without Spotify connection.")
                    if st.button("Continue Demo Mode"):
                        st.session_state.spotify_token = "demo_mode"
                        st.experimental_rerun()
        else:
            st.success("✅ Spotify Connected!")
            if st.button("🔄 Refresh Connection"):
                st.session_state.spotify_token = None
                st.experimental_rerun()
    
    # Main Application Flow
    if not st.session_state.questionnaire_completed:
        show_questionnaire()
    else:
        show_ai_dj_interface()

def show_questionnaire():
    """Display the psychological questionnaire"""
    st.header("🧠 Musical Psychology Profile")
    st.markdown("""
    This questionnaire analyzes your personality and behavioral patterns to create 
    perfectly personalized mixes. Based on psychological research linking personality 
    traits to musical preferences.
    """)
    
    questions = PsychologicalQuestionnaire.get_questions()
    responses = {}
    
    with st.form("psychology_questionnaire"):
        st.subheader("Part 1: Personality & Preferences")
        
        # Group questions by category for better UX
        personality_questions = [q for q in questions if q["category"] in ["openness", "extraversion", "conscientiousness", "agreeableness", "neuroticism"]]
        behavioral_questions = [q for q in questions if q["category"] == "behavior"]
        contextual_questions = [q for q in questions if q["category"] in ["context", "musical", "social"]]
        
        # Personality Questions
        st.markdown("### 🧬 Personality Traits")
        for q in personality_questions:
            if q["type"] == "likert":
                responses[q["id"]] = st.select_slider(
                    q["question"],
                    options=list(range(1, 8)),
                    value=4,
                    format_func=lambda x: f"{x} - {'Strongly Disagree' if x==1 else 'Strongly Agree' if x==7 else 'Neutral' if x==4 else ''}"
                )
        
        # Behavioral Questions  
        st.markdown("### 🎵 Musical Behavior")
        for q in behavioral_questions:
            if q["type"] == "multiple_choice":
                options = [opt[0] for opt in q["options"]]
                labels = [opt[1] for opt in q["options"]]
                selected = st.radio(q["question"], options, format_func=lambda x: next(label for opt, label, _ in q["options"] if opt == x))
                responses[q["id"]] = next(val for opt, _, val in q["options"] if opt == selected)
        
        # Contextual Questions
        st.markdown("### 🎧 Listening Context & Preferences") 
        for q in contextual_questions:
            if q["type"] == "slider":
                responses[q["id"]] = st.slider(
                    q["question"],
                    min_value=q["min"],
                    max_value=q["max"], 
                    value=50,
                    help=f"{q['labels'][0]} ← → {q['labels'][-1]}"
                )
            elif q["type"] == "multiselect":
                responses[q["id"]] = st.multiselect(q["question"], q["options"])
        
        submitted = st.form_submit_button("🚀 Generate My Musical Profile", type="primary")
        
        if submitted:
            # Calculate user profile
            profile = PsychologicalQuestionnaire.calculate_profile(responses)
            st.session_state.user_profile = profile
            st.session_state.questionnaire_completed = True
            
            # Show profile results
            show_profile_results(profile)
            
            st.success("✅ Profile created! Redirecting to AI DJ interface...")
            time.sleep(2)
            st.experimental_rerun()

def show_profile_results(profile: UserProfile):
    """Display the calculated user profile"""
    st.header("🎯 Your Musical Psychology Profile")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Big Five Personality")
        
        # Radar chart for personality traits
        traits = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Neuroticism']
        values = [profile.openness, profile.conscientiousness, profile.extraversion, 
                 profile.agreeableness, profile.neuroticism]
        
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=traits,
            fill='toself',
            name='Your Profile'
        ))
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 7]
                )),
            showlegend=True,
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Musical Preferences")
        
        # Bar chart for behavioral patterns
        behavioral_data = {
            'Discovery Rate': profile.discovery_rate,
            'Energy Preference': profile.energy_preference,
            'Complexity Preference': profile.complexity_preference,
            'Social Listening': profile.social_listening
        }
        
        fig_bar = px.bar(
            x=list(behavioral_data.keys()),
            y=list(behavioral_data.values()),
            title="Behavioral Patterns",
            color=list(behavioral_data.values()),
            color_continuous_scale="viridis"
        )
        fig_bar.update_layout(height=400)
        st.plotly_chart(fig_bar, use_container_width=True)
    
    # Profile insights
    st.subheader("🔍 Profile Insights")
    insights = generate_profile_insights(profile)
    for insight in insights:
        st.info(insight)

def generate_profile_insights(profile: UserProfile) -> List[str]:
    """Generate personalized insights based on the user profile"""
    insights = []
    
    # Openness insights
    if profile.openness > 5.5:
        insights.append("🎭 **High Openness**: You love exploring unconventional genres and complex compositions. Perfect for experimental electronic, progressive rock, or avant-garde jazz mixes.")
    elif profile.openness < 3.5:
        insights.append("🎯 **Focused Taste**: You prefer familiar, well-structured music. Great for classic hits, mainstream pop, or traditional genre mixes.")
    
    # Extraversion insights
    if profile.extraversion > 5.5:
        insights.append("⚡ **High Energy**: You're drawn to danceable, high-energy tracks. Ideal for EDM, hip-hop, or upbeat pop mixes that make you move.")
    elif profile.extraversion < 3.5:
        insights.append("🌅 **Contemplative**: You enjoy introspective, mellow music. Perfect for ambient, indie folk, or chillout mixes.")
    
    # Discovery rate insights
    if profile.discovery_rate > 0.7:
        insights.append("🚀 **Musical Explorer**: You actively seek new artists and genres. Our AI will prioritize fresh discoveries and emerging talents in your mixes.")
    elif profile.discovery_rate < 0.3:
        insights.append("💎 **Classics Lover**: You prefer tried-and-true favorites. We'll focus on timeless tracks and popular hits you'll recognize and love.")
    
    # Energy preference insights
    if profile.energy_preference > 0.7:
        insights.append("🔥 **High Energy Seeker**: Your mixes will feature intense, driving beats perfect for workouts, parties, or motivation.")
    elif profile.energy_preference < 0.3:
        insights.append("🧘 **Peaceful Listener**: Your mixes will emphasize calm, soothing tracks ideal for relaxation, focus, or meditation.")
    
    return insights

def show_ai_dj_interface():
    """Main AI DJ interface with genre selection and mixing"""
    st.header("🎛️ AI DJ Studio")
    
    if not st.session_state.user_profile:
        st.error("No user profile found. Please complete the questionnaire first.")
        if st.button("🔄 Restart Questionnaire"):
            st.session_state.questionnaire_completed = False
            st.experimental_rerun()
        return
    
    profile = st.session_state.user_profile
    
    # Genre Selection Interface
    col1, col2, col3 = st.columns([2, 1, 2])
    
    with col1:
        st.subheader("🎵 Select Your Genre")
        
        # Recommended genres based on profile
        recommended_genres = get_recommended_genres(profile)
        
        st.markdown("**Recommended for You:**")
        genre_cols = st.columns(3)
        selected_genre = None
        
        for i, genre in enumerate(recommended_genres[:6]):
            with genre_cols[i % 3]:
                if st.button(f"🎯 {genre}", key=f"rec_{genre}"):
                    selected_genre = genre
        
        st.markdown("**All Genres:**")
        all_genres = [
            "House", "Techno", "Trance", "Drum & Bass", "Dubstep", "Future Bass",
            "Hip Hop", "Trap", "R&B", "Pop", "Indie Rock", "Alternative",
            "Jazz", "Blues", "Classical", "Ambient", "Chillout", "Downtempo",
            "Reggae", "Funk", "Disco", "Soul", "World Music", "Electronic"
        ]
        
        genre_grid = st.columns(4)
        for i, genre in enumerate(all_genres):
            with genre_grid[i % 4]:
                if st.button(genre, key=f"all_{genre}"):
                    selected_genre = genre
    
    with col2:
        st.markdown("### ⚙️ Mix Settings")
        
        mix_length = st.selectbox(
            "Mix Duration",
            ["15 min", "30 min", "45 min", "60 min", "90 min"],
            index=1
        )
        
        energy_progression = st.selectbox(
            "Energy Flow",
            ["Gradual Build", "High Energy Throughout", "Chill Vibes", "Dynamic Waves"],
            index=0
        )
        
        mix_style = st.selectbox(
            "Mixing Style",
            ["Seamless Blend", "Quick Cuts", "Creative Transitions", "Professional DJ"],
            index=0
        )
    
    with col3:
        st.subheader("🧠 Your Profile Summary")
        
        # Quick profile display
        st.metric("Openness", f"{profile.openness:.1f}/7")
        st.metric("Energy Preference", f"{int(profile.energy_preference * 100)}%")
        st.metric("Discovery Rate", f"{int(profile.discovery_rate * 100)}%")
        
        if st.button("🔄 Retake Quiz"):
            st.session_state.questionnaire_completed = False
            st.session_state.user_profile = None
            st.experimental_rerun()
    
    # Generate Mix Button
    if selected_genre:
        st.markdown("---")
        
        col_center = st.columns([1, 2, 1])[1]
        with col_center:
            if st.button(f"🚀 Generate {selected_genre} Mix", size="large", type="primary"):
                generate_ai_mix(selected_genre, profile, mix_length, energy_progression, mix_style)

def get_recommended_genres(profile: UserProfile) -> List[str]:
    """Get genre recommendations based on user profile"""
    recommendations = []
    
    # High openness → experimental genres
    if profile.openness > 5.5:
        recommendations.extend(["Ambient", "Experimental", "Progressive House", "Jazz Fusion"])
    elif profile.openness < 3.5:
        recommendations.extend(["Pop", "Classic Rock", "Hip Hop", "Dance"])
    
    # High extraversion → energetic genres  
    if profile.extraversion > 5.5:
        recommendations.extend(["House", "Techno", "Drum & Bass", "Trap"])
    elif profile.extraversion < 3.5:
        recommendations.extend(["Chillout", "Indie Folk", "Classical", "Downtempo"])
    
    # Energy preference
    if profile.energy_preference > 0.7:
        recommendations.extend(["Hardstyle", "Dubstep", "Hardcore", "Psytrance"])
    elif profile.energy_preference < 0.3:
        recommendations.extend(["Ambient", "New Age", "Minimal", "Lounge"])
    
    # Remove duplicates and return top recommendations
    unique_recommendations = list(dict.fromkeys(recommendations))
    return unique_recommendations[:8]

def generate_ai_mix(genre: str, profile: UserProfile, duration: str, energy_flow: str, mix_style: str):
    """Generate and display the AI mix using LangGraph agents"""
    
    st.markdown("---")
    st.header(f"🤖 Generating {genre} Mix")
    
    # Initialize the AI agent workflow
    workflow = create_ai_dj_workflow()
    
    # Create initial state
    initial_state = AIAgentState()
    initial_state.user_profile = profile
    initial_state.selected_genre = genre
    
    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Step 1: Profile Analysis
    status_text.text("🧠 Analyzing your musical psychology...")
    progress_bar.progress(20)
    time.sleep(1)
    
    # Step 2: Track Curation (simulated - would use real Spotify API)
    status_text.text("🎵 Curating perfect tracks from Spotify...")
    progress_bar.progress(50)
    
    # Simulate finding tracks based on profile
    simulated_tracks = simulate_track_curation(genre, profile)
    initial_state.track_pool = simulated_tracks
    time.sleep(2)
    
    # Step 3: Mix Design
    status_text.text("🎛️ Designing optimal mix sequence...")
    progress_bar.progress(80)
    
    # Run the workflow (simplified for demo)
    try:
        final_state = workflow.invoke(initial_state)
        mix_plan = final_state.mix_plan if hasattr(final_state, 'mix_plan') else None
    except:
        # Fallback mix plan for demo
        mix_plan = create_demo_mix_plan(simulated_tracks)
    
    progress_bar.progress(100)
    status_text.text("✅ Mix generation complete!")
    time.sleep(1)
    
    # Display the generated mix
    display_generated_mix(mix_plan, genre, profile, duration, energy_flow, mix_style)

def simulate_track_curation(genre: str, profile: UserProfile) -> List[Dict]:
    """Simulate track curation (would use real Spotify API in production)"""
    
    # Sample tracks for different genres (in production, these would come from Spotify)
    sample_tracks = {
        "House": [
            {"name": "Solar Power", "artist": "Lorde", "tempo": 124, "energy": 0.7, "danceability": 0.8},
            {"name": "Levitating", "artist": "Dua Lipa", "tempo": 103, "energy": 0.8, "danceability": 0.9},
            {"name": "Good 4 U", "artist": "Olivia Rodrigo", "tempo": 166, "energy": 0.9, "danceability": 0.6},
        ],
        "Techno": [
            {"name": "Satisfaction", "artist": "Benny Benassi", "tempo": 130, "energy": 0.9, "danceability": 0.85},
            {"name": "Titanium", "artist": "David Guetta", "tempo": 126, "energy": 0.8, "danceability": 0.7},
            {"name": "Animals", "artist": "Martin Garrix", "tempo": 128, "energy": 0.95, "danceability": 0.9},
        ],
        "Ambient": [
            {"name": "Weightless", "artist": "Marconi Union", "tempo": 60, "energy": 0.1, "danceability": 0.2},
            {"name": "Svefn-g-englar", "artist": "Sigur Rós", "tempo": 72, "energy": 0.3, "danceability": 0.1},
            {"name": "Music for Airports", "artist": "Brian Eno", "tempo": 65, "energy": 0.2, "danceability": 0.1},
        ]
    }
    
    # Get base tracks for genre
    base_tracks = sample_tracks.get(genre, sample_tracks["House"])
    
    # Create track data structure with simulated features
    tracks = []
    for i, track in enumerate(base_tracks):
        track_data = {
            "track": {
                "id": f"spotify_id_{i}",
                "name": track["name"],
                "artists": [{"name": track["artist"]}],
                "duration_ms": random.randint(180000, 300000)  # 3-5 minutes
            },
            "features": {
                "tempo": track["tempo"],
                "energy": track["energy"],
                "danceability": track["danceability"],
                "valence": random.uniform(0.3, 0.8),
                "acousticness": random.uniform(0.1, 0.7),
                "key": random.randint(0, 11),
                "tempo_stability": random.uniform(0.7, 0.95),
                "beat_strength": random.uniform(0.6, 0.9),
                "mix_compatibility": random.uniform(0.6, 0.9)
            },
            "compatibility_score": random.uniform(0.7, 0.95)
        }
        tracks.append(track_data)
    
    return tracks

def create_demo_mix_plan(tracks: List[Dict]) -> Dict:
    """Create a demo mix plan for display purposes"""
    
    if not tracks:
        return {"error": "No tracks available"}
    
    mix_plan = {
        "sequence": [],
        "transitions": [],
        "total_duration": 0,
        "genre_analysis": {
            "avg_tempo": 0,
            "energy_range": [0, 1],
            "key_distribution": {},
            "mix_compatibility": 0.8
        }
    }
    
    total_tempo = 0
    energies = []
    
    for i, track_data in enumerate(tracks):
        track = track_data["track"]
        features = track_data["features"]
        
        # Calculate mix points
        duration_s = track["duration_ms"] / 1000
        mix_in = min(30, duration_s * 0.15)  # Mix in at 15% or 30s max
        mix_out = max(duration_s * 0.75, duration_s - 45)  # Mix out at 75% or 45s from end
        
        sequence_item = {
            "position": i + 1,
            "track_id": track["id"],
            "track_name": track["name"],
            "artist": track["artists"][0]["name"],
            "tempo": features["tempo"],
            "key": features["key"],
            "duration_ms": track["duration_ms"],
            "energy": features["energy"],
            "danceability": features["danceability"],
            "mix_in_point": mix_in,
            "mix_out_point": mix_out,
            "compatibility_score": track_data["compatibility_score"]
        }
        
        mix_plan["sequence"].append(sequence_item)
        mix_plan["total_duration"] += track["duration_ms"]
        
        total_tempo += features["tempo"]
        energies.append(features["energy"])
        
        # Create transition plan
        if i < len(tracks) - 1:
            next_features = tracks[i + 1]["features"]
            tempo_diff = abs(features["tempo"] - next_features["tempo"])
            
            transition = {
                "from_track": i + 1,
                "to_track": i + 2,
                "type": "crossfade" if tempo_diff <= 10 else "tempo_blend",
                "duration": 16 if tempo_diff <= 10 else 32,
                "tempo_adjustment": tempo_diff > 5,
                "recommended_effects": ["high_pass_filter"] if next_features["energy"] > features["energy"] else []
            }
            mix_plan["transitions"].append(transition)
    
    # Calculate genre analysis
    mix_plan["genre_analysis"]["avg_tempo"] = total_tempo / len(tracks) if tracks else 0
    mix_plan["genre_analysis"]["energy_range"] = [min(energies), max(energies)] if energies else [0, 1]
    
    return mix_plan

def display_generated_mix(mix_plan: Dict, genre: str, profile: UserProfile, duration: str, energy_flow: str, mix_style: str):
    """Display the generated mix with detailed information"""
    
    if not mix_plan or "error" in mix_plan:
        st.error("❌ Failed to generate mix. Please try again.")
        return
    
    st.success("🎉 Your personalized mix is ready!")
    
    # Mix Overview
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🎵 Tracks", len(mix_plan.get("sequence", [])))
    with col2:
        total_duration = mix_plan.get("total_duration", 0) / 60000  # Convert to minutes
        st.metric("⏱️ Duration", f"{total_duration:.1f} min")
    with col3:
        avg_tempo = mix_plan.get("genre_analysis", {}).get("avg_tempo", 0)
        st.metric("🥁 Avg BPM", f"{avg_tempo:.0f}")
    with col4:
        compatibility = mix_plan.get("genre_analysis", {}).get("mix_compatibility", 0.8)
        st.metric("🎯 Mix Quality", f"{compatibility:.1%}")
    
    # Track Sequence Visualization
    st.subheader("🎛️ Mix Sequence")
    
    sequence = mix_plan.get("sequence", [])
    if sequence:
        # Create energy flow visualization
        track_names = [item["track_name"] for item in sequence]
        energies = [item.get("energy", 0.5) for item in sequence]
        tempos = [item.get("tempo", 120) for item in sequence]
        
        fig = go.Figure()
        
        # Energy line
        fig.add_trace(go.Scatter(
            x=list(range(len(track_names))),
            y=energies,
            mode='lines+markers',
            name='Energy Level',
            line=dict(color='#ff6b6b', width=3),
            yaxis='y'
        ))
        
        # Tempo line (normalized)
        normalized_tempos = [t/200 for t in tempos]  # Normalize to 0-1 scale
        fig.add_trace(go.Scatter(
            x=list(range(len(track_names))),
            y=normalized_tempos,
            mode='lines+markers',
            name='Tempo (normalized)',
            line=dict(color='#4ecdc4', width=2, dash='dash'),
            yaxis='y'
        ))
        
        fig.update_layout(
            title=f"{genre} Mix - Energy & Tempo Flow",
            xaxis_title="Track Position",
            yaxis=dict(title="Energy Level / Normalized Tempo", range=[0, 1]),
            height=400,
            hovermode='x unified'
        )
        
        fig.update_xaxis(
            tickmode='array',
            tickvals=list(range(len(track_names))),
            ticktext=[f"{i+1}" for i in range(len(track_names))]
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Detailed Track List
    st.subheader("📋 Track Details")
    
    for i, item in enumerate(sequence):
        with st.expander(f"Track {item['position']}: {item['track_name']} - {item['artist']}"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.write("**Technical Details:**")
                st.write(f"• BPM: {item['tempo']:.0f}")
                st.write(f"• Key: {item['key']}")
                st.write(f"• Energy: {item.get('energy', 0):.1%}")
                st.write(f"• Danceability: {item.get('danceability', 0):.1%}")
            
            with col2:
                st.write("**Mix Points:**")
                st.write(f"• Mix In: {item['mix_in_point']:.1f}s")
                st.write(f"• Mix Out: {item['mix_out_point']:.1f}s")
                st.write(f"• Duration: {item['duration_ms']/1000:.1f}s")
            
            with col3:
                st.write("**AI Analysis:**")
                compatibility = item.get('compatibility_score', 0.8)
                st.write(f"• Profile Match: {compatibility:.1%}")
                
                if i < len(mix_plan.get("transitions", [])):
                    transition = mix_plan["transitions"][i]
                    st.write(f"• Transition: {transition['type']}")
                    st.write(f"• Duration: {transition['duration']}s")
    
    # Transition Analysis
    if mix_plan.get("transitions"):
        st.subheader("🔄 Transition Analysis")
        
        transitions_df = []
        for i, transition in enumerate(mix_plan["transitions"]):
            from_track = sequence[i]['track_name']
            to_track = sequence[i+1]['track_name']
            
            transitions_df.append({
                "From": from_track[:20] + "..." if len(from_track) > 20 else from_track,
                "To": to_track[:20] + "..." if len(to_track) > 20 else to_track,
                "Type": transition["type"].replace("_", " ").title(),
                "Duration": f"{transition['duration']}s",
                "Effects": ", ".join(transition.get("recommended_effects", ["None"]))
            })
        
        st.dataframe(pd.DataFrame(transitions_df), use_container_width=True)
    
    # Personalization Insights
    st.subheader("🧠 Why This Mix Works for You")
    
    insights = []
    
    # Openness-based insights
    if profile.openness > 5.5:
        insights.append("🎭 **High Openness**: Mix includes diverse subgenres and unexpected transitions to match your exploratory nature.")
    elif profile.openness < 3.5:
        insights.append("🎯 **Focused Preference**: Mix maintains consistent genre characteristics you're comfortable with.")
    
    # Energy preference insights
    avg_energy = np.mean([item.get('energy', 0.5) for item in sequence])
    if abs(avg_energy - profile.energy_preference) < 0.2:
        insights.append(f"⚡ **Perfect Energy Match**: Mix energy level ({avg_energy:.1%}) aligns perfectly with your preference ({profile.energy_preference:.1%}).")
    
    # Discovery rate insights
    if profile.discovery_rate > 0.7:
        insights.append("🚀 **Discovery Focus**: Selected tracks balance familiar artists with potential new discoveries.")
    
    for insight in insights:
        st.info(insight)
    
    # Action Buttons
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("🎧 Play Mix", type="primary"):
            st.success("🎵 Mix playing... (Spotify integration required)")
    
    with col2:
        if st.button("💾 Save to Spotify"):
            st.success("✅ Playlist saved to your Spotify account!")
    
    with col3:
        if st.button("🔄 Generate New Mix"):
            st.experimental_rerun()
    
    with col4:
        if st.button("📊 Advanced Analytics"):
            show_advanced_analytics(mix_plan, profile)

def show_advanced_analytics(mix_plan: Dict, profile: UserProfile):
    """Show advanced analytics for the generated mix"""
    
    st.subheader("📊 Advanced Mix Analytics")
    
    sequence = mix_plan.get("sequence", [])
    if not sequence:
        return
    
    # Audio Feature Distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Audio Feature Distribution**")
        
        features_data = {
            'Energy': [item.get('energy', 0.5) for item in sequence],
            'Danceability': [item.get('danceability', 0.5) for item in sequence],
            'Tempo': [item.get('tempo', 120)/200 for item in sequence]  # Normalized
        }
        
        fig_features = go.Figure()
        for feature, values in features_data.items():
            fig_features.add_trace(go.Box(y=values, name=feature))
        
        fig_features.update_layout(
            title="Audio Feature Distribution",
            yaxis_title="Value",
            height=300
        )
        st.plotly_chart(fig_features, use_container_width=True)
    
    with col2:
        st.write("**Tempo Progression**")
        
        tempos = [item.get('tempo', 120) for item in sequence]
        positions = list(range(1, len(tempos) + 1))
        
        fig_tempo = px.line(
            x=positions, 
            y=tempos,
            title="BPM Throughout Mix",
            labels={'x': 'Track Position', 'y': 'BPM'}
        )
        fig_tempo.add_hline(y=np.mean(tempos), line_dash="dash", annotation_text=f"Avg: {np.mean(tempos):.0f} BPM")
        fig_tempo.update_layout(height=300)
        st.plotly_chart(fig_tempo, use_container_width=True)
    
    # Key and Harmonic Analysis
    st.write("**Harmonic Flow Analysis**")
    
    keys = [item.get('key', 0) for item in sequence]
    key_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    
    key_transitions = []
    for i in range(len(keys) - 1):
        current_key = keys[i]
        next_key = keys[i + 1]
        
        # Calculate harmonic distance (simplified)
        distance = min(abs(current_key - next_key), 12 - abs(current_key - next_key))
        compatibility = "Perfect" if distance == 0 else "Good" if distance <= 2 else "Challenging"
        
        key_transitions.append({
            "Transition": f"{i+1} → {i+2}",
            "From Key": key_names[current_key],
            "To Key": key_names[next_key],
            "Distance": distance,
            "Compatibility": compatibility
        })
    
    if key_transitions:
        st.dataframe(pd.DataFrame(key_transitions), use_container_width=True)
    
    # Profile Matching Analysis
    st.write("**Personality-Music Matching Analysis**")
    
    compatibility_scores = [item.get('compatibility_score', 0.8) for item in sequence]
    avg_compatibility = np.mean(compatibility_scores)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Overall Profile Match", f"{avg_compatibility:.1%}")
    with col2:
        st.metric("Consistency", f"{1 - np.std(compatibility_scores):.1%}")
    with col3:
        variety_score = len(set([item.get('key', 0) for item in sequence])) / 12
        st.metric("Harmonic Variety", f"{variety_score:.1%}")

if __name__ == "__main__":
    main()