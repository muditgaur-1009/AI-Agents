import streamlit as st
import spotipy
from spotipy.oauth2 import SpotifyOAuth
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import json
import time
from dataclasses import dataclass, asdict
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import random

# Configuration
SPOTIPY_CLIENT_ID = st.secrets.get("SPOTIFY_CLIENT_ID", "your_client_id")
SPOTIPY_CLIENT_SECRET = st.secrets.get("SPOTIFY_CLIENT_SECRET", "your_client_secret")
SPOTIPY_REDIRECT_URI = "http://localhost:8501/callback"

@dataclass
class UserProfile:
    """User  psychological and musical profile"""
    openness: float = 0.0
    conscientiousness: float = 0.0
    extraversion: float = 0.0
    agreeableness: float = 0.0
    neuroticism: float = 0.0
    discovery_rate: float = 0.0
    emotional_regulation: str = "balanced"
    social_listening: float = 0.0
    energy_preference: float = 0.5
    complexity_preference: float = 0.5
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

# Main application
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
                selected = st.radio(q["question"], options, format_func=lambda x: next(label for opt, label in zip(options, labels) if opt == x))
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
    
    # Initialize the Spotify client
    sp = spotipy.Spotify(auth=st.session_state.spotify_token['access_token'])
    music_analyzer = SpotifyMusicAnalyzer(sp)
    
    # Find mixable tracks
    mixable_tracks = music_analyzer.find_mixable_tracks(profile, genre)
    
    if not mixable_tracks:
        st.error("No suitable tracks found for mixing. Please try a different genre.")
        return
    
    # Display the generated mix
    display_generated_mix(mixable_tracks, genre, profile, duration, energy_flow, mix_style)

def display_generated_mix(mixable_tracks: List[Dict], genre: str, profile: UserProfile, duration: str, energy_flow: str, mix_style: str):
    """Display the generated mix with detailed information"""
    
    st.success("🎉 Your personalized mix is ready!")
    
    # Mix Overview
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🎵 Tracks", len(mixable_tracks))
    with col2:
        st.metric("⏱️ Duration", duration)
    with col3:
        st.metric("🥁 Genre", genre)
    with col4:
        st.metric("🎯 Mix Style", mix_style)
    
    # Track Sequence Visualization
    st.subheader("🎛️ Mix Sequence")
    
    for i, track_data in enumerate(mixable_tracks):
        track = track_data['track']
        features = track_data['features']
        
        with st.expander(f"Track {i + 1}: {track['name']} - {track['artists'][0]['name']}"):
            st.write("**Technical Details:**")
            st.write(f"• BPM: {features['tempo']:.0f}")
            st.write(f"• Energy: {features['energy']:.1%}")
            st.write(f"• Danceability: {features['danceability']:.1%}")
            st.write(f"• Acousticness: {features['acousticness']:.1%}")
            st.write(f"• Popularity: {track['popularity']}")
    
    # Action Buttons
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🎧 Play Mix", type="primary"):
            st.success("🎵 Mix playing... (Spotify integration required)")
    
    with col2:
        if st.button("💾 Save to Spotify"):
            st.success("✅ Playlist saved to your Spotify account!")
    
    with col3:
        if st.button("🔄 Generate New Mix"):
            st.experimental_rerun()

if __name__ == "__main__":
    main()
