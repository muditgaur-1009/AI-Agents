import streamlit as st
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

# Streamlit app configuration
st.set_page_config(
    page_title="Spotify Recommendation Agent",
    page_icon="🎵",
    layout="wide"
)

# Custom CSS for styling
st.markdown("""
<style>
    .header {
        color: #1DB954;
        font-size: 2.5rem;
    }
    .subheader {
        color: #1DB954;
        font-size: 1.5rem;
    }
    .track {
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        background-color: rgba(30, 30, 30, 0.8);
    }
    .track:hover {
        background-color: rgba(50, 50, 50, 0.8);
    }
    .artist {
        color: #1DB954;
    }
    .spotify-button {
        background-color: #1DB954 !important;
        color: white !important;
        border: none !important;
    }
    .spotify-button:hover {
        background-color: #1ED760 !important;
    }
</style>
""", unsafe_allow_html=True)

def authenticate_spotify():
    with st.sidebar:
        st.header("Spotify Connection")
        client_id = st.text_input("Client ID", help="Enter your Spotify API Client ID")
        client_secret = st.text_input("Client Secret", type="password", help="Enter your Spotify API Client Secret")
        
        if st.button("Connect to Spotify"):
            if not client_id or not client_secret:
                st.error("Please enter both Client ID and Client Secret")
                return None
            
            try:
                client_credentials_manager = SpotifyClientCredentials(
                    client_id=client_id,
                    client_secret=client_secret
                )
                sp = spotipy.Spotify(client_credentials_manager=client_credentials_manager)
                st.session_state['spotify'] = sp
                st.success("Connected to Spotify API successfully!")
                return sp
            except Exception as e:
                st.error(f"Failed to authenticate: {str(e)}")
                return None
        
        # Use previously authenticated session if present
        if 'spotify' in st.session_state:
            st.success("Already connected to Spotify API!")
            return st.session_state['spotify']
    return None

def main():
    st.title("🎵 Spotify Recommendation Agent")
    st.markdown("Discover new music based on your preferred genres and artists")

    sp = authenticate_spotify()
    if not sp:
        st.warning("Please authenticate with Spotify first using the sidebar")
        return

    # --- Dynamic genre seeds from Spotify ---
    try:
        genre_seeds = sp.recommendation_genre_seeds()['genres']
    except Exception as e:
        st.error(f"Error fetching genres from Spotify: {e}")
        genre_seeds = ["pop", "rock", "hip-hop", "jazz", "classical", "electronic", "country", "reggae", "r-n-b"] # fallback

    # Recommendation parameters
    col1, col2, col3 = st.columns(3)
    with col1:
        selected_genres = st.multiselect(
            "Select genres",
            genre_seeds,
            default=['pop'] if 'pop' in genre_seeds else [genre_seeds[0]],
            help="Select up to 5 seed genres"
        )
    with col2:
        target_energy = st.slider(
            "Energy level",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            help="Energy level of recommended tracks"
        )
    with col3:
        limit = st.slider(
            "Number of recommendations",
            min_value=5,
            max_value=50,
            value=10
        )

    # Get recommendations
    if st.button("Get Recommendations", key="recommend", help="Get song recommendations based on selected parameters"):
        if len(selected_genres) == 0:
            st.warning("Please select at least one genre.")
            return
        if len(selected_genres) > 5:
            st.warning("Please select no more than 5 genres.")
            return

        try:
            recommendations = sp.recommendations(
                seed_genres=selected_genres[:5],
                limit=limit,
                target_energy=target_energy
            )

            st.subheader("🎧 Recommended Tracks")
            if len(recommendations['tracks']) == 0:
                st.info("No recommendations found. Try adjusting your parameters.")
            for i, track in enumerate(recommendations['tracks'], 1):
                with st.expander(f"{i}. {track['name']}", expanded=True):
                    colA, colB = st.columns([1, 3])
                    with colA:
                        st.image(
                            track['album']['images'][0]['url'],
                            width=200,
                            caption=f"Album: {track['album']['name']}"
                        )
                    with colB:
                        artists = ", ".join([artist['name'] for artist in track['artists']])
                        st.markdown(f"""
                        Artists: <span class='artist'>{artists}</span>  
                        Album: {track['album']['name']}  
                        Popularity: {track['popularity']}/100  
                        Duration: {track['duration_ms']//60000}:{str(track['duration_ms']%60000//1000).zfill(2)}  
                        """, unsafe_allow_html=True)
                        if track['preview_url']:
                            st.audio(track['preview_url'], format="audio/mp3")
                        else:
                            st.warning("No preview available for this track")
                        st.markdown(
                            f"[Open in Spotify]({track['external_urls']['spotify']})",
                            unsafe_allow_html=True
                        )
        except Exception as e:
            st.error(f"Error getting recommendations: {str(e)}")

if __name__ == "__main__":
    main()
