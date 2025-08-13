import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import random
from datetime import datetime, timedelta
from langgraph.graph import StateGraph, END
import json
import time

# Set page config
st.set_page_config(
    page_title="Restaurant Feedback RLHF System",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #ff6b6b, #feca57);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #ff6b6b;
    }
    
    .review-card {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border: 1px solid #dee2e6;
        margin: 1rem 0;
    }
    
    .response-card {
        background: #e8f5e8;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #28a745;
        margin: 0.5rem 0;
    }
    
    .sentiment-positive { color: #28a745; font-weight: bold; }
    .sentiment-negative { color: #dc3545; font-weight: bold; }
    .sentiment-neutral { color: #6c757d; font-weight: bold; }
    
    .stButton > button {
        background: linear-gradient(90deg, #ff6b6b, #feca57);
        color: white;
        border: none;
        border-radius: 20px;
        padding: 0.5rem 2rem;
        font-weight: bold;
        transition: all 0.3s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

@dataclass
class RestaurantFeedbackState:
    """State for restaurant feedback RLHF system"""
    customer_review: str = ""
    review_sentiment: str = ""
    review_category: str = ""
    response_candidates: List[str] = None
    response_scores: List[float] = None
    manager_rating: Optional[int] = None
    selected_response: str = ""
    training_data: List[Dict] = None
    
    def __post_init__(self):
        if self.response_candidates is None:
            self.response_candidates = []
        if self.response_scores is None:
            self.response_scores = []
        if self.training_data is None:
            self.training_data = []

class RestaurantRewardModel:
    """Reward model specialized for restaurant responses"""
    
    def __init__(self):
        self.positive_indicators = {
            'apologetic': ['sorry', 'apologize', 'regret', 'unfortunate'],
            'grateful': ['thank you', 'appreciate', 'grateful', 'thanks'],
            'professional': ['understand', 'concern', 'address', 'improve'],
            'solution_oriented': ['resolve', 'fix', 'contact', 'make it right', 'return'],
            'personal': ['personally', 'team', 'staff', 'management']
        }
        
        self.negative_indicators = [
            'not our fault', 'impossible', 'never', 'wrong', 'lying', 'fake'
        ]
        
        self.learned_patterns = {}
    
    def analyze_review_context(self, review: str) -> Tuple[str, str]:
        """Analyze review sentiment and category"""
        review_lower = review.lower()
        
        positive_words = ['great', 'excellent', 'amazing', 'love', 'perfect', 'delicious', 'wonderful', 'fantastic']
        negative_words = ['bad', 'terrible', 'awful', 'hate', 'disgusting', 'worst', 'horrible', 'disappointed']
        
        pos_count = sum(1 for word in positive_words if word in review_lower)
        neg_count = sum(1 for word in negative_words if word in review_lower)
        
        if pos_count > neg_count:
            sentiment = "positive"
        elif neg_count > pos_count:
            sentiment = "negative"
        else:
            sentiment = "neutral"
        
        # Category detection
        if any(word in review_lower for word in ['food', 'meal', 'taste', 'flavor', 'dish', 'cuisine']):
            category = "food"
        elif any(word in review_lower for word in ['service', 'server', 'waiter', 'staff', 'waitress']):
            category = "service"
        elif any(word in review_lower for word in ['atmosphere', 'ambiance', 'music', 'decor', 'environment']):
            category = "ambiance"
        elif any(word in review_lower for word in ['price', 'expensive', 'cheap', 'cost', 'value', 'money']):
            category = "price"
        else:
            category = "general"
        
        return sentiment, category
    
    def score_response(self, response: str, review_context: Dict) -> float:
        """Score a response based on restaurant best practices"""
        score = 5.0
        response_lower = response.lower()
        
        for category, keywords in self.positive_indicators.items():
            if any(keyword in response_lower for keyword in keywords):
                score += 1.0
        
        for keyword in self.negative_indicators:
            if keyword in response_lower:
                score -= 2.0
        
        if review_context['sentiment'] == 'negative':
            if any(word in response_lower for word in self.positive_indicators['apologetic']):
                score += 1.5
            if any(word in response_lower for word in self.positive_indicators['solution_oriented']):
                score += 1.5
        
        if review_context['sentiment'] == 'positive':
            if any(word in response_lower for word in self.positive_indicators['grateful']):
                score += 1.5
        
        return max(0, min(10, score))

class RestaurantRLHFSystem:
    """RLHF system for restaurant customer feedback responses"""
    
    def __init__(self, restaurant_name: str):
        self.restaurant_name = restaurant_name
        self.reward_model = RestaurantRewardModel()
    
    def analyze_review(self, review: str) -> Tuple[str, str]:
        """Analyze the customer review"""
        return self.reward_model.analyze_review_context(review)
    
    def generate_responses(self, review: str, sentiment: str, category: str) -> List[str]:
        """Generate response candidates"""
        responses = []
        
        if sentiment == "positive":
            responses = [
                f"Thank you so much for your wonderful review! We're thrilled that you enjoyed your experience at {self.restaurant_name}. Your feedback means the world to our team, and we look forward to serving you again soon! 🌟",
                
                f"We're grateful for your kind words about {self.restaurant_name}! It's customers like you who make what we do so rewarding. We appreciate you taking the time to share your positive experience. 😊",
                
                f"What a fantastic review! Thank you for choosing {self.restaurant_name} and for sharing your experience. We're so happy we could exceed your expectations, and we can't wait to welcome you back! 🍽️",
                
                f"Your review just made our day! The entire team at {self.restaurant_name} is delighted to hear about your positive experience. Thank you for being such a valued customer. ❤️"
            ]
        
        elif sentiment == "negative":
            responses = [
                f"We sincerely apologize for the disappointing experience you had at {self.restaurant_name}. Your feedback is invaluable, and we take all concerns seriously. Please contact our management team at manager@{self.restaurant_name.lower().replace(' ', '')}.com so we can make this right.",
                
                f"Thank you for bringing this to our attention, and we're truly sorry we didn't meet your expectations. At {self.restaurant_name}, we strive for excellence, and your experience clearly fell short. We'd love the opportunity to address your concerns personally - please call us at (555) 123-4567.",
                
                f"We're genuinely sorry to hear about your experience at {self.restaurant_name}. This is not the standard we set for ourselves, and we take full responsibility. Please reach out to us directly so we can resolve this issue and ensure it doesn't happen again.",
                
                f"Your feedback is extremely important to us, and we apologize for not providing the quality experience you deserved. The management team at {self.restaurant_name} would like to personally address your concerns and invite you back for a complimentary meal."
            ]
        
        else:  # neutral
            responses = [
                f"Thank you for taking the time to review {self.restaurant_name}. We appreciate your feedback and are always looking for ways to improve our service and dining experience. 🙏",
                
                f"We appreciate your honest feedback about {self.restaurant_name}. Your input helps us understand how we can better serve our customers, and we value your perspective.",
                
                f"Thank you for sharing your thoughts about your visit to {self.restaurant_name}. We take all feedback seriously as it helps us continuously improve our restaurant.",
                
                f"We're grateful you chose {self.restaurant_name} and took time to leave a review. Your feedback is valuable to us, and we hope to see you again soon for an even better experience!"
            ]
        
        return responses
    
    def score_responses(self, responses: List[str], sentiment: str, category: str) -> List[float]:
        """Score all responses"""
        context = {'sentiment': sentiment, 'category': category}
        return [self.reward_model.score_response(response, context) for response in responses]

# Initialize session state
if 'rlhf_system' not in st.session_state:
    st.session_state.rlhf_system = None
if 'training_history' not in st.session_state:
    st.session_state.training_history = []
if 'processed_reviews' not in st.session_state:
    st.session_state.processed_reviews = []

def main():
    # Header
    st.markdown('<h1 class="main-header">🍽️ Restaurant Feedback RLHF System</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🏪 Restaurant Setup")
        restaurant_name = st.text_input("Restaurant Name", value="Bella Vista Restaurant", key="restaurant_name")
        
        if st.button("Initialize System", type="primary"):
            st.session_state.rlhf_system = RestaurantRLHFSystem(restaurant_name)
            st.success(f"System initialized for {restaurant_name}!")
        
        st.markdown("---")
        st.markdown("### 📊 System Stats")
        
        if st.session_state.processed_reviews:
            total_reviews = len(st.session_state.processed_reviews)
            avg_score = sum(max(r['scores']) for r in st.session_state.processed_reviews) / total_reviews
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Reviews", total_reviews)
            with col2:
                st.metric("Avg AI Score", f"{avg_score:.2f}")
        else:
            st.info("No reviews processed yet")
    
    # Main content
    if st.session_state.rlhf_system is None:
        st.warning("⚠️ Please initialize the system first using the sidebar.")
        return
    
    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🔄 Process Review", "📈 Analytics", "🎯 Training Data", "💡 About"])
    
    with tab1:
        st.markdown("## 📝 Customer Review Processing")
        
        # Review input
        col1, col2 = st.columns([3, 1])
        with col1:
            customer_review = st.text_area(
                "Enter customer review:",
                height=120,
                placeholder="Paste the customer review here..."
            )
        
        with col2:
            st.markdown("### Quick Examples")
            if st.button("😊 Positive Review"):
                st.session_state.example_review = "The food was absolutely amazing! Best pasta I've had in years. The service was excellent and the atmosphere was perfect for our anniversary dinner."
            if st.button("😞 Negative Review"):
                st.session_state.example_review = "Very disappointed with our visit. The food was cold when it arrived, and our server was rude and inattentive. Won't be coming back."
            if st.button("😐 Neutral Review"):
                st.session_state.example_review = "Decent food and service. The prices are a bit high for what you get, but overall an okay experience."
            
            if 'example_review' in st.session_state:
                customer_review = st.session_state.example_review
                del st.session_state.example_review
        
        if st.button("🚀 Process Review", type="primary") and customer_review:
            with st.spinner("Analyzing review and generating responses..."):
                # Simulate processing time
                progress_bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.01)
                    progress_bar.progress(i + 1)
                
                # Analyze review
                sentiment, category = st.session_state.rlhf_system.analyze_review(customer_review)
                
                # Generate responses
                responses = st.session_state.rlhf_system.generate_responses(customer_review, sentiment, category)
                scores = st.session_state.rlhf_system.score_responses(responses, sentiment, category)
                
                # Display results
                st.markdown("### 📊 Review Analysis")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    sentiment_class = f"sentiment-{sentiment}"
                    st.markdown(f'<div class="metric-card"><h4>Sentiment</h4><p class="{sentiment_class}">{sentiment.upper()}</p></div>', unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f'<div class="metric-card"><h4>Category</h4><p><strong>{category.upper()}</strong></p></div>', unsafe_allow_html=True)
                
                with col3:
                    best_score = max(scores)
                    st.markdown(f'<div class="metric-card"><h4>Best AI Score</h4><p><strong>{best_score:.2f}/10</strong></p></div>', unsafe_allow_html=True)
                
                st.markdown("### 💬 Generated Responses")
                
                best_idx = scores.index(max(scores))
                
                for i, (response, score) in enumerate(zip(responses, scores)):
                    is_best = i == best_idx
                    border_color = "#28a745" if is_best else "#6c757d"
                    bg_color = "#e8f5e8" if is_best else "#f8f9fa"
                    
                    st.markdown(f"""
                    <div style="background: {bg_color}; padding: 1rem; border-radius: 8px; border-left: 4px solid {border_color}; margin: 0.5rem 0;">
                        <div style="display: flex; justify-content: between; align-items: center;">
                            <strong>Response {i+1} {'⭐ (SELECTED)' if is_best else ''}</strong>
                            <span style="background: {border_color}; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.8rem;">Score: {score:.2f}</span>
                        </div>
                        <p style="margin-top: 0.5rem;">{response}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Manager feedback
                st.markdown("### 👨‍💼 Manager Feedback")
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    manager_rating = st.slider("Rate the selected response (1-5)", 1, 5, 4)
                    manager_notes = st.text_area("Additional notes (optional)", height=60)
                
                with col2:
                    if st.button("💾 Save Feedback", type="secondary"):
                        # Store the processed review
                        processed_review = {
                            'timestamp': datetime.now().isoformat(),
                            'review': customer_review,
                            'sentiment': sentiment,
                            'category': category,
                            'responses': responses,
                            'scores': scores,
                            'selected_response': responses[best_idx],
                            'manager_rating': manager_rating,
                            'manager_notes': manager_notes
                        }
                        
                        st.session_state.processed_reviews.append(processed_review)
                        st.session_state.training_history.append({
                            'timestamp': datetime.now(),
                            'sentiment': sentiment,
                            'category': category,
                            'ai_score': max(scores),
                            'manager_rating': manager_rating
                        })
                        
                        st.success("✅ Feedback saved! System updated.")
    
    with tab2:
        st.markdown("## 📈 Analytics Dashboard")
        
        if not st.session_state.processed_reviews:
            st.info("Process some reviews first to see analytics!")
        else:
            # Create analytics
            df = pd.DataFrame(st.session_state.processed_reviews)
            
            # Overview metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Reviews", len(df))
            with col2:
                avg_ai_score = df['scores'].apply(max).mean()
                st.metric("Avg AI Score", f"{avg_ai_score:.2f}")
            with col3:
                avg_manager_rating = df['manager_rating'].mean()
                st.metric("Avg Manager Rating", f"{avg_manager_rating:.2f}")
            with col4:
                sentiment_dist = df['sentiment'].value_counts()
                most_common = sentiment_dist.index[0]
                st.metric("Most Common Sentiment", most_common.title())
            
            # Charts
            col1, col2 = st.columns(2)
            
            with col1:
                # Sentiment distribution
                sentiment_counts = df['sentiment'].value_counts()
                fig_sentiment = px.pie(
                    values=sentiment_counts.values,
                    names=sentiment_counts.index,
                    title="Review Sentiment Distribution",
                    color_discrete_map={
                        'positive': '#28a745',
                        'negative': '#dc3545',
                        'neutral': '#6c757d'
                    }
                )
                st.plotly_chart(fig_sentiment, use_container_width=True)
            
            with col2:
                # Category distribution
                category_counts = df['category'].value_counts()
                fig_category = px.bar(
                    x=category_counts.index,
                    y=category_counts.values,
                    title="Review Category Distribution",
                    color=category_counts.values,
                    color_continuous_scale="viridis"
                )
                fig_category.update_layout(xaxis_title="Category", yaxis_title="Count")
                st.plotly_chart(fig_category, use_container_width=True)
            
            # Time series if we have enough data
            if len(df) > 1:
                df['date'] = pd.to_datetime(df['timestamp']).dt.date
                daily_stats = df.groupby('date').agg({
                    'manager_rating': 'mean',
                    'scores': lambda x: pd.Series([max(scores) for scores in x]).mean()
                }).reset_index()
                
                fig_time = go.Figure()
                fig_time.add_trace(go.Scatter(
                    x=daily_stats['date'],
                    y=daily_stats['manager_rating'],
                    mode='lines+markers',
                    name='Manager Rating',
                    line=dict(color='#ff6b6b')
                ))
                fig_time.add_trace(go.Scatter(
                    x=daily_stats['date'],
                    y=daily_stats['scores'],
                    mode='lines+markers',
                    name='AI Score',
                    line=dict(color='#feca57')
                ))
                fig_time.update_layout(
                    title="Performance Over Time",
                    xaxis_title="Date",
                    yaxis_title="Score",
                    hovermode='x unified'
                )
                st.plotly_chart(fig_time, use_container_width=True)
    
    with tab3:
        st.markdown("## 🎯 Training Data & Model Learning")
        
        if not st.session_state.processed_reviews:
            st.info("No training data available yet. Process some reviews first!")
        else:
            st.markdown("### 📚 Recent Training Examples")
            
            # Display recent training data
            for i, review_data in enumerate(reversed(st.session_state.processed_reviews[-5:])):
                with st.expander(f"Training Example {len(st.session_state.processed_reviews) - i}"):
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        st.markdown("**Customer Review:**")
                        st.write(review_data['review'])
                        
                        st.markdown("**Selected Response:**")
                        st.success(review_data['selected_response'])
                        
                        if review_data.get('manager_notes'):
                            st.markdown("**Manager Notes:**")
                            st.info(review_data['manager_notes'])
                    
                    with col2:
                        st.markdown("**Analysis:**")
                        st.write(f"**Sentiment:** {review_data['sentiment'].title()}")
                        st.write(f"**Category:** {review_data['category'].title()}")
                        st.write(f"**AI Score:** {max(review_data['scores']):.2f}/10")
                        st.write(f"**Manager Rating:** {review_data['manager_rating']}/5")
                        st.write(f"**Date:** {review_data['timestamp'][:10]}")
            
            # Learning insights
            st.markdown("### 🧠 Model Learning Insights")
            df = pd.DataFrame(st.session_state.processed_reviews)
            
            # Correlation analysis
            ai_scores = [max(scores) for scores in df['scores']]
            manager_ratings = df['manager_rating'].tolist()
            
            correlation = pd.Series(ai_scores).corr(pd.Series(manager_ratings))
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("AI-Manager Correlation", f"{correlation:.3f}")
                if correlation > 0.7:
                    st.success("🎯 Strong alignment!")
                elif correlation > 0.4:
                    st.warning("📈 Good progress")
                else:
                    st.error("🔄 Needs improvement")
            
            with col2:
                improvement_rate = (manager_ratings[-3:] if len(manager_ratings) >= 3 else manager_ratings)
                avg_recent = sum(improvement_rate) / len(improvement_rate) if improvement_rate else 0
                st.metric("Recent Avg Rating", f"{avg_recent:.2f}/5")
    
    with tab4:
        st.markdown("## 💡 About RLHF for Restaurants")
        
        st.markdown("""
        ### 🤖 What is RLHF?
        **Reinforcement Learning from Human Feedback (RLHF)** is a machine learning technique where AI systems learn to improve their responses based on human preferences and ratings.
        
        ### 🍽️ How it works for restaurants:
        
        1. **📝 Review Analysis**: The system automatically analyzes customer reviews for sentiment and topics
        2. **💬 Response Generation**: Multiple response options are generated using best practices
        3. **🧠 AI Scoring**: Responses are scored based on learned patterns
        4. **👨‍💼 Manager Feedback**: Restaurant managers rate and provide feedback on responses
        5. **📚 Learning**: The system learns from manager preferences to improve future responses
        
        ### ✨ Benefits:
        - **Consistency**: All customer reviews get professional, appropriate responses
        - **Time Saving**: Automated response generation saves hours of manual work
        - **Personalization**: System learns your restaurant's unique voice and style
        - **Quality Improvement**: Continuous learning leads to better customer interactions
        - **Data Insights**: Analytics help understand customer sentiment trends
        
        ### 🎯 Best Practices:
        - **Be Genuine**: Responses should feel personal, not robotic
        - **Address Concerns**: For negative reviews, acknowledge issues and offer solutions
        - **Show Gratitude**: Thank customers for taking time to leave feedback
        - **Follow Up**: Provide contact information for further discussion
        - **Stay Professional**: Maintain a consistent, courteous tone
        
        ### 🔄 The Learning Loop:
        The more you use the system and provide feedback, the better it becomes at generating responses that match your restaurant's style and values. This creates a positive feedback loop where customer satisfaction improves over time.
        """)
        
        # System architecture diagram (text-based)
        st.markdown("### 🏗️ System Architecture")
        st.code("""
        Customer Review → Analysis → Response Generation → AI Scoring
                ↓                                              ↓
        Manager Feedback ← Response Selection ← Response Ranking
                ↓
        Model Learning & Improvement
        """, language="text")

if __name__ == "__main__":
    main()