import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta
import json
import hashlib
from enum import Enum
import re
from collections import defaultdict
import sqlite3
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
import time
warnings.filterwarnings('ignore')

# Configure Streamlit
st.set_page_config(
    page_title="Restaurant Intelligence Platform",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .main { font-family: 'Inter', sans-serif; }
    
    .hero-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    }
    
    .hero-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .hero-subtitle {
        font-size: 1.2rem;
        font-weight: 400;
        opacity: 0.9;
    }
    
    .metric-container {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border: 1px solid rgba(0,0,0,0.05);
        transition: all 0.3s ease;
        margin-bottom: 1rem;
    }
    
    .metric-container:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.12);
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #2c3e50;
        margin-bottom: 0.3rem;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #7f8c8d;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .metric-change {
        font-size: 0.8rem;
        font-weight: 600;
        margin-top: 0.5rem;
    }
    
    .metric-positive { color: #27ae60; }
    .metric-negative { color: #e74c3c; }
    .metric-neutral { color: #f39c12; }
    
    .review-card {
        background: #f8fafc;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 4px solid #3498db;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    }
    
    .response-card {
        background: white;
        border-radius: 10px;
        padding: 1.2rem;
        margin: 0.8rem 0;
        border: 2px solid #ecf0f1;
        transition: all 0.3s ease;
    }
    
    .response-card:hover {
        border-color: #3498db;
        box-shadow: 0 4px 15px rgba(52, 152, 219, 0.1);
    }
    
    .response-selected {
        border-color: #27ae60 !important;
        background: #f8fff8;
        box-shadow: 0 4px 15px rgba(39, 174, 96, 0.15);
    }
    
    .confidence-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .confidence-high { background: #d5f4e6; color: #27ae60; }
    .confidence-medium { background: #fef9e7; color: #f39c12; }
    .confidence-low { background: #fadbd8; color: #e74c3c; }
    
    .sentiment-positive { 
        color: #27ae60; 
        background: #d5f4e6;
        padding: 4px 8px;
        border-radius: 6px;
        font-weight: 600;
    }
    .sentiment-negative { 
        color: #e74c3c; 
        background: #fadbd8;
        padding: 4px 8px;
        border-radius: 6px;
        font-weight: 600;
    }
    .sentiment-neutral { 
        color: #f39c12; 
        background: #fef9e7;
        padding: 4px 8px;
        border-radius: 6px;
        font-weight: 600;
    }
    
    .status-badge {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    
    .status-learning { background: #e3f2fd; color: #1976d2; }
    .status-optimizing { background: #f3e5f5; color: #7b1fa2; }
    .status-ready { background: #e8f5e8; color: #2e7d32; }
    
    .sidebar .stSelectbox > div > div {
        background: white;
        border-radius: 8px;
    }
    
    .main-tab {
        font-weight: 600;
        font-size: 1.1rem;
    }
    
    .insight-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
    }
    
    .alert-success {
        background: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    
    .alert-warning {
        background: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        font-family: 'Inter', sans-serif;
    }
    
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }
    
    .advanced-metric {
        text-align: center;
        padding: 1rem;
        border-radius: 10px;
        background: white;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

class ReviewSentiment(Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    MIXED = "mixed"

class ReviewCategory(Enum):
    FOOD_QUALITY = "food_quality"
    SERVICE = "service"
    ATMOSPHERE = "atmosphere"
    VALUE = "value"
    CLEANLINESS = "cleanliness"
    ORDERING = "ordering"
    DELIVERY = "delivery"
    GENERAL = "general"

class ResponseQuality(Enum):
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"

@dataclass
class ReviewAnalysis:
    """Comprehensive review analysis results"""
    sentiment: ReviewSentiment
    confidence: float
    categories: List[ReviewCategory]
    key_phrases: List[str]
    emotion_scores: Dict[str, float]
    urgency_level: int  # 1-5 scale
    customer_type: str  # first_time, returning, vip
    topics: List[str]
    
    def to_dict(self) -> Dict:
        return {
            'sentiment': self.sentiment.value,
            'confidence': self.confidence,
            'categories': [cat.value for cat in self.categories],
            'key_phrases': self.key_phrases,
            'emotion_scores': self.emotion_scores,
            'urgency_level': self.urgency_level,
            'customer_type': self.customer_type,
            'topics': self.topics
        }

@dataclass
class ResponseCandidate:
    """Generated response with metadata"""
    text: str
    strategy: str
    tone: str
    estimated_sentiment_impact: float
    personalization_score: float
    professional_score: float
    empathy_score: float
    solution_orientation: float
    brand_alignment: float
    
    @property
    def overall_score(self) -> float:
        return np.mean([
            self.personalization_score,
            self.professional_score,
            self.empathy_score,
            self.solution_orientation,
            self.brand_alignment
        ])
    
    def to_dict(self) -> Dict:
        return asdict(self)

@dataclass
class HumanFeedback:
    """Human feedback on response quality"""
    response_id: str
    quality_rating: int  # 1-5
    appropriateness: int  # 1-5
    effectiveness: int  # 1-5
    brand_alignment: int  # 1-5
    would_use_again: bool
    improvement_notes: str
    timestamp: datetime
    reviewer_role: str  # manager, owner, customer_service
    
    def to_dict(self) -> Dict:
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data

class AdvancedNLPAnalyzer:
    """Advanced NLP analyzer for restaurant reviews"""
    
    def __init__(self):
        self.sentiment_lexicon = self._build_sentiment_lexicon()
        self.emotion_patterns = self._build_emotion_patterns()
        self.category_keywords = self._build_category_keywords()
        self.urgency_indicators = self._build_urgency_indicators()
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        
    def _build_sentiment_lexicon(self) -> Dict[str, float]:
        """Build restaurant-specific sentiment lexicon"""
        return {
            # Positive food terms
            'delicious': 0.9, 'amazing': 0.8, 'fantastic': 0.8, 'excellent': 0.9,
            'perfect': 0.9, 'outstanding': 0.9, 'incredible': 0.8, 'wonderful': 0.7,
            'great': 0.6, 'good': 0.5, 'tasty': 0.6, 'fresh': 0.5, 'flavorful': 0.7,
            
            # Negative food terms
            'terrible': -0.9, 'awful': -0.8, 'disgusting': -0.9, 'horrible': -0.8,
            'bad': -0.6, 'poor': -0.6, 'stale': -0.7, 'cold': -0.5, 'overcooked': -0.6,
            'undercooked': -0.7, 'bland': -0.5, 'greasy': -0.4, 'soggy': -0.5,
            
            # Service terms
            'friendly': 0.6, 'attentive': 0.7, 'professional': 0.6, 'helpful': 0.6,
            'rude': -0.8, 'slow': -0.5, 'inattentive': -0.6, 'unprofessional': -0.7,
            'ignored': -0.7, 'forgotten': -0.6,
            
            # Experience terms
            'recommend': 0.7, 'return': 0.6, 'love': 0.8, 'hate': -0.8,
            'disappointed': -0.7, 'satisfied': 0.6, 'impressed': 0.7
        }
    
    def _build_emotion_patterns(self) -> Dict[str, List[str]]:
        """Build emotion detection patterns"""
        return {
            'joy': ['love', 'enjoy', 'happy', 'pleased', 'delighted', 'thrilled'],
            'anger': ['angry', 'furious', 'mad', 'outraged', 'frustrated', 'annoyed'],
            'disgust': ['disgusting', 'gross', 'revolting', 'sick', 'nauseated'],
            'surprise': ['surprised', 'amazed', 'shocked', 'unexpected', 'wow'],
            'sadness': ['sad', 'disappointed', 'upset', 'depressed', 'unhappy'],
            'fear': ['worried', 'concerned', 'anxious', 'nervous', 'afraid']
        }
    
    def _build_category_keywords(self) -> Dict[ReviewCategory, List[str]]:
        """Build category classification keywords"""
        return {
            ReviewCategory.FOOD_QUALITY: [
                'food', 'meal', 'dish', 'taste', 'flavor', 'cuisine', 'recipe',
                'ingredients', 'cooked', 'prepared', 'seasoned', 'spiced', 'fresh',
                'menu', 'appetizer', 'entree', 'dessert', 'salad', 'soup'
            ],
            ReviewCategory.SERVICE: [
                'service', 'server', 'waiter', 'waitress', 'staff', 'employee',
                'manager', 'host', 'hostess', 'bartender', 'friendly', 'rude',
                'attentive', 'slow', 'fast', 'professional', 'helpful'
            ],
            ReviewCategory.ATMOSPHERE: [
                'atmosphere', 'ambiance', 'environment', 'music', 'noise', 'loud',
                'quiet', 'decor', 'lighting', 'seating', 'comfortable', 'crowded',
                'spacious', 'clean', 'dirty', 'vibe', 'mood'
            ],
            ReviewCategory.VALUE: [
                'price', 'cost', 'expensive', 'cheap', 'affordable', 'value',
                'money', 'worth', 'budget', 'overpriced', 'reasonable', 'deal'
            ],
            ReviewCategory.CLEANLINESS: [
                'clean', 'dirty', 'sanitary', 'hygiene', 'neat', 'messy',
                'spotless', 'filthy', 'tidy', 'organized'
            ],
            ReviewCategory.ORDERING: [
                'order', 'ordering', 'menu', 'selection', 'options', 'choice',
                'availability', 'recommendation', 'special'
            ],
            ReviewCategory.DELIVERY: [
                'delivery', 'takeout', 'pickup', 'drive-through', 'timing',
                'punctual', 'late', 'quick', 'fast', 'slow'
            ]
        }
    
    def _build_urgency_indicators(self) -> Dict[int, List[str]]:
        """Build urgency level indicators"""
        return {
            5: ['never again', 'worst experience', 'completely unacceptable', 'demand refund'],
            4: ['very disappointed', 'extremely poor', 'highly unsatisfied'],
            3: ['disappointed', 'not satisfied', 'expected better', 'could improve'],
            2: ['okay', 'average', 'nothing special', 'decent'],
            1: ['good', 'satisfied', 'pleased', 'enjoyed']
        }
    
    def analyze_review(self, review_text: str) -> ReviewAnalysis:
        """Comprehensive review analysis"""
        review_lower = review_text.lower()
        
        # Sentiment analysis
        sentiment, confidence = self._analyze_sentiment(review_lower)
        
        # Category detection
        categories = self._detect_categories(review_lower)
        
        # Key phrase extraction
        key_phrases = self._extract_key_phrases(review_text)
        
        # Emotion analysis
        emotion_scores = self._analyze_emotions(review_lower)
        
        # Urgency detection
        urgency_level = self._detect_urgency(review_lower)
        
        # Customer type inference
        customer_type = self._infer_customer_type(review_lower)
        
        # Topic extraction
        topics = self._extract_topics(review_text)
        
        return ReviewAnalysis(
            sentiment=sentiment,
            confidence=confidence,
            categories=categories,
            key_phrases=key_phrases,
            emotion_scores=emotion_scores,
            urgency_level=urgency_level,
            customer_type=customer_type,
            topics=topics
        )
    
    def _analyze_sentiment(self, review_lower: str) -> Tuple[ReviewSentiment, float]:
        """Advanced sentiment analysis"""
        words = review_lower.split()
        sentiment_scores = []
        
        for word in words:
            if word in self.sentiment_lexicon:
                sentiment_scores.append(self.sentiment_lexicon[word])
        
        if not sentiment_scores:
            return ReviewSentiment.NEUTRAL, 0.5
        
        avg_score = np.mean(sentiment_scores)
        confidence = min(1.0, abs(avg_score) + len(sentiment_scores) / len(words))
        
        if avg_score > 0.3:
            return ReviewSentiment.POSITIVE, confidence
        elif avg_score < -0.3:
            return ReviewSentiment.NEGATIVE, confidence
        else:
            return ReviewSentiment.NEUTRAL, confidence
    
    def _detect_categories(self, review_lower: str) -> List[ReviewCategory]:
        """Detect review categories"""
        detected_categories = []
        
        for category, keywords in self.category_keywords.items():
            score = sum(1 for keyword in keywords if keyword in review_lower)
            if score >= 2:  # Threshold for category detection
                detected_categories.append(category)
        
        return detected_categories if detected_categories else [ReviewCategory.GENERAL]
    
    def _extract_key_phrases(self, review_text: str) -> List[str]:
        """Extract key phrases using simple n-gram extraction"""
        # Simple implementation - in production, use more sophisticated NLP
        words = review_text.lower().split()
        phrases = []
        
        # Extract important bigrams and trigrams
        for i in range(len(words) - 1):
            bigram = f"{words[i]} {words[i+1]}"
            if any(sentiment_word in bigram for sentiment_word in self.sentiment_lexicon):
                phrases.append(bigram)
        
        return phrases[:5]  # Return top 5 phrases
    
    def _analyze_emotions(self, review_lower: str) -> Dict[str, float]:
        """Analyze emotional content"""
        emotion_scores = {}
        
        for emotion, patterns in self.emotion_patterns.items():
            score = sum(1 for pattern in patterns if pattern in review_lower)
            emotion_scores[emotion] = min(1.0, score / 3.0)  # Normalize to 0-1
        
        return emotion_scores
    
    def _detect_urgency(self, review_lower: str) -> int:
        """Detect urgency level (1-5)"""
        for level, indicators in self.urgency_indicators.items():
            if any(indicator in review_lower for indicator in indicators):
                return level
        return 3  # Default medium urgency
    
    def _infer_customer_type(self, review_lower: str) -> str:
        """Infer customer type"""
        if any(phrase in review_lower for phrase in ['first time', 'never been', 'heard about']):
            return 'first_time'
        elif any(phrase in review_lower for phrase in ['regular', 'always come', 'frequent', 'usual']):
            return 'returning'
        elif any(phrase in review_lower for phrase in ['vip', 'special', 'reserved']):
            return 'vip'
        else:
            return 'unknown'
    
    def _extract_topics(self, review_text: str) -> List[str]:
        """Extract main topics"""
        # Simple topic extraction - in production, use LDA or other topic modeling
        topics = []
        review_lower = review_text.lower()
        
        topic_keywords = {
            'food_quality': ['taste', 'flavor', 'cooked', 'fresh', 'delicious'],
            'service_speed': ['fast', 'slow', 'quick', 'wait', 'time'],
            'staff_behavior': ['friendly', 'rude', 'helpful', 'professional'],
            'pricing': ['expensive', 'cheap', 'value', 'price', 'cost'],
            'cleanliness': ['clean', 'dirty', 'hygienic', 'neat']
        }
        
        for topic, keywords in topic_keywords.items():
            if any(keyword in review_lower for keyword in keywords):
                topics.append(topic)
        
        return topics

class ResponseGenerator:
    """Advanced response generation system"""
    
    def __init__(self, restaurant_name: str, brand_voice: str = "professional"):
        self.restaurant_name = restaurant_name
        self.brand_voice = brand_voice
        self.response_templates = self._build_response_templates()
        self.strategy_weights = self._initialize_strategy_weights()
        
    def _build_response_templates(self) -> Dict[str, Dict[str, List[str]]]:
        """Build comprehensive response templates"""
        return {
            'positive': {
                'grateful': [
                    f"Thank you so much for your wonderful review! We're absolutely thrilled that you enjoyed your experience at {self.restaurant_name}. Your kind words mean the world to our entire team.",
                    f"We're so grateful for your fantastic feedback about {self.restaurant_name}! It's customers like you who make what we do so rewarding.",
                    f"Your amazing review just made our day! Thank you for choosing {self.restaurant_name} and for taking the time to share your positive experience."
                ],
                'encouraging': [
                    f"Reviews like yours inspire our team to continue delivering exceptional experiences at {self.restaurant_name}. We can't wait to welcome you back!",
                    f"It's wonderful to hear that we exceeded your expectations! We're committed to maintaining this level of excellence at {self.restaurant_name}.",
                    f"Thank you for recognizing our team's hard work. Your feedback motivates us to keep raising the bar at {self.restaurant_name}."
                ]
            },
            'negative': {
                'apologetic_solution': [
                    f"We sincerely apologize for the disappointing experience you had at {self.restaurant_name}. Your feedback is invaluable, and we take all concerns seriously. Please contact our management team directly at manager@{self.restaurant_name.lower().replace(' ', '')}.com so we can make this right.",
                    f"Thank you for bringing this to our attention, and we're truly sorry we didn't meet your expectations. This is not the standard we set for ourselves at {self.restaurant_name}. We'd love the opportunity to address your concerns personally - please call us at (555) 123-4567.",
                    f"We're genuinely sorry to hear about your experience at {self.restaurant_name}. We take full responsibility and would like to personally resolve this issue. Please reach out to us directly so we can ensure this doesn't happen again."
                ],
                'improvement_focused': [
                    f"Your honest feedback helps us identify areas where {self.restaurant_name} can improve. We've shared your concerns with our team and are taking immediate steps to address these issues.",
                    f"We appreciate you taking the time to share your experience. Your feedback is being used to implement improvements at {self.restaurant_name} to ensure better service for all our guests.",
                    f"Thank you for your constructive feedback. We're using your input to enhance our operations at {self.restaurant_name} and prevent similar issues in the future."
                ]
            },
            'neutral': {
                'appreciative': [
                    f"Thank you for taking the time to review {self.restaurant_name}. We appreciate your feedback and are always looking for ways to improve our service and dining experience.",
                    f"We're grateful you chose {self.restaurant_name} and shared your thoughts. Your input helps us understand how we can better serve our customers.",
                    f"Thank you for your honest review of {self.restaurant_name}. We take all feedback seriously as it helps us continuously improve our restaurant."
                ],
                'engaging': [
                    f"We appreciate your feedback about {self.restaurant_name}. We'd love to hear more about your experience and how we can make your next visit even better!",
                    f"Thank you for dining with us at {self.restaurant_name}. We're always striving to enhance our guests' experience, and your input is valuable to that process.",
                    f"We value your perspective on your {self.restaurant_name} experience. Please don't hesitate to reach out if there's anything specific we can improve for your next visit."
                ]
            }
        }
    
    def _initialize_strategy_weights(self) -> Dict[str, float]:
        """Initialize strategy effectiveness weights"""
        return {
            'apologetic_solution': 0.8,
            'improvement_focused': 0.7,
            'grateful': 0.9,
            'encouraging': 0.8,
            'appreciative': 0.6,
            'engaging': 0.7
        }
    
    def generate_responses(self, analysis: ReviewAnalysis, num_responses: int = 4) -> List[ResponseCandidate]:
        """Generate multiple response candidates"""
        responses = []
        
        # Select appropriate templates based on sentiment
        sentiment_key = analysis.sentiment.value
        if sentiment_key not in self.response_templates:
            sentiment_key = 'neutral'
        
        templates = self.response_templates[sentiment_key]
        
        # Generate diverse responses using different strategies
        strategies = list(templates.keys())
        
        for i in range(num_responses):
            strategy = strategies[i % len(strategies)]
            template_options = templates[strategy]
            base_text = template_options[i % len(template_options)]
            
            # Personalize based on analysis
            personalized_text = self._personalize_response(base_text, analysis)
            
            # Score the response
            response_candidate = ResponseCandidate(
                text=personalized_text,
                strategy=strategy,
                tone=self._determine_tone(analysis),
                estimated_sentiment_impact=self._estimate_sentiment_impact(strategy, analysis),
                personalization_score=self._score_personalization(personalized_text, analysis),
                professional_score=self._score_professionalism(personalized_text),
                empathy_score=self._score_empathy(personalized_text, analysis),
                solution_orientation=self._score_solution_orientation(personalized_text, analysis),
                brand_alignment=self._score_brand_alignment(personalized_text)
            )
            
            responses.append(response_candidate)
        
        # Sort by overall score
        responses.sort(key=lambda x: x.overall_score, reverse=True)
        
        return responses
    
    def _personalize_response(self, base_text: str, analysis: ReviewAnalysis) -> str:
        """Personalize response based on analysis"""
        personalized = base_text
        
        # Add category-specific mentions
        if ReviewCategory.FOOD_QUALITY in analysis.categories:
            if analysis.sentiment == ReviewSentiment.POSITIVE:
                personalized += " We're especially pleased you enjoyed our cuisine!"
            else:
                personalized += " We're particularly focused on improving our food quality."
        
        if ReviewCategory.SERVICE in analysis.categories:
            if analysis.sentiment == ReviewSentiment.POSITIVE:
                personalized += " Our team will be delighted to hear about your positive service experience."
            else:
                personalized += " We're addressing our service standards immediately."
        
        # Add urgency-based language
        if analysis.urgency_level >= 4:
            personalized += " We consider this a high priority and will respond within 24 hours."
        
        return personalized
    
    def _determine_tone(self, analysis: ReviewAnalysis) -> str:
        """Determine appropriate response tone"""
        if analysis.sentiment == ReviewSentiment.NEGATIVE and analysis.urgency_level >= 4:
            return "apologetic_urgent"
        elif analysis.sentiment == ReviewSentiment.POSITIVE:
            return "grateful_enthusiastic"
        else:
            return "professional_courteous"
    
    def _estimate_sentiment_impact(self, strategy: str, analysis: ReviewAnalysis) -> float:
        """Estimate the potential sentiment impact of the response"""
        base_impact = self.strategy_weights.get(strategy, 0.5)
        
        # Adjust based on original sentiment and urgency
        if analysis.sentiment == ReviewSentiment.NEGATIVE:
            if strategy in ['apologetic_solution', 'improvement_focused']:
                base_impact += 0.2
        
        if analysis.urgency_level >= 4:
            base_impact += 0.1
        
        return min(1.0, base_impact)
    
    def _score_personalization(self, text: str, analysis: ReviewAnalysis) -> float:
        """Score response personalization"""
        score = 0.5  # Base score
        
        # Check for category mentions
        text_lower = text.lower()
        for category in analysis.categories:
            category_keywords = ['food', 'service', 'atmosphere', 'value', 'clean']
            if any(keyword in text_lower for keyword in category_keywords):
                score += 0.1
        
        # Check for topic mentions
        for topic in analysis.topics:
            if topic.replace('_', ' ') in text_lower:
                score += 0.1
        
        return min(1.0, score)
    
    def _score_professionalism(self, text: str) -> float:
        """Score response professionalism"""
        professional_indicators = [
            'thank you', 'appreciate', 'understand', 'sincerely', 
            'professional', 'team', 'management', 'apologize'
        ]
        
        text_lower = text.lower()
        score = 0.6  # Base professional score
        
        for indicator in professional_indicators:
            if indicator in text_lower:
                score += 0.05
        
        # Check for unprofessional language
        unprofessional = ['not our fault', 'impossible', 'never']
        for phrase in unprofessional:
            if phrase in text_lower:
                score -= 0.2
        
        return max(0.0, min(1.0, score))
    
    def _score_empathy(self, text: str, analysis: ReviewAnalysis) -> float:
        """Score response empathy"""
        empathy_words = [
            'sorry', 'apologize', 'understand', 'appreciate', 
            'grateful', 'concerned', 'care', 'regret'
        ]
        
        text_lower = text.lower()
        score = 0.4
        
        for word in empathy_words:
            if word in text_lower:
                score += 0.08
        
        # Bonus for negative sentiment responses showing empathy
        if analysis.sentiment == ReviewSentiment.NEGATIVE:
            if any(word in text_lower for word in ['sorry', 'apologize', 'regret']):
                score += 0.2
        
        return min(1.0, score)
    
    def _score_solution_orientation(self, text: str, analysis: ReviewAnalysis) -> float:
        """Score solution-oriented approach"""
        solution_words = [
            'resolve', 'fix', 'contact', 'improve', 'address', 
            'make it right', 'return', 'call', 'email'
        ]
        
        text_lower = text.lower()
        score = 0.3
        
        for word in solution_words:
            if word in text_lower:
                score += 0.1
        
        # Higher importance for negative reviews
        if analysis.sentiment == ReviewSentiment.NEGATIVE:
            score *= 1.5
        
        return min(1.0, score)
    
    def _score_brand_alignment(self, text: str) -> float:
        """Score brand alignment"""
        # Check for restaurant name mention
        score = 0.6
        
        if self.restaurant_name.lower() in text.lower():
            score += 0.2
        
        # Check for consistent tone based on brand voice
        if self.brand_voice == "professional":
            professional_markers = ['team', 'management', 'standards', 'excellence']
            if any(marker in text.lower() for marker in professional_markers):
                score += 0.1
        
        return min(1.0, score)

# Continue with the rest of the application...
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

# Initialize session state
if 'rlhf_system' not in st.session_state:
    st.session_state.rlhf_system = None
if 'training_history' not in st.session_state:
    st.session_state.training_history = []
if 'processed_reviews' not in st.session_state:
    st.session_state.processed_reviews = []

# Add missing RestaurantRewardModel class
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

# Add missing RestaurantRLHFSystem class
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

if __name__ == "__main__":
    main()