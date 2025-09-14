import json
from typing import Dict, List, Optional, TypedDict, Annotated
from datetime import datetime, timedelta
import operator
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
import sqlite3
import os

# State definition
class HealthAgentState(TypedDict):
    messages: Annotated[List, operator.add]
    user_profile: Dict
    daily_calories: int
    daily_goal: int
    food_log: List[Dict]
    health_metrics: Dict
    recommendations: List[str]
    current_date: str

class CalorieTrackingAgent:
    def __init__(self, openai_api_key: str):
        self.llm = ChatOpenAI(
            model="gpt-4",
            temperature=0.1,
            api_key=openai_api_key
        )
        self.db_path = "health_tracker.db"
        self.init_database()
        
    def init_database(self):
        """Initialize SQLite database for persistent storage"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # User profiles table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_profiles (
                id INTEGER PRIMARY KEY,
                age INTEGER,
                weight REAL,
                height REAL,
                gender TEXT,
                activity_level TEXT,
                goal_type TEXT,
                daily_calorie_goal INTEGER,
                created_date TEXT
            )
        ''')
        
        # Food log table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS food_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                meal_type TEXT,
                food_name TEXT,
                quantity REAL,
                calories INTEGER,
                protein REAL,
                carbs REAL,
                fat REAL,
                fiber REAL,
                timestamp TEXT
            )
        ''')
        
        # Health metrics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS health_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                weight REAL,
                body_fat REAL,
                muscle_mass REAL,
                water_intake REAL,
                exercise_minutes INTEGER,
                sleep_hours REAL,
                stress_level INTEGER
            )
        ''')
        
        conn.commit()
        conn.close()

    def food_analysis_node(self, state: HealthAgentState) -> Dict:
        """Analyze food input and extract nutritional information"""
        last_message = state["messages"][-1].content if state["messages"] else ""
        
        food_analysis_prompt = ChatPromptTemplate.from_template("""
        Analyze the following food input and extract detailed nutritional information:
        
        User input: {food_input}
        
        Please provide a JSON response with the following structure:
        {{
            "foods": [
                {{
                    "name": "food name",
                    "quantity": "amount with unit",
                    "calories": number,
                    "protein": number_in_grams,
                    "carbs": number_in_grams,
                    "fat": number_in_grams,
                    "fiber": number_in_grams,
                    "meal_type": "breakfast/lunch/dinner/snack"
                }}
            ],
            "total_calories": number,
            "analysis": "brief nutritional analysis"
        }}
        
        If the input is not about food, return {{"foods": [], "total_calories": 0, "analysis": "No food detected"}}.
        Be as accurate as possible with nutritional values using standard food databases.
        """)
        
        try:
            response = self.llm.invoke(
                food_analysis_prompt.format(food_input=last_message)
            )
            
            # Parse JSON response
            food_data = json.loads(response.content)
            
            # Update state with food log
            new_food_log = state.get("food_log", [])
            current_date = datetime.now().strftime("%Y-%m-%d")
            
            for food in food_data.get("foods", []):
                food_entry = {
                    **food,
                    "date": current_date,
                    "timestamp": datetime.now().isoformat()
                }
                new_food_log.append(food_entry)
                
                # Save to database
                self.save_food_entry(food_entry)
            
            # Update daily calories
            daily_calories = state.get("daily_calories", 0) + food_data.get("total_calories", 0)
            
            return {
                "food_log": new_food_log,
                "daily_calories": daily_calories,
                "messages": [AIMessage(content=f"Added to food log: {food_data.get('analysis', 'Food logged successfully')}")],
                "current_date": current_date
            }
            
        except Exception as e:
            return {
                "messages": [AIMessage(content=f"Error analyzing food: {str(e)}. Please provide food details in a clear format.")]
            }

    def health_assessment_node(self, state: HealthAgentState) -> Dict:
        """Assess current health status and progress"""
        daily_calories = state.get("daily_calories", 0)
        daily_goal = state.get("daily_goal", 2000)
        food_log = state.get("food_log", [])
        
        # Calculate nutritional totals
        total_protein = sum(food.get("protein", 0) for food in food_log)
        total_carbs = sum(food.get("carbs", 0) for food in food_log)
        total_fat = sum(food.get("fat", 0) for food in food_log)
        total_fiber = sum(food.get("fiber", 0) for food in food_log)
        
        # Calculate progress percentage
        progress_percentage = (daily_calories / daily_goal) * 100 if daily_goal > 0 else 0
        
        health_metrics = {
            "daily_calories": daily_calories,
            "daily_goal": daily_goal,
            "progress_percentage": progress_percentage,
            "calories_remaining": daily_goal - daily_calories,
            "total_protein": total_protein,
            "total_carbs": total_carbs,
            "total_fat": total_fat,
            "total_fiber": total_fiber,
            "protein_percentage": (total_protein * 4 / daily_calories * 100) if daily_calories > 0 else 0,
            "carbs_percentage": (total_carbs * 4 / daily_calories * 100) if daily_calories > 0 else 0,
            "fat_percentage": (total_fat * 9 / daily_calories * 100) if daily_calories > 0 else 0
        }
        
        assessment_prompt = ChatPromptTemplate.from_template("""
        Based on the following health data, provide a comprehensive health assessment:
        
        Daily Calories: {daily_calories} / {daily_goal} ({progress_percentage:.1f}%)
        Calories Remaining: {calories_remaining}
        
        Macronutrients:
        - Protein: {total_protein}g ({protein_percentage:.1f}% of calories)
        - Carbs: {total_carbs}g ({carbs_percentage:.1f}% of calories)
        - Fat: {total_fat}g ({fat_percentage:.1f}% of calories)
        - Fiber: {total_fiber}g
        
        Food Log: {food_log}
        
        Please provide:
        1. Overall assessment of nutritional balance
        2. Progress toward calorie goal
        3. Macronutrient balance evaluation
        4. Areas for improvement
        5. Positive aspects to maintain
        
        Keep the response encouraging and actionable.
        """)
        
        try:
            response = self.llm.invoke(
                assessment_prompt.format(**health_metrics, food_log=food_log)
            )
            
            return {
                "health_metrics": health_metrics,
                "messages": [AIMessage(content=response.content)]
            }
            
        except Exception as e:
            return {
                "messages": [AIMessage(content=f"Error generating health assessment: {str(e)}")]
            }

    def recommendation_node(self, state: HealthAgentState) -> Dict:
        """Generate personalized health recommendations"""
        health_metrics = state.get("health_metrics", {})
        user_profile = state.get("user_profile", {})
        food_log = state.get("food_log", [])
        
        recommendation_prompt = ChatPromptTemplate.from_template("""
        Generate personalized health recommendations based on:
        
        User Profile: {user_profile}
        Health Metrics: {health_metrics}
        Recent Food Log: {food_log}
        
        Provide 5-7 specific, actionable recommendations covering:
        1. Calorie management
        2. Macronutrient optimization
        3. Meal timing and planning
        4. Food choices for better nutrition
        5. Hydration and lifestyle factors
        6. Exercise suggestions (if relevant)
        7. Long-term habit formation
        
        Make recommendations specific, achievable, and tailored to the user's current situation.
        Format as a numbered list with brief explanations.
        """)
        
        try:
            response = self.llm.invoke(
                recommendation_prompt.format(
                    user_profile=user_profile,
                    health_metrics=health_metrics,
                    food_log=food_log[-5:]  # Last 5 food entries
                )
            )
            
            # Extract recommendations (simplified parsing)
            recommendations = response.content.split('\n')
            recommendations = [r.strip() for r in recommendations if r.strip() and any(char.isdigit() for char in r[:3])]
            
            return {
                "recommendations": recommendations,
                "messages": [AIMessage(content=response.content)]
            }
            
        except Exception as e:
            return {
                "messages": [AIMessage(content=f"Error generating recommendations: {str(e)}")]
            }

    def profile_setup_node(self, state: HealthAgentState) -> Dict:
        """Set up or update user profile"""
        last_message = state["messages"][-1].content if state["messages"] else ""
        
        profile_prompt = ChatPromptTemplate.from_template("""
        Extract user profile information from the following input:
        
        User input: {user_input}
        
        Extract any available information about:
        - Age
        - Weight (in kg or lbs)
        - Height (in cm or ft/in)
        - Gender
        - Activity level (sedentary, lightly active, moderately active, very active)
        - Goal (lose weight, maintain weight, gain weight, build muscle)
        
        Return a JSON object with available information:
        {{
            "age": number_or_null,
            "weight": number_or_null,
            "height": number_or_null,
            "gender": "string_or_null",
            "activity_level": "string_or_null",
            "goal_type": "string_or_null",
            "daily_calorie_goal": calculated_goal_or_null
        }}
        
        If calculating daily calorie goal, use standard formulas:
        - BMR calculation (Harris-Benedict or Mifflin-St Jeor)
        - Adjust for activity level
        - Adjust for goal (deficit for weight loss, surplus for weight gain)
        """)
        
        try:
            response = self.llm.invoke(
                profile_prompt.format(user_input=last_message)
            )
            
            profile_data = json.loads(response.content)
            
            # Merge with existing profile
            current_profile = state.get("user_profile", {})
            updated_profile = {**current_profile, **{k: v for k, v in profile_data.items() if v is not None}}
            
            # Calculate daily goal if we have enough information
            if all(key in updated_profile for key in ["age", "weight", "height", "gender", "activity_level"]):
                daily_goal = self.calculate_daily_calorie_goal(updated_profile)
                updated_profile["daily_calorie_goal"] = daily_goal
            else:
                daily_goal = updated_profile.get("daily_calorie_goal", 2000)
            
            # Save to database
            self.save_user_profile(updated_profile)
            
            profile_summary = self.format_profile_summary(updated_profile)
            
            return {
                "user_profile": updated_profile,
                "daily_goal": daily_goal,
                "messages": [AIMessage(content=f"Profile updated!\n\n{profile_summary}")]
            }
            
        except Exception as e:
            return {
                "messages": [AIMessage(content=f"Error updating profile: {str(e)}. Please provide your information in a clear format.")]
            }

    def calculate_daily_calorie_goal(self, profile: Dict) -> int:
        """Calculate daily calorie goal using Mifflin-St Jeor equation"""
        try:
            age = profile["age"]
            weight = profile["weight"]  # assuming kg
            height = profile["height"]  # assuming cm
            gender = profile["gender"].lower()
            activity_level = profile.get("activity_level", "sedentary").lower()
            goal_type = profile.get("goal_type", "maintain").lower()
            
            # BMR calculation (Mifflin-St Jeor)
            if gender in ["male", "m"]:
                bmr = (10 * weight) + (6.25 * height) - (5 * age) + 5
            else:
                bmr = (10 * weight) + (6.25 * height) - (5 * age) - 161
            
            # Activity multipliers
            activity_multipliers = {
                "sedentary": 1.2,
                "lightly active": 1.375,
                "moderately active": 1.55,
                "very active": 1.725,
                "extremely active": 1.9
            }
            
            multiplier = activity_multipliers.get(activity_level, 1.2)
            tdee = bmr * multiplier
            
            # Adjust for goal
            if "lose" in goal_type or "weight loss" in goal_type:
                return int(tdee - 500)  # 500 calorie deficit
            elif "gain" in goal_type or "build" in goal_type:
                return int(tdee + 300)  # 300 calorie surplus
            else:
                return int(tdee)  # maintenance
                
        except Exception:
            return 2000  # default fallback

    def format_profile_summary(self, profile: Dict) -> str:
        """Format user profile for display"""
        summary = "Current Profile:\n"
        
        if profile.get("age"):
            summary += f"Age: {profile['age']} years\n"
        if profile.get("weight"):
            summary += f"Weight: {profile['weight']} kg\n"
        if profile.get("height"):
            summary += f"Height: {profile['height']} cm\n"
        if profile.get("gender"):
            summary += f"Gender: {profile['gender']}\n"
        if profile.get("activity_level"):
            summary += f"Activity Level: {profile['activity_level']}\n"
        if profile.get("goal_type"):
            summary += f"Goal: {profile['goal_type']}\n"
        if profile.get("daily_calorie_goal"):
            summary += f"Daily Calorie Goal: {profile['daily_calorie_goal']} calories\n"
            
        return summary

    def save_food_entry(self, food_entry: Dict):
        """Save food entry to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO food_log 
            (date, meal_type, food_name, quantity, calories, protein, carbs, fat, fiber, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            food_entry.get("date"),
            food_entry.get("meal_type"),
            food_entry.get("name"),
            food_entry.get("quantity"),
            food_entry.get("calories", 0),
            food_entry.get("protein", 0),
            food_entry.get("carbs", 0),
            food_entry.get("fat", 0),
            food_entry.get("fiber", 0),
            food_entry.get("timestamp")
        ))
        
        conn.commit()
        conn.close()

    def save_user_profile(self, profile: Dict):
        """Save user profile to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Check if profile exists
        cursor.execute("SELECT id FROM user_profiles WHERE id = 1")
        exists = cursor.fetchone()
        
        if exists:
            cursor.execute('''
                UPDATE user_profiles SET
                age=?, weight=?, height=?, gender=?, activity_level=?, 
                goal_type=?, daily_calorie_goal=?
                WHERE id=1
            ''', (
                profile.get("age"),
                profile.get("weight"),
                profile.get("height"),
                profile.get("gender"),
                profile.get("activity_level"),
                profile.get("goal_type"),
                profile.get("daily_calorie_goal")
            ))
        else:
            cursor.execute('''
                INSERT INTO user_profiles 
                (id, age, weight, height, gender, activity_level, goal_type, daily_calorie_goal, created_date)
                VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                profile.get("age"),
                profile.get("weight"),
                profile.get("height"),
                profile.get("gender"),
                profile.get("activity_level"),
                profile.get("goal_type"),
                profile.get("daily_calorie_goal"),
                datetime.now().isoformat()
            ))
        
        conn.commit()
        conn.close()

    def route_message(self, state: HealthAgentState) -> str:
        """Determine which node to route to based on message content"""
        if not state.get("messages"):
            return "profile_setup"
            
        last_message = state["messages"][-1].content.lower()
        
        # Check for profile-related keywords
        profile_keywords = ["age", "weight", "height", "goal", "activity", "profile", "setup"]
        if any(keyword in last_message for keyword in profile_keywords) and any(char.isdigit() for char in last_message):
            return "profile_setup"
        
        # Check for food-related keywords
        food_keywords = ["ate", "eat", "food", "meal", "breakfast", "lunch", "dinner", "snack", "calories"]
        if any(keyword in last_message for keyword in food_keywords):
            return "food_analysis"
        
        # Check for assessment/report keywords
        assessment_keywords = ["progress", "report", "assessment", "how am i doing", "summary"]
        if any(keyword in last_message for keyword in assessment_keywords):
            return "health_assessment"
        
        # Check for recommendation keywords
        recommendation_keywords = ["recommend", "suggest", "advice", "tips", "help", "improve"]
        if any(keyword in last_message for keyword in recommendation_keywords):
            return "recommendation"
        
        # Default to food analysis for ambiguous messages
        return "food_analysis"

    def create_graph(self):
        """Create the LangGraph workflow"""
        workflow = StateGraph(HealthAgentState)
        
        # Add nodes
        workflow.add_node("food_analysis", self.food_analysis_node)
        workflow.add_node("health_assessment", self.health_assessment_node)
        workflow.add_node("recommendation", self.recommendation_node)
        workflow.add_node("profile_setup", self.profile_setup_node)
        
        # Add conditional routing
        workflow.add_conditional_edges(
            "food_analysis",
            lambda state: "health_assessment" if state.get("daily_calories", 0) > 0 else END,
            {"health_assessment": "health_assessment", END: END}
        )
        
        workflow.add_edge("health_assessment", "recommendation")
        workflow.add_edge("recommendation", END)
        workflow.add_edge("profile_setup", END)
        
        # Set entry point based on routing
        workflow.set_conditional_entry_point(
            self.route_message,
            {
                "food_analysis": "food_analysis",
                "health_assessment": "health_assessment", 
                "recommendation": "recommendation",
                "profile_setup": "profile_setup"
            }
        )
        
        return workflow.compile()

# Usage example
def main():
    # Initialize the agent (you'll need to provide your OpenAI API key)
    agent = CalorieTrackingAgent(openai_api_key="your-openai-api-key")
    
    # Create the graph
    app = agent.create_graph()
    
    # Example usage
    examples = [
        "I'm 25 years old, weigh 70kg, height 175cm, male, moderately active, want to lose weight",
        "I ate 2 slices of whole wheat bread with peanut butter for breakfast",
        "Had a chicken caesar salad for lunch with grilled chicken breast",
        "How am I doing today?",
        "What recommendations do you have for me?"
    ]
    
    # Initialize state
    state = {
        "messages": [],
        "user_profile": {},
        "daily_calories": 0,
        "daily_goal": 2000,
        "food_log": [],
        "health_metrics": {},
        "recommendations": [],
        "current_date": datetime.now().strftime("%Y-%m-%d")
    }
    
    # Run examples
    for example in examples:
        print(f"\nUser: {example}")
        state["messages"].append(HumanMessage(content=example))
        
        result = app.invoke(state)
        
        if result.get("messages"):
            latest_response = result["messages"][-1].content
            print(f"Agent: {latest_response}")
        
        # Update state for next iteration
        state.update(result)
        
        print("-" * 50)

if __name__ == "__main__":
    main()