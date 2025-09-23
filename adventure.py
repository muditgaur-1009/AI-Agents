"""
Adventure Activity Planner using LangGraph
A comprehensive system for planning weekend adventures with location finding,
pricing research, and Google Calendar integration.
"""

from typing import Dict, List, Optional, TypedDict, Annotated
from datetime import datetime, timedelta
import json
import operator
from dataclasses import dataclass, asdict

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor, ToolInvocation
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.pydantic_v1 import BaseModel, Field


# Data Models
@dataclass
class Activity:
    name: str
    location: str
    price: float
    duration_hours: int
    difficulty: str
    type: str
    description: str
    founder_company: str
    contact_info: str
    coordinates: Dict[str, float]
    rating: float
    booking_url: Optional[str] = None

@dataclass
class WeekendPlan:
    saturday_activities: List[Activity]
    sunday_activities: List[Activity]
    total_cost: float
    estimated_duration: int


# Pydantic Models for Structured Output
class ActivityModel(BaseModel):
    name: str = Field(description="Name of the adventure activity")
    location: str = Field(description="Specific location with city and state")
    price: float = Field(description="Price in USD")
    duration_hours: int = Field(description="Duration in hours")
    difficulty: str = Field(description="Difficulty level: Beginner, Intermediate, Advanced")
    type: str = Field(description="Activity type: Outdoor, Water Sports, Adventure, etc.")
    description: str = Field(description="Brief description of the activity")
    founder_company: str = Field(description="Company or organization offering the activity")
    contact_info: str = Field(description="Phone number or email")
    coordinates: Dict[str, float] = Field(description="Latitude and longitude")
    rating: float = Field(description="Rating out of 5.0")


class WeekendPlanModel(BaseModel):
    saturday_activities: List[ActivityModel]
    sunday_activities: List[ActivityModel]
    total_cost: float
    estimated_duration: int


# State Management
class PlannerState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    user_preferences: Dict
    current_location: Optional[Dict[str, float]]
    found_activities: List[Activity]
    weekend_plan: Optional[WeekendPlan]
    calendar_events: List[Dict]
    search_results: List[Dict]
    errors: List[str]


# Tools
@tool
def search_adventure_activities(query: str, location: str, budget_max: float) -> List[Dict]:
    """
    Search for adventure activities in a specific location within budget.
    
    Args:
        query: Type of activity (e.g., "rock climbing", "hiking", "water sports")
        location: Location to search (city, state)
        budget_max: Maximum budget per activity
    
    Returns:
        List of activities with details
    """
    # Mock data - in real implementation, this would call external APIs
    mock_activities = [
        {
            "name": "Rock Climbing Adventure",
            "location": f"Red Rocks, {location}",
            "price": 45.0,
            "duration_hours": 4,
            "difficulty": "Intermediate",
            "type": "Outdoor Adventure",
            "description": "Scale stunning red sandstone cliffs with certified guides",
            "founder_company": "Mountain Adventures LLC",
            "contact_info": "(555) 123-4567",
            "coordinates": {"lat": 36.1349, "lng": -115.4194},
            "rating": 4.8,
            "booking_url": "https://mountainadventures.com/book"
        },
        {
            "name": "White Water Rafting",
            "location": f"Colorado River near {location}",
            "price": 89.0,
            "duration_hours": 6,
            "difficulty": "Advanced",
            "type": "Water Sports",
            "description": "Navigate thrilling Class IV rapids through scenic canyons",
            "founder_company": "Rapids & Rivers Co.",
            "contact_info": "(555) 234-5678",
            "coordinates": {"lat": 39.7392, "lng": -106.9003},
            "rating": 4.9
        },
        {
            "name": "Hiking & Photography Tour",
            "location": f"National Park near {location}",
            "price": 25.0,
            "duration_hours": 5,
            "difficulty": "Beginner",
            "type": "Nature Adventure",
            "description": "Capture stunning landscapes while hiking scenic trails",
            "founder_company": "Nature Lens Adventures",
            "contact_info": "(555) 345-6789",
            "coordinates": {"lat": 35.6118, "lng": -83.4895},
            "rating": 4.6
        }
    ]
    
    # Filter by budget and query
    filtered = [
        activity for activity in mock_activities 
        if activity["price"] <= budget_max and 
        any(term.lower() in activity["name"].lower() or term.lower() in activity["type"].lower() 
            for term in query.split())
    ]
    
    return filtered[:5]  # Return top 5 results


@tool  
def get_location_coordinates(location: str) -> Dict[str, float]:
    """
    Get coordinates for a location.
    
    Args:
        location: Location name (city, state)
        
    Returns:
        Dictionary with lat/lng coordinates
    """
    # Mock geocoding - in real implementation, use Google Maps API
    mock_coordinates = {
        "denver, colorado": {"lat": 39.7392, "lng": -104.9903},
        "las vegas, nevada": {"lat": 36.1699, "lng": -115.1398},
        "seattle, washington": {"lat": 47.6062, "lng": -122.3321},
        "austin, texas": {"lat": 30.2672, "lng": -97.7431},
    }
    
    return mock_coordinates.get(location.lower(), {"lat": 40.0, "lng": -100.0})


@tool
def create_calendar_event(event_data: Dict) -> Dict:
    """
    Create a Google Calendar event.
    
    Args:
        event_data: Event details including title, start_time, end_time, location, description
        
    Returns:
        Created event details
    """
    # Mock calendar creation - in real implementation, use Google Calendar API
    event_id = f"event_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    return {
        "event_id": event_id,
        "status": "created",
        "calendar_link": f"https://calendar.google.com/event?eid={event_id}",
        **event_data
    }


@tool
def set_reminder(reminder_data: Dict) -> Dict:
    """
    Set a reminder for an activity.
    
    Args:
        reminder_data: Reminder details including time, message, type
        
    Returns:
        Reminder confirmation
    """
    return {
        "reminder_id": f"rem_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "status": "set",
        "message": reminder_data.get("message", "Adventure activity reminder"),
        "time": reminder_data.get("time"),
        "type": reminder_data.get("type", "notification")
    }


# LLM Setup
llm = ChatOpenAI(temperature=0.7, model="gpt-3.5-turbo")
tools = [search_adventure_activities, get_location_coordinates, create_calendar_event, set_reminder]
tool_executor = ToolExecutor(tools)


# Node Functions
def planning_agent(state: PlannerState) -> PlannerState:
    """Main planning agent that coordinates the adventure planning process."""
    
    planning_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert adventure activity planner. Your role is to:

1. Analyze user preferences for adventure activities
2. Consider their location, budget, and time constraints  
3. Coordinate with tools to find suitable activities
4. Create an optimal weekend itinerary
5. Handle calendar scheduling and reminders

Current user preferences: {preferences}
Available tools: search_adventure_activities, get_location_coordinates, create_calendar_event, set_reminder

Provide your analysis and next steps in a clear, structured format."""),
        ("user", "{input}")
    ])
    
    preferences = state.get("user_preferences", {})
    last_message = state["messages"][-1] if state["messages"] else HumanMessage(content="Plan weekend adventures")
    
    formatted_prompt = planning_prompt.format(
        preferences=json.dumps(preferences, indent=2),
        input=last_message.content
    )
    
    response = llm.invoke([HumanMessage(content=formatted_prompt)])
    
    return {
        **state,
        "messages": [response]
    }


def activity_finder(state: PlannerState) -> PlannerState:
    """Find adventure activities based on user preferences."""
    
    finder_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are specialized in finding adventure activities. Based on user preferences:

Location: {location}
Budget per activity: ${budget}
Activity types: {activity_types}
Difficulty level: {difficulty}
Duration preference: {duration}

Use the search_adventure_activities tool to find suitable options. 
Search for each activity type separately to get comprehensive results.
Focus on activities that match the user's adventure spirit and fitness level.

Format your tool calls properly and provide engaging descriptions."""),
        ("user", "Find adventure activities matching my preferences")
    ])
    
    preferences = state.get("user_preferences", {})
    location = preferences.get("location", "Denver, Colorado")
    budget = preferences.get("budget_per_activity", 100)
    activity_types = preferences.get("activity_types", ["hiking", "climbing"])
    difficulty = preferences.get("difficulty", "Intermediate")
    duration = preferences.get("duration_hours", "3-6 hours")
    
    formatted_prompt = finder_prompt.format(
        location=location,
        budget=budget,
        activity_types=", ".join(activity_types),
        difficulty=difficulty,
        duration=duration
    )
    
    response = llm.invoke([HumanMessage(content=formatted_prompt)])
    
    # Execute tool calls to find activities
    activities = []
    for activity_type in activity_types:
        try:
            tool_result = tool_executor.invoke(
                ToolInvocation(
                    tool="search_adventure_activities",
                    tool_input={
                        "query": activity_type,
                        "location": location,
                        "budget_max": budget
                    }
                )
            )
            activities.extend(tool_result)
        except Exception as e:
            print(f"Error finding {activity_type} activities: {e}")
    
    # Convert to Activity objects
    activity_objects = []
    for act_data in activities:
        try:
            activity_objects.append(Activity(**act_data))
        except Exception as e:
            print(f"Error creating activity object: {e}")
    
    return {
        **state,
        "found_activities": activity_objects,
        "messages": [response]
    }


def itinerary_optimizer(state: PlannerState) -> PlannerState:
    """Create an optimized weekend itinerary from found activities."""
    
    optimizer_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert itinerary optimizer for adventure activities. 

Available activities: {activities}
User preferences: {preferences}

Create an optimal 2-day weekend plan considering:
- Activity duration and energy requirements
- Travel time between locations
- Logical flow (easier activities first, build up intensity)
- Weather considerations
- Rest and meal breaks
- Total budget constraints

Distribute activities across Saturday and Sunday.
Provide specific time slots and reasoning for your choices.
Consider the user's fitness level and experience.

Output your plan in a structured format with clear time slots."""),
        ("user", "Create an optimal weekend adventure itinerary")
    ])
    
    activities = state.get("found_activities", [])
    preferences = state.get("user_preferences", {})
    
    # Convert activities to dict format for prompt
    activities_data = [asdict(activity) for activity in activities]
    
    formatted_prompt = optimizer_prompt.format(
        activities=json.dumps(activities_data, indent=2),
        preferences=json.dumps(preferences, indent=2)
    )
    
    response = llm.invoke([HumanMessage(content=formatted_prompt)])
    
    # Create optimized plan (simplified logic)
    saturday_activities = activities[:2] if len(activities) >= 2 else activities
    sunday_activities = activities[2:4] if len(activities) > 2 else []
    
    total_cost = sum(act.price for act in saturday_activities + sunday_activities)
    total_duration = sum(act.duration_hours for act in saturday_activities + sunday_activities)
    
    weekend_plan = WeekendPlan(
        saturday_activities=saturday_activities,
        sunday_activities=sunday_activities,
        total_cost=total_cost,
        estimated_duration=total_duration
    )
    
    return {
        **state,
        "weekend_plan": weekend_plan,
        "messages": [response]
    }


def calendar_scheduler(state: PlannerState) -> PlannerState:
    """Schedule activities in Google Calendar with reminders."""
    
    scheduler_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are responsible for scheduling adventure activities in Google Calendar.

Weekend Plan: {plan}

For each activity, create calendar events with:
- Proper start/end times (next Saturday/Sunday)
- Detailed descriptions including contact info and pricing
- Location information
- Appropriate reminders (1 hour before, day before)

Use the create_calendar_event and set_reminder tools.
Ensure events don't overlap and include buffer time for travel."""),
        ("user", "Schedule my weekend adventure activities")
    ])
    
    weekend_plan = state.get("weekend_plan")
    if not weekend_plan:
        return state
    
    # Get next Saturday date
    today = datetime.now()
    days_until_saturday = (5 - today.weekday()) % 7  # 5 = Saturday
    if days_until_saturday == 0 and today.hour > 18:  # If it's Saturday evening, plan for next week
        days_until_saturday = 7
    next_saturday = today + timedelta(days=days_until_saturday)
    
    calendar_events = []
    current_time = next_saturday.replace(hour=9, minute=0, second=0, microsecond=0)
    
    # Schedule Saturday activities
    for activity in weekend_plan.saturday_activities:
        end_time = current_time + timedelta(hours=activity.duration_hours)
        
        event_data = {
            "title": f"Adventure: {activity.name}",
            "start_time": current_time.isoformat(),
            "end_time": end_time.isoformat(),
            "location": activity.location,
            "description": f"{activity.description}\n\nCompany: {activity.founder_company}\nContact: {activity.contact_info}\nPrice: ${activity.price}\nDifficulty: {activity.difficulty}"
        }
        
        try:
            created_event = tool_executor.invoke(
                ToolInvocation(
                    tool="create_calendar_event",
                    tool_input=event_data
                )
            )
            calendar_events.append(created_event)
            
            # Set reminder
            reminder_data = {
                "time": (current_time - timedelta(hours=1)).isoformat(),
                "message": f"Adventure activity '{activity.name}' starts in 1 hour!",
                "type": "notification"
            }
            
            tool_executor.invoke(
                ToolInvocation(
                    tool="set_reminder", 
                    tool_input=reminder_data
                )
            )
            
        except Exception as e:
            print(f"Error scheduling {activity.name}: {e}")
        
        current_time = end_time + timedelta(hours=1)  # 1 hour buffer
    
    # Schedule Sunday activities
    current_time = next_saturday.replace(hour=9, minute=0) + timedelta(days=1)
    
    for activity in weekend_plan.sunday_activities:
        end_time = current_time + timedelta(hours=activity.duration_hours)
        
        event_data = {
            "title": f"Adventure: {activity.name}",
            "start_time": current_time.isoformat(),
            "end_time": end_time.isoformat(),
            "location": activity.location,
            "description": f"{activity.description}\n\nCompany: {activity.founder_company}\nContact: {activity.contact_info}\nPrice: ${activity.price}\nDifficulty: {activity.difficulty}"
        }
        
        try:
            created_event = tool_executor.invoke(
                ToolInvocation(
                    tool="create_calendar_event",
                    tool_input=event_data
                )
            )
            calendar_events.append(created_event)
            
        except Exception as e:
            print(f"Error scheduling {activity.name}: {e}")
        
        current_time = end_time + timedelta(hours=1)
    
    response_message = f"Successfully scheduled {len(calendar_events)} adventure activities for your weekend!"
    
    return {
        **state,
        "calendar_events": calendar_events,
        "messages": [AIMessage(content=response_message)]
    }


def should_continue(state: PlannerState) -> str:
    """Determine next step in the planning workflow."""
    
    if not state.get("found_activities"):
        return "find_activities"
    elif not state.get("weekend_plan"):
        return "optimize_itinerary"
    elif not state.get("calendar_events"):
        return "schedule_calendar"
    else:
        return END


# Build the Graph
def create_adventure_planner():
    """Create the LangGraph workflow for adventure planning."""
    
    workflow = StateGraph(PlannerState)
    
    # Add nodes
    workflow.add_node("planner", planning_agent)
    workflow.add_node("find_activities", activity_finder)
    workflow.add_node("optimize_itinerary", itinerary_optimizer)
    workflow.add_node("schedule_calendar", calendar_scheduler)
    
    # Add edges
    workflow.set_entry_point("planner")
    
    workflow.add_conditional_edges(
        "planner",
        should_continue,
        {
            "find_activities": "find_activities",
            "optimize_itinerary": "optimize_itinerary", 
            "schedule_calendar": "schedule_calendar",
            END: END
        }
    )
    
    workflow.add_conditional_edges(
        "find_activities",
        should_continue,
        {
            "optimize_itinerary": "optimize_itinerary",
            END: END
        }
    )
    
    workflow.add_conditional_edges(
        "optimize_itinerary", 
        should_continue,
        {
            "schedule_calendar": "schedule_calendar",
            END: END
        }
    )
    
    workflow.add_edge("schedule_calendar", END)
    
    return workflow.compile()


# Main Application
class AdventurePlanner:
    """Main adventure planner application."""
    
    def __init__(self):
        self.workflow = create_adventure_planner()
        
    def plan_weekend_adventure(self, user_preferences: Dict) -> Dict:
        """
        Plan a weekend adventure based on user preferences.
        
        Args:
            user_preferences: Dict containing user preferences like location, budget, activity types
            
        Returns:
            Dict with complete adventure plan and calendar events
        """
        
        initial_state = PlannerState(
            messages=[HumanMessage(content="Plan my weekend adventure activities")],
            user_preferences=user_preferences,
            current_location=None,
            found_activities=[],
            weekend_plan=None,
            calendar_events=[],
            search_results=[],
            errors=[]
        )
        
        try:
            result = self.workflow.invoke(initial_state)
            
            return {
                "success": True,
                "weekend_plan": result.get("weekend_plan"),
                "calendar_events": result.get("calendar_events", []),
                "total_activities": len(result.get("found_activities", [])),
                "messages": [msg.content for msg in result.get("messages", [])]
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "weekend_plan": None,
                "calendar_events": []
            }


# Usage Example
if __name__ == "__main__":
    # Initialize the planner
    planner = AdventurePlanner()
    
    # Define user preferences
    user_prefs = {
        "location": "Denver, Colorado",
        "budget_per_activity": 75,
        "activity_types": ["hiking", "rock climbing", "mountain biking"],
        "difficulty": "Intermediate",
        "duration_hours": "4-6 hours",
        "group_size": 2,
        "fitness_level": "Good",
        "experience_level": "Some experience with outdoor activities"
    }
    
    # Plan the weekend
    result = planner.plan_weekend_adventure(user_prefs)
    
    if result["success"]:
        print("🏔️  Weekend Adventure Plan Created Successfully!")
        print(f"📅 Total activities planned: {result['total_activities']}")
        print(f"📆 Calendar events created: {len(result['calendar_events'])}")
        
        if result["weekend_plan"]:
            plan = result["weekend_plan"]
            print(f"💰 Total estimated cost: ${plan.total_cost}")
            print(f"⏰ Total duration: {plan.estimated_duration} hours")
            
            print("\n📍 Saturday Activities:")
            for activity in plan.saturday_activities:
                print(f"  • {activity.name} at {activity.location} (${activity.price})")
            
            print("\n📍 Sunday Activities:")  
            for activity in plan.sunday_activities:
                print(f"  • {activity.name} at {activity.location} (${activity.price})")
        
    else:
        print(f"❌ Planning failed: {result['error']}")

# Installation requirements:
"""
pip install langgraph langchain langchain-openai langchain-core
"""

# Environment variables needed:
"""
OPENAI_API_KEY=your_openai_api_key
GOOGLE_CALENDAR_API_KEY=your_google_calendar_api_key (for real implementation)
"""