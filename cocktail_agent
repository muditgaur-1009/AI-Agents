from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
import json

# Define the state structure
@dataclass
class CocktailState:
    """State for the cocktail making agent"""
    user_request: str = ""
    available_ingredients: List[str] = None
    dietary_restrictions: List[str] = None
    recommended_cocktails: List[Dict] = None
    selected_cocktail: Dict = None
    missing_ingredients: List[str] = None
    preparation_steps: List[str] = None
    final_recipe: Dict = None
    messages: List[str] = None
    
    def __post_init__(self):
        if self.available_ingredients is None:
            self.available_ingredients = []
        if self.dietary_restrictions is None:
            self.dietary_restrictions = []
        if self.recommended_cocktails is None:
            self.recommended_cocktails = []
        if self.missing_ingredients is None:
            self.missing_ingredients = []
        if self.preparation_steps is None:
            self.preparation_steps = []
        if self.messages is None:
            self.messages = []

# Cocktail database
COCKTAIL_DATABASE = {
    "mojito": {
        "name": "Mojito",
        "ingredients": {
            "white rum": "60ml",
            "lime juice": "30ml",
            "mint leaves": "10 leaves",
            "sugar": "2 tsp",
            "soda water": "top up",
            "ice": "as needed"
        },
        "instructions": [
            "Muddle mint leaves and sugar in a highball glass",
            "Add lime juice and rum",
            "Fill with ice and top with soda water",
            "Stir gently and garnish with mint sprig"
        ],
        "type": "refreshing",
        "alcohol_content": "medium",
        "difficulty": "easy"
    },
    "margarita": {
        "name": "Margarita",
        "ingredients": {
            "tequila": "60ml",
            "lime juice": "30ml",
            "triple sec": "30ml",
            "salt": "for rim",
            "ice": "as needed"
        },
        "instructions": [
            "Rim glass with salt",
            "Combine tequila, lime juice, and triple sec in shaker with ice",
            "Shake vigorously for 15 seconds",
            "Strain into glass over fresh ice",
            "Garnish with lime wheel"
        ],
        "type": "citrusy",
        "alcohol_content": "high",
        "difficulty": "medium"
    },
    "old_fashioned": {
        "name": "Old Fashioned",
        "ingredients": {
            "bourbon whiskey": "60ml",
            "simple syrup": "15ml",
            "angostura bitters": "2 dashes",
            "orange peel": "1 piece",
            "ice": "as needed"
        },
        "instructions": [
            "Add simple syrup and bitters to rocks glass",
            "Add whiskey and stir",
            "Add ice cube and stir again",
            "Express orange peel oils over drink and drop in"
        ],
        "type": "classic",
        "alcohol_content": "high",
        "difficulty": "easy"
    },
    "virgin_mojito": {
        "name": "Virgin Mojito",
        "ingredients": {
            "lime juice": "30ml",
            "mint leaves": "10 leaves",
            "sugar": "2 tsp",
            "soda water": "top up",
            "ice": "as needed"
        },
        "instructions": [
            "Muddle mint leaves and sugar in a highball glass",
            "Add lime juice",
            "Fill with ice and top with soda water",
            "Stir gently and garnish with mint sprig"
        ],
        "type": "refreshing",
        "alcohol_content": "none",
        "difficulty": "easy"
    },
    "espresso_martini": {
        "name": "Espresso Martini",
        "ingredients": {
            "vodka": "60ml",
            "coffee liqueur": "30ml",
            "fresh espresso": "30ml",
            "simple syrup": "15ml",
            "coffee beans": "3 beans for garnish"
        },
        "instructions": [
            "Combine all liquid ingredients in shaker with ice",
            "Shake vigorously for 15 seconds",
            "Double strain into chilled martini glass",
            "Garnish with 3 coffee beans"
        ],
        "type": "caffeinated",
        "alcohol_content": "high",
        "difficulty": "medium"
    }
}

class CocktailAgent:
    def __init__(self):
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        graph = StateGraph(CocktailState)
        
        # Add nodes
        graph.add_node("analyze_request", self.analyze_request)
        graph.add_node("recommend_cocktails", self.recommend_cocktails)
        graph.add_node("check_ingredients", self.check_ingredients)
        graph.add_node("select_best_match", self.select_best_match)
        graph.add_node("generate_recipe", self.generate_recipe)
        graph.add_node("provide_alternatives", self.provide_alternatives)
        
        # Set entry point
        graph.set_entry_point("analyze_request")
        
        # Add edges
        graph.add_edge("analyze_request", "recommend_cocktails")
        graph.add_edge("recommend_cocktails", "check_ingredients")
        
        # Conditional edge after checking ingredients
        graph.add_conditional_edges(
            "check_ingredients",
            self.decide_next_step,
            {
                "perfect_match": "generate_recipe",
                "missing_ingredients": "provide_alternatives",
                "select_cocktail": "select_best_match"
            }
        )
        
        graph.add_edge("select_best_match", "generate_recipe")
        graph.add_edge("provide_alternatives", END)
        graph.add_edge("generate_recipe", END)
        
        return graph.compile()
    
    def analyze_request(self, state: CocktailState) -> CocktailState:
        """Analyze the user's cocktail request"""
        request = state.user_request.lower()
        state.messages.append(f"🍹 Analyzing your request: '{state.user_request}'")
        
        # Extract preferences from request
        if "virgin" in request or "non-alcoholic" in request or "mocktail" in request:
            state.dietary_restrictions.append("no_alcohol")
        
        if "sweet" in request:
            state.dietary_restrictions.append("sweet")
        elif "sour" in request or "citrus" in request:
            state.dietary_restrictions.append("citrusy")
        elif "strong" in request:
            state.dietary_restrictions.append("high_alcohol")
        
        return state
    
    def recommend_cocktails(self, state: CocktailState) -> CocktailState:
        """Recommend cocktails based on user preferences"""
        recommendations = []
        
        for cocktail_id, cocktail_data in COCKTAIL_DATABASE.items():
            score = 0
            
            # Score based on dietary restrictions
            if "no_alcohol" in state.dietary_restrictions:
                if cocktail_data["alcohol_content"] == "none":
                    score += 10
                else:
                    continue  # Skip alcoholic drinks
            
            if "sweet" in state.dietary_restrictions and "sugar" in str(cocktail_data["ingredients"]).lower():
                score += 5
            
            if "citrusy" in state.dietary_restrictions and cocktail_data["type"] == "citrusy":
                score += 5
            
            if "high_alcohol" in state.dietary_restrictions and cocktail_data["alcohol_content"] == "high":
                score += 5
            
            # Add base score for all cocktails
            score += 3
            
            recommendations.append({
                "id": cocktail_id,
                "data": cocktail_data,
                "score": score
            })
        
        # Sort by score
        recommendations.sort(key=lambda x: x["score"], reverse=True)
        state.recommended_cocktails = recommendations[:3]  # Top 3 recommendations
        
        cocktail_names = [r["data"]["name"] for r in state.recommended_cocktails]
        state.messages.append(f"🎯 Top recommendations: {', '.join(cocktail_names)}")
        
        return state
    
    def check_ingredients(self, state: CocktailState) -> CocktailState:
        """Check available ingredients against recommended cocktails"""
        if not state.available_ingredients:
            state.messages.append("ℹ️  No ingredient list provided. Will recommend based on preferences only.")
            return state
        
        available_lower = [ing.lower() for ing in state.available_ingredients]
        
        for recommendation in state.recommended_cocktails:
            missing = []
            cocktail_ingredients = recommendation["data"]["ingredients"].keys()
            
            for ingredient in cocktail_ingredients:
                if ingredient.lower() not in available_lower:
                    missing.append(ingredient)
            
            recommendation["missing_ingredients"] = missing
            recommendation["can_make"] = len(missing) == 0
        
        return state
    
    def decide_next_step(self, state: CocktailState) -> str:
        """Decide the next step based on ingredient availability"""
        if not state.available_ingredients:
            return "select_cocktail"
        
        # Check if we have a perfect match (can make cocktail with available ingredients)
        perfect_matches = [r for r in state.recommended_cocktails if r.get("can_make", False)]
        
        if perfect_matches:
            state.selected_cocktail = perfect_matches[0]
            return "perfect_match"
        
        # Check if we have cocktails with minimal missing ingredients
        minimal_missing = min(len(r.get("missing_ingredients", [])) for r in state.recommended_cocktails)
        
        if minimal_missing <= 2:  # If missing 2 or fewer ingredients
            return "select_cocktail"
        else:
            return "missing_ingredients"
    
    def select_best_match(self, state: CocktailState) -> CocktailState:
        """Select the best cocktail match"""
        if not state.selected_cocktail:
            # Find cocktail with fewest missing ingredients
            best_match = min(
                state.recommended_cocktails,
                key=lambda x: len(x.get("missing_ingredients", []))
            )
            state.selected_cocktail = best_match
        
        missing_count = len(state.selected_cocktail.get("missing_ingredients", []))
        if missing_count > 0:
            missing_items = ", ".join(state.selected_cocktail["missing_ingredients"])
            state.messages.append(f"⚠️  Selected {state.selected_cocktail['data']['name']} - Missing: {missing_items}")
        else:
            state.messages.append(f"✅ Perfect match: {state.selected_cocktail['data']['name']}")
        
        return state
    
    def generate_recipe(self, state: CocktailState) -> CocktailState:
        """Generate the final recipe"""
        cocktail = state.selected_cocktail["data"]
        
        recipe = {
            "name": cocktail["name"],
            "ingredients": cocktail["ingredients"],
            "instructions": cocktail["instructions"],
            "difficulty": cocktail["difficulty"],
            "type": cocktail["type"]
        }
        
        state.final_recipe = recipe
        state.messages.append(f"📝 Generated complete recipe for {cocktail['name']}")
        
        return state
    
    def provide_alternatives(self, state: CocktailState) -> CocktailState:
        """Provide alternatives when too many ingredients are missing"""
        alternatives = []
        
        for recommendation in state.recommended_cocktails:
            missing_count = len(recommendation.get("missing_ingredients", []))
            alternatives.append({
                "name": recommendation["data"]["name"],
                "missing_count": missing_count,
                "missing_items": recommendation.get("missing_ingredients", [])
            })
        
        alternatives.sort(key=lambda x: x["missing_count"])
        
        state.messages.append("🔄 Here are some alternatives with required shopping items:")
        for alt in alternatives[:2]:  # Show top 2 alternatives
            missing_str = ", ".join(alt["missing_items"])
            state.messages.append(f"   • {alt['name']}: Need to buy {missing_str}")
        
        return state
    
    def make_cocktail(self, request: str, available_ingredients: List[str] = None) -> Dict[str, Any]:
        """Main method to make a cocktail recommendation"""
        initial_state = CocktailState(
            user_request=request,
            available_ingredients=available_ingredients or []
        )
        
        # Run the graph
        result = self.graph.invoke(initial_state)
        
        # Format output
        output = {
            "messages": result.messages,
            "recommended_cocktails": [r["data"]["name"] for r in result.recommended_cocktails],
            "selected_cocktail": result.selected_cocktail["data"]["name"] if result.selected_cocktail else None,
            "final_recipe": result.final_recipe
        }
        
        return output

# Example usage
if __name__ == "__main__":
    # Initialize the agent
    cocktail_agent = CocktailAgent()
    
    # Example 1: Basic request with no ingredients specified
    print("=== Example 1: Basic Request ===")
    result1 = cocktail_agent.make_cocktail("I want something refreshing")
    
    for msg in result1["messages"]:
        print(msg)
    
    if result1["final_recipe"]:
        recipe = result1["final_recipe"]
        print(f"\n🍹 {recipe['name']} Recipe:")
        print("📋 Ingredients:")
        for ingredient, amount in recipe["ingredients"].items():
            print(f"   • {ingredient}: {amount}")
        print("\n📝 Instructions:")
        for i, step in enumerate(recipe["instructions"], 1):
            print(f"   {i}. {step}")
    
    print("\n" + "="*50 + "\n")
    
    # Example 2: Request with available ingredients
    print("=== Example 2: With Available Ingredients ===")
    available_ingredients = ["vodka", "coffee liqueur", "fresh espresso", "simple syrup"]
    result2 = cocktail_agent.make_cocktail("I want something with coffee", available_ingredients)
    
    for msg in result2["messages"]:
        print(msg)
    
    if result2["final_recipe"]:
        recipe = result2["final_recipe"]
        print(f"\n🍹 {recipe['name']} Recipe:")
        print("📋 Ingredients:")
        for ingredient, amount in recipe["ingredients"].items():
            print(f"   • {ingredient}: {amount}")
        print("\n📝 Instructions:")
        for i, step in enumerate(recipe["instructions"], 1):
            print(f"   {i}. {step}")
    
    print("\n" + "="*50 + "\n")
    
    # Example 3: Virgin/Non-alcoholic request
    print("=== Example 3: Virgin Cocktail ===")
    result3 = cocktail_agent.make_cocktail("I want a virgin mojito")
    
    for msg in result3["messages"]:
        print(msg)
    
    if result3["final_recipe"]:
        recipe = result3["final_recipe"]
        print(f"\n🍹 {recipe['name']} Recipe:")
        print("📋 Ingredients:")
        for ingredient, amount in recipe["ingredients"].items():
            print(f"   • {ingredient}: {amount}")
        print("\n📝 Instructions:")
        for i, step in enumerate(recipe["instructions"], 1):
            print(f"   {i}. {step}")

# Additional utility functions
def add_custom_cocktail(name: str, ingredients: Dict[str, str], instructions: List[str], 
                       cocktail_type: str = "custom", alcohol_content: str = "medium", 
                       difficulty: str = "medium"):
    """Add a custom cocktail to the database"""
    COCKTAIL_DATABASE[name.lower().replace(" ", "_")] = {
        "name": name,
        "ingredients": ingredients,
        "instructions": instructions,
        "type": cocktail_type,
        "alcohol_content": alcohol_content,
        "difficulty": difficulty
    }

def get_shopping_list(cocktail_names: List[str]) -> Dict[str, str]:
    """Generate a shopping list for multiple cocktails"""
    all_ingredients = {}
    
    for name in cocktail_names:
        cocktail_id = name.lower().replace(" ", "_")
        if cocktail_id in COCKTAIL_DATABASE:
            cocktail = COCKTAIL_DATABASE[cocktail_id]
            for ingredient, amount in cocktail["ingredients"].items():
                if ingredient in all_ingredients:
                    all_ingredients[ingredient] += f" + {amount}"
                else:
                    all_ingredients[ingredient] = amount
    
    return all_ingredients