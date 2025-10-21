"""
Pattern 1: Prompt Chaining

This module demonstrates the prompt chaining pattern, where multiple LLM calls are 
sequentially connected, with each call building upon the results of the previous one.

Prompt Chaining enables:
- Multi-step reasoning and processing
- Complex task decomposition into manageable stages
- Quality gates between processing steps
- Structured data flow through multiple LLM interactions

This pattern is particularly useful for tasks that require multiple stages of analysis
or when you need to validate intermediate results before proceeding.

Example: Recipe recommendation system with nutritional analysis
"""

from typing import Optional
from datetime import datetime
from pydantic import BaseModel, Field
from openai import OpenAI
import os
import logging

# Set up logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
model = "gpt-4o"

# --------------------------------------------------------------
# Step 1: Define the data models for each chaining stage
# --------------------------------------------------------------


class RecipeQuery(BaseModel):
    """First LLM call: Analyze and validate recipe request"""

    cuisine_type: str = Field(description="Type of cuisine requested")
    dietary_restrictions: list[str] = Field(description="List of dietary restrictions")
    is_valid_recipe_request: bool = Field(
        description="Whether this text describes a recipe request"
    )
    confidence_score: float = Field(description="Confidence score between 0 and 1")


class RecipeDetails(BaseModel):
    """Second LLM call: Generate specific recipe information"""

    recipe_name: str = Field(description="Name of the recommended recipe")
    ingredients: list[str] = Field(description="List of ingredients needed")
    cooking_time: int = Field(description="Total cooking time in minutes")
    difficulty_level: str = Field(description="Difficulty level: easy, medium, or hard")
    instructions: list[str] = Field(description="Step-by-step cooking instructions")


class NutritionalAnalysis(BaseModel):
    """Third LLM call: Provide nutritional information and final recommendation"""

    calories_per_serving: int = Field(description="Estimated calories per serving")
    nutritional_highlights: list[str] = Field(description="Key nutritional benefits")
    health_rating: int = Field(description="Health rating from 1-10")
    final_recommendation: str = Field(
        description="Final recommendation message with nutritional context"
    )


# --------------------------------------------------------------
# Step 2: Define the chaining functions
# --------------------------------------------------------------


def analyze_recipe_request(user_input: str) -> RecipeQuery:
    """First LLM call to analyze and validate recipe request"""
    logger.info("Starting recipe request analysis")
    logger.debug(f"Input text: {user_input}")

    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Analyze if the text describes a recipe or cooking request. Extract cuisine type and dietary restrictions.",
            },
            {"role": "user", "content": user_input},
        ],
        response_format=RecipeQuery,
    )
    result = completion.choices[0].message.parsed
    logger.info(
        f"Analysis complete - Is recipe request: {result.is_valid_recipe_request}, Confidence: {result.confidence_score:.2f}"
    )
    logger.info(f"Cuisine: {result.cuisine_type}, Restrictions: {result.dietary_restrictions}")
    return result


def generate_recipe(query: RecipeQuery) -> RecipeDetails:
    """Second LLM call to generate specific recipe details"""
    logger.info("Generating recipe details")

    restrictions_text = ", ".join(query.dietary_restrictions) if query.dietary_restrictions else "none"
    
    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": f"Generate a detailed {query.cuisine_type} recipe with dietary restrictions: {restrictions_text}. Provide clear instructions and ingredient list.",
            },
            {"role": "user", "content": f"Create a recipe for {query.cuisine_type} cuisine with these restrictions: {restrictions_text}"},
        ],
        response_format=RecipeDetails,
    )
    result = completion.choices[0].message.parsed
    logger.info(
        f"Recipe generated - Name: {result.recipe_name}, Time: {result.cooking_time}min, Difficulty: {result.difficulty_level}"
    )
    logger.debug(f"Ingredients: {len(result.ingredients)} items, Steps: {len(result.instructions)} steps")
    return result


def analyze_nutrition(recipe: RecipeDetails) -> NutritionalAnalysis:
    """Third LLM call to provide nutritional analysis and final recommendation"""
    logger.info("Analyzing nutritional content")

    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Analyze the nutritional content of this recipe and provide health insights. Sign off with your name: Chef Nutritionist AI",
            },
            {"role": "user", "content": f"Recipe: {recipe.recipe_name}\nIngredients: {', '.join(recipe.ingredients)}\nInstructions: {' '.join(recipe.instructions)}"},
        ],
        response_format=NutritionalAnalysis,
    )
    result = completion.choices[0].message.parsed
    logger.info(f"Nutritional analysis complete - Health rating: {result.health_rating}/10, Calories: {result.calories_per_serving}")
    return result


# --------------------------------------------------------------
# Step 3: Chain the functions together
# --------------------------------------------------------------


def process_recipe_request(user_input: str) -> Optional[NutritionalAnalysis]:
    """Main function implementing the prompt chain with validation gate"""
    logger.info("Processing recipe request")
    logger.debug(f"Raw input: {user_input}")

    # First LLM call: Analyze and validate request
    recipe_query = analyze_recipe_request(user_input)

    # Gate check: Verify if it's a valid recipe request with sufficient confidence
    if (
        not recipe_query.is_valid_recipe_request
        or recipe_query.confidence_score < 0.7
    ):
        logger.warning(
            f"Gate check failed - is_recipe_request: {recipe_query.is_valid_recipe_request}, confidence: {recipe_query.confidence_score:.2f}"
        )
        return None

    logger.info("Gate check passed, proceeding with recipe generation")

    # Second LLM call: Generate detailed recipe
    recipe_details = generate_recipe(recipe_query)

    # Third LLM call: Analyze nutrition and create final recommendation
    nutritional_analysis = analyze_nutrition(recipe_details)

    logger.info("Recipe request processing completed successfully")
    return nutritional_analysis


# --------------------------------------------------------------
# Step 4: Test the chain with a valid recipe request
# --------------------------------------------------------------

print("=== Prompt Chaining Pattern Demonstration ===\n")

valid_request = "I'd like a healthy Italian pasta recipe that's vegetarian and low in calories"

result = process_recipe_request(valid_request)
if result:
    print(f"Recipe Request: {valid_request}")
    print(f"Health Rating: {result.health_rating}/10")
    print(f"Calories per serving: {result.calories_per_serving}")
    print(f"Nutritional highlights: {', '.join(result.nutritional_highlights)}")
    print(f"Final Recommendation: {result.final_recommendation}")
else:
    print("This doesn't appear to be a valid recipe request.")

print("\n" + "="*80 + "\n")

# --------------------------------------------------------------
# Step 5: Test the chain with an invalid input
# --------------------------------------------------------------

invalid_request = "What's the weather like today in New York?"

result = process_recipe_request(invalid_request)
if result:
    print(f"Recipe Request: {invalid_request}")
    print(f"Final Recommendation: {result.final_recommendation}")
else:
    print(f"Request: {invalid_request}")
    print("This doesn't appear to be a recipe request - the prompt chain correctly filtered it out.")