"""
Building Block 4: Agent Validation

This module demonstrates how agents can produce structured, validated outputs that conform 
to predefined schemas. Agent validation ensures reliable data extraction and consistent 
formatting for downstream processing.

Agent Validation provides:
- Schema-enforced output structure
- Type safety and data consistency  
- Reliable parsing of unstructured input
- Integration-ready data formats

This is crucial for agents that need to interface with other systems or databases 
that require specific data formats.

More info: https://platform.openai.com/docs/guides/structured-outputs?api-mode=responses
"""

from openai import OpenAI
from pydantic import BaseModel
from typing import Optional


class BookRecommendation(BaseModel):
    """
    Structured schema for book recommendation data.
    Ensures consistent format for book recommendation systems.
    
    More info: https://docs.pydantic.dev
    """
    title: str
    author: str  
    genre: str
    rating: int  # 1-5 scale
    reason: str
    isbn: Optional[str] = None


def agent_with_validation(user_input: str) -> BookRecommendation:
    """
    Demonstrates how agents can extract and validate structured data from natural language.
    This example focuses on book recommendation extraction with schema validation.
    """
    client = OpenAI()
    response = client.responses.parse(
        model="gpt-4o",
        input=[
            {
                "role": "system",
                "content": "Extract book recommendation details from user input. Provide a rating from 1-5 and explain your reasoning in 200 words or less.",
            },
            {"role": "user", "content": user_input},
        ],
        text_format=BookRecommendation,
    )
    return response.output_parsed


if __name__ == "__main__":
    # Example: Extract structured book recommendation from natural language
    user_request = """
    I'm looking for a good science fiction novel to read during my vacation. 
    I really enjoyed Dune and The Martian. Something with space exploration would be perfect!
    """
    
    print("=== Agent Validation Demonstration ===")
    print(f"User Input: {user_request.strip()}\n")
    
    validated_output = agent_with_validation(user_input=user_request)
    
    print("Validated Structured Output:")
    print(validated_output.model_dump_json(indent=2))
    print(f"\nExtracted Recommendation: '{validated_output.title}' by {validated_output.author}")
    print(f"Rating: {validated_output.rating}/5 - {validated_output.reason}")