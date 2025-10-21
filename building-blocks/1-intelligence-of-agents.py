"""
Building Block 1: Intelligence of Agents

This module demonstrates the core intelligence layer of AI agents - the fundamental ability 
to process natural language inputs and generate contextually appropriate responses using LLMs.

Intelligence represents the "cognitive core" that:
- Understands user queries and instructions
- Processes information and makes inferences
- Generates human-like responses based on context

This is the foundation upon which all other agent capabilities are built.

More info: https://platform.openai.com/docs/guides/text?api-mode=responses
"""

from openai import OpenAI


def demonstrate_agent_intelligence(user_query: str) -> str:
    """
    Demonstrates basic agent intelligence through natural language processing.
    This shows how an agent can understand and respond to culinary questions.
    """
    client = OpenAI()
    response = client.responses.create(model="gpt-4o", input=user_query)
    return response.output_text


if __name__ == "__main__":
    # Example: Agent intelligence in culinary assistance
    culinary_query = "What are the key techniques for making perfect pasta carbonara?"
    result = demonstrate_agent_intelligence(user_query=culinary_query)
    print("Agent Intelligence Demonstration:")
    print(f"Query: {culinary_query}")
    print(f"Response: {result}")