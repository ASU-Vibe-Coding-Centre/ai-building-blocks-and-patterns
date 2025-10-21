"""
Building Block 2: Agent Memory

This module demonstrates how agents maintain conversational context and memory across 
multiple interactions, enabling coherent multi-turn conversations.

Agent Memory provides:
- Conversation history tracking
- Context persistence across interactions  
- Ability to reference previous exchanges
- Coherent dialogue flow

Without memory, each interaction is isolated. With memory, agents can build upon 
previous context to provide more meaningful and connected responses.

More info: https://platform.openai.com/docs/guides/conversation-state?api-mode=responses
"""

from openai import OpenAI

client = OpenAI()


def ask_travel_advice_without_memory():
    """Demonstrates agent response without conversational memory."""
    response = client.responses.create(
        model="gpt-4o-mini",
        input=[
            {"role": "user", "content": "What's the best time to visit Japan for cherry blossoms?"},
        ],
    )
    return response.output_text


def ask_followup_without_memory():
    """Shows how agents lose context without memory."""
    response = client.responses.create(
        model="gpt-4o-mini",
        input=[
            {"role": "user", "content": "What about the weather during that time?"},
        ],
    )
    return response.output_text


def ask_followup_with_memory(initial_response: str):
    """Demonstrates how memory enables contextual follow-up responses."""
    response = client.responses.create(
        model="gpt-4o-mini",
        input=[
            {"role": "user", "content": "What's the best time to visit Japan for cherry blossoms?"},
            {"role": "assistant", "content": initial_response},
            {"role": "user", "content": "What about the weather during that time?"},
        ],
    )
    return response.output_text


if __name__ == "__main__":
    print("=== Agent Memory Demonstration ===\n")
    
    # First: Ask about travel timing
    initial_response = ask_travel_advice_without_memory()
    print("Initial Query Response:")
    print(initial_response, "\n")

    # Second: Ask follow-up without memory (agent loses context)
    confused_response = ask_followup_without_memory()
    print("Follow-up WITHOUT Memory (agent confused):")
    print(confused_response, "\n")

    # Third: Ask follow-up with memory (agent maintains context)
    memory_response = ask_followup_with_memory(initial_response)
    print("Follow-up WITH Memory (agent remembers context):")
    print(memory_response)