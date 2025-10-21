"""
Building Block 3: Tool Access

This module demonstrates how agents can access and utilize external tools to perform 
real-world actions beyond text generation. Tool access transforms agents from purely 
conversational systems into functional assistants.

Tool Access enables agents to:
- Make API calls to external services
- Perform calculations and data processing
- Interact with databases and file systems
- Execute specific functions based on user needs

This capability bridges the gap between language understanding and practical execution.

More info: https://platform.openai.com/docs/guides/function-calling?api-mode=responses
"""

import json
import requests
from openai import OpenAI


def get_stock_price(symbol: str):
    """
    Simulated stock price lookup tool.
    In a real implementation, this would call a financial API.
    """
    # Simulated stock prices for demonstration
    stock_data = {
        "AAPL": 175.50,
        "GOOGL": 2650.30, 
        "MSFT": 380.25,
        "TSLA": 250.75,
        "AMZN": 3200.15
    }
    return stock_data.get(symbol.upper(), 100.00)  # Default price if not found


def execute_tool(name: str, args: dict):
    """Route tool calls to appropriate functions."""
    if name == "get_stock_price":
        return get_stock_price(**args)
    raise ValueError(f"Unknown tool: {name}")


def agent_with_tool_access(user_request: str) -> str:
    """
    Demonstrates an agent that can access external tools to fulfill user requests.
    This example focuses on financial data lookup capabilities.
    """
    client = OpenAI()

    # Define available tools for the agent
    available_tools = [
        {
            "type": "function",
            "name": "get_stock_price",
            "description": "Get current stock price for a given company symbol (e.g., AAPL, GOOGL).",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string", 
                        "description": "Stock symbol (e.g., AAPL for Apple Inc.)"
                    },
                },
                "required": ["symbol"],
                "additionalProperties": False,
            },
            "strict": True,
        }
    ]

    conversation_history = [{"role": "user", "content": user_request}]

    # Step 1: Initial agent response with tool access
    response = client.responses.create(
        model="gpt-4o",
        input=conversation_history,
        tools=available_tools,
    )

    print(response.output)

    # Step 2: Process any tool calls the agent wants to make
    for tool_call in response.output:
        if tool_call.type == "function_call":
            # Step 3: Execute the requested tool
            tool_name = tool_call.name
            tool_args = json.loads(tool_call.arguments)
            tool_result = execute_tool(tool_name, tool_args)

            # Step 4: Add tool execution to conversation history
            conversation_history.append(tool_call)
            conversation_history.append(
                {
                    "type": "function_call_output",
                    "call_id": tool_call.call_id,
                    "output": str(tool_result),
                }
            )

    # Step 5: Generate final response incorporating tool results
    final_response = client.responses.create(
        model="gpt-4o",
        input=conversation_history,
        tools=available_tools,
    )

    return final_response.output_text


if __name__ == "__main__":
    # Example: Agent using tools for financial analysis
    financial_query = "What's the current stock price of Apple, Microsoft and Tesla? Which one would be a better investment?"
    
    print("=== Tool Access Demonstration ===")
    print(f"User Request: {financial_query}\n")
    
    result = agent_with_tool_access(user_request=financial_query)
    print("Agent Response with Tool Access:")
    print(result)