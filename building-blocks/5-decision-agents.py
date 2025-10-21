"""
Building Block 5: Decision Agents

This module demonstrates how agents can make intelligent routing decisions and control 
process flow based on input analysis. Decision agents provide deterministic logic 
and conditional branching for predictable, context-aware behavior.

Decision Agents enable:
- Intent classification and routing
- Conditional workflow execution
- Context-aware response selection
- Process orchestration based on inputs

This capability allows agents to behave differently based on the type of request,
ensuring appropriate handling for various scenarios.
"""

from openai import OpenAI
from pydantic import BaseModel
from typing import Literal


class CustomerServiceIntent(BaseModel):
    """Schema for classifying customer service interactions."""
    intent: Literal["product_inquiry", "technical_support", "billing_issue", "feedback"]
    confidence: float
    urgency_level: Literal["low", "medium", "high"] 
    reasoning: str


def decision_agent_router(customer_message: str) -> tuple[str, CustomerServiceIntent]:
    """
    Demonstrates decision-making agent that routes customer service requests
    to appropriate handlers based on intent classification.
    """
    client = OpenAI()
    response = client.responses.parse(
        model="gpt-4o",
        input=[
            {
                "role": "system",
                "content": """Analyze customer messages and classify them into one of four categories:
                - product_inquiry: Questions about products, features, availability
                - technical_support: Issues with product functionality, bugs, or setup
                - billing_issue: Problems with payments, charges, or account billing
                - feedback: General feedback, suggestions, or reviews
                
                Also assess urgency level and provide reasoning.""",
            },
            {"role": "user", "content": customer_message},
        ],
        text_format=CustomerServiceIntent,
    )

    classification = response.output_parsed
    intent = classification.intent

    # Route to appropriate handler based on decision
    if intent == "product_inquiry":
        result = handle_product_inquiry(customer_message)
    elif intent == "technical_support":
        result = handle_technical_support(customer_message, classification.urgency_level)
    elif intent == "billing_issue":
        result = handle_billing_issue(customer_message)
    elif intent == "feedback":
        result = handle_customer_feedback(customer_message)
    else:
        result = "I'll connect you with a general support representative."

    return result, classification


def handle_product_inquiry(inquiry: str) -> str:
    """Specialized handler for product-related questions."""
    return f"📦 Product Information: I'll help you with your product question. Our product specialists will provide detailed information about: {inquiry[:50]}..."


def handle_technical_support(issue: str, urgency: str) -> str:
    """Specialized handler for technical issues with urgency consideration."""
    if urgency == "high":
        return f"🚨 URGENT Technical Support: This high-priority issue will be escalated immediately. Issue: {issue[:50]}..."
    else:
        return f"🔧 Technical Support: I'll help resolve your technical issue. Our support team will address: {issue[:50]}..."


def handle_billing_issue(billing_concern: str) -> str:
    """Specialized handler for billing-related problems."""
    return f"💳 Billing Department: I'll connect you with our billing specialists to resolve: {billing_concern[:50]}..."


def handle_customer_feedback(feedback: str) -> str:
    """Specialized handler for customer feedback and suggestions."""
    return f"💬 Thank you for your feedback! We value your input: {feedback[:50]}... This will be shared with our product team."


if __name__ == "__main__":
    print("=== Decision Agent Demonstration ===\n")
    
    # Test different types of customer service scenarios
    test_scenarios = [
        "What are the specifications of your latest laptop model?",
        "My software keeps crashing and I can't complete my work - this is urgent!",
        "I was charged twice for my monthly subscription",
        "I love the new features you added, but the interface could be more intuitive",
    ]

    for customer_input in test_scenarios:
        print(f"Customer Message: {customer_input}")
        response, classification = decision_agent_router(customer_input)
        print(f"Intent: {classification.intent} | Urgency: {classification.urgency_level} | Confidence: {classification.confidence}")
        print(f"Reasoning: {classification.reasoning}")
        print(f"Agent Response: {response}\n")
        print("-" * 80 + "\n")