"""
Building Block 7: Human-in-the-Loop

This module demonstrates how agents can incorporate human judgment and oversight 
into their decision-making processes. Human-in-the-loop systems ensure that critical 
decisions receive human validation before execution.

Human-in-the-Loop provides:
- Human approval workflows for high-stakes decisions
- Quality control and oversight mechanisms  
- Expert judgment integration
- Risk mitigation through human validation

This approach is essential for scenarios where automated decisions carry significant
consequences or require domain expertise that complements AI capabilities.
"""

from openai import OpenAI


def request_human_approval(proposal: str, context: str) -> bool:
    """
    Simulates human approval process for agent-generated proposals.
    In production, this might integrate with approval systems or notification services.
    """
    print(f"=== HUMAN APPROVAL REQUIRED ===")
    print(f"Context: {context}")
    print(f"Agent Proposal:\n{proposal}\n")
    print("This decision requires human oversight due to its potential impact.")
    
    response = input("Do you approve this proposal? (y/n): ")
    return response.lower().startswith("y")


def agent_with_human_oversight(business_scenario: str) -> None:
    """
    Demonstrates an agent that generates business recommendations but requires
    human approval before any actions are taken, especially for financial decisions.
    """
    client = OpenAI()

    # Generate initial recommendation
    response = client.responses.create(
        model="gpt-4o", 
        input=f"As a business consultant, provide a specific recommendation for this scenario: {business_scenario}"
    )
    
    agent_recommendation = response.output_text

    # Require human approval for business recommendations
    if request_human_approval(agent_recommendation, "Business Strategy Decision"):
        print("✅ APPROVED: Recommendation has been approved and will be implemented.")
        print("📋 Next steps: The approved strategy will be added to the project roadmap.")
    else:
        print("❌ REJECTED: Recommendation was not approved.")
        print("🔄 Next steps: Please provide feedback for the agent to generate an alternative approach.")


def agent_with_content_review(content_request: str) -> None:
    """
    Demonstrates human-in-the-loop for content that will be published publicly,
    ensuring brand standards and messaging approval.
    """
    client = OpenAI()

    response = client.responses.create(
        model="gpt-4o",
        input=f"Create professional marketing content for: {content_request}"
    )
    
    draft_content = response.output_text

    if request_human_approval(draft_content, "Public Marketing Content"):
        print("✅ APPROVED: Content approved for publication.")
        print("📢 Next steps: Content will be scheduled for release across marketing channels.")
    else:
        print("❌ REJECTED: Content requires revision before publication.")
        print("✏️ Next steps: Please provide specific feedback for content improvements.")


if __name__ == "__main__":
    print("=== Human-in-the-Loop Demonstration ===\n")
    
    # Example 1: Business strategy requiring approval
    print("Scenario 1: Business Strategy Decision")
    business_case = "Our company is considering expanding into the European market. We have $2M budget and 6 months timeline."
    agent_with_human_oversight(business_case)
    
    print("\n" + "="*80 + "\n")
    
    # Example 2: Marketing content requiring approval  
    print("Scenario 2: Marketing Content Review")
    content_brief = "A social media campaign announcing our new AI-powered customer service chatbot"
    agent_with_content_review(content_brief)