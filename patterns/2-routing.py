"""
Pattern 2: Routing

This module demonstrates the routing pattern, where an initial LLM call classifies 
the input and routes it to specialized handlers based on the classification result.

Routing enables:
- Intelligent request classification and categorization
- Specialized handling for different request types
- Scalable architecture for handling diverse inputs
- Efficient resource allocation based on request complexity

This pattern is ideal when you need different processing approaches for different 
types of requests, allowing for specialized optimization of each pathway.

Example: E-commerce customer support system with specialized handlers
"""

from typing import Optional, Literal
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
# Step 1: Define the data models for routing and responses
# --------------------------------------------------------------


class CustomerSupportRequest(BaseModel):
    """Router LLM call: Classify customer support request type"""

    request_type: Literal["order_inquiry", "product_question", "technical_support", "return_request", "other"] = Field(
        description="Type of customer support request"
    )
    urgency_level: Literal["low", "medium", "high"] = Field(
        description="Urgency level of the request"
    )
    confidence_score: float = Field(description="Confidence score between 0 and 1")
    cleaned_description: str = Field(description="Cleaned and clarified description of the request")


class OrderInquiryDetails(BaseModel):
    """Details for handling order-related inquiries"""

    order_number: str = Field(description="Order number if provided")
    inquiry_type: str = Field(description="Specific type of order inquiry")
    customer_email: Optional[str] = Field(description="Customer email if provided")


class ProductQuestionDetails(BaseModel):
    """Details for product-related questions"""

    product_name: str = Field(description="Product name or category")
    question_category: str = Field(description="Category of the product question")
    specific_question: str = Field(description="The specific question being asked")


class TechnicalSupportDetails(BaseModel):
    """Details for technical support requests"""

    issue_description: str = Field(description="Description of the technical issue")
    device_type: Optional[str] = Field(description="Type of device or system")
    error_messages: list[str] = Field(description="Any error messages mentioned")


class ReturnRequestDetails(BaseModel):
    """Details for return/refund requests"""

    item_description: str = Field(description="Description of item to return")
    reason_for_return: str = Field(description="Reason for the return")
    purchase_timeframe: Optional[str] = Field(description="When the item was purchased")


class SupportResponse(BaseModel):
    """Final response format for customer support"""

    success: bool = Field(description="Whether the request was successfully processed")
    message: str = Field(description="User-friendly response message")
    next_steps: list[str] = Field(description="List of recommended next steps")
    escalation_needed: bool = Field(description="Whether the issue needs escalation")


# --------------------------------------------------------------
# Step 2: Define the routing and specialized handler functions
# --------------------------------------------------------------


def route_support_request(user_input: str) -> CustomerSupportRequest:
    """Router LLM call to classify customer support request"""
    logger.info("Routing customer support request")

    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Classify this customer support request into the appropriate category and assess urgency level.",
            },
            {"role": "user", "content": user_input},
        ],
        response_format=CustomerSupportRequest,
    )
    result = completion.choices[0].message.parsed
    logger.info(
        f"Request routed as: {result.request_type} with urgency: {result.urgency_level}, confidence: {result.confidence_score}"
    )
    return result


def handle_order_inquiry(description: str) -> SupportResponse:
    """Specialized handler for order-related inquiries"""
    logger.info("Processing order inquiry")

    # Extract order details
    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Extract order inquiry details from the customer request.",
            },
            {"role": "user", "content": description},
        ],
        response_format=OrderInquiryDetails,
    )
    details = completion.choices[0].message.parsed

    logger.info(f"Order inquiry details: {details.model_dump_json(indent=2)}")

    # Generate appropriate response
    return SupportResponse(
        success=True,
        message=f"I'll help you with your order inquiry regarding {details.inquiry_type}.",
        next_steps=[
            "Check order status in our system",
            "Verify customer information",
            "Provide order updates or resolution"
        ],
        escalation_needed=False
    )


def handle_product_question(description: str) -> SupportResponse:
    """Specialized handler for product-related questions"""
    logger.info("Processing product question")

    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Extract product question details from the customer request.",
            },
            {"role": "user", "content": description},
        ],
        response_format=ProductQuestionDetails,
    )
    details = completion.choices[0].message.parsed

    logger.info(f"Product question details: {details.model_dump_json(indent=2)}")

    return SupportResponse(
        success=True,
        message=f"I'll help answer your question about {details.product_name} regarding {details.question_category}.",
        next_steps=[
            "Provide detailed product information",
            "Share relevant documentation or guides",
            "Offer product demonstrations if applicable"
        ],
        escalation_needed=False
    )


def handle_technical_support(description: str) -> SupportResponse:
    """Specialized handler for technical support issues"""
    logger.info("Processing technical support request")

    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Extract technical support details from the customer request.",
            },
            {"role": "user", "content": description},
        ],
        response_format=TechnicalSupportDetails,
    )
    details = completion.choices[0].message.parsed

    logger.info(f"Technical support details: {details.model_dump_json(indent=2)}")

    return SupportResponse(
        success=True,
        message=f"I'll help resolve your technical issue: {details.issue_description}",
        next_steps=[
            "Gather system information and error details",
            "Run diagnostic procedures",
            "Provide step-by-step troubleshooting guide",
            "Schedule follow-up if needed"
        ],
        escalation_needed=len(details.error_messages) > 2  # Escalate complex technical issues
    )


def handle_return_request(description: str) -> SupportResponse:
    """Specialized handler for return/refund requests"""
    logger.info("Processing return request")

    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Extract return request details from the customer request.",
            },
            {"role": "user", "content": description},
        ],
        response_format=ReturnRequestDetails,
    )
    details = completion.choices[0].message.parsed

    logger.info(f"Return request details: {details.model_dump_json(indent=2)}")

    return SupportResponse(
        success=True,
        message=f"I'll process your return request for {details.item_description} due to {details.reason_for_return}.",
        next_steps=[
            "Verify return policy eligibility",
            "Generate return shipping label",
            "Process refund once item is received",
            "Send confirmation email with tracking"
        ],
        escalation_needed=False
    )


def process_support_request(user_input: str) -> Optional[SupportResponse]:
    """Main function implementing the routing workflow for customer support"""
    logger.info("Processing customer support request")

    # Route the request to determine type and urgency
    route_result = route_support_request(user_input)

    # Check confidence threshold
    if route_result.confidence_score < 0.7:
        logger.warning(f"Low confidence score: {route_result.confidence_score}")
        return None

    # Route to appropriate specialized handler
    if route_result.request_type == "order_inquiry":
        return handle_order_inquiry(route_result.cleaned_description)
    elif route_result.request_type == "product_question":
        return handle_product_question(route_result.cleaned_description)
    elif route_result.request_type == "technical_support":
        return handle_technical_support(route_result.cleaned_description)
    elif route_result.request_type == "return_request":
        return handle_return_request(route_result.cleaned_description)
    else:
        logger.warning("Request type not supported by specialized handlers")
        return SupportResponse(
            success=False,
            message="I'll connect you with a general support representative who can assist you.",
            next_steps=["Transfer to general support queue"],
            escalation_needed=True
        )


# --------------------------------------------------------------
# Step 3: Test with different request types
# --------------------------------------------------------------

print("=== Routing Pattern Demonstration ===\n")

# Test order inquiry
order_input = "I placed order #12345 last week but haven't received shipping confirmation. Can you check the status?"
result = process_support_request(order_input)
if result:
    print(f"Order Inquiry Request: {order_input}")
    print(f"Response: {result.message}")
    print(f"Next Steps: {', '.join(result.next_steps)}")
    print(f"Escalation Needed: {result.escalation_needed}\n")

print("-" * 80 + "\n")

# Test product question
product_input = "Does the wireless headphone model XH-200 support noise cancellation and what's the battery life?"
result = process_support_request(product_input)
if result:
    print(f"Product Question: {product_input}")
    print(f"Response: {result.message}")
    print(f"Next Steps: {', '.join(result.next_steps)}\n")

print("-" * 80 + "\n")

# Test technical support
tech_input = "My app keeps crashing when I try to upload photos. I'm getting error code 500 and timeout messages."
result = process_support_request(tech_input)
if result:
    print(f"Technical Support Request: {tech_input}")
    print(f"Response: {result.message}")
    print(f"Next Steps: {', '.join(result.next_steps)}")
    print(f"Escalation Needed: {result.escalation_needed}\n")

print("-" * 80 + "\n")

# Test invalid request
invalid_input = "What's the weather forecast for tomorrow?"
result = process_support_request(invalid_input)
if result:
    print(f"Non-Support Request: {invalid_input}")
    print(f"Response: {result.message}")
    print(f"Escalation Needed: {result.escalation_needed}")
else:
    print(f"Request: {invalid_input}")
    print("Request not recognized as a customer support inquiry.")