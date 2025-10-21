"""
Building Block 6: Agents with Graceful Failures

This module demonstrates how agents can handle errors, missing data, and unexpected 
situations gracefully. Graceful failure handling ensures system resilience and 
provides meaningful fallback behavior when perfect execution isn't possible.

Graceful Failure Handling includes:
- Exception handling and error recovery
- Fallback strategies for missing data
- Partial success scenarios
- User-friendly error communication

This capability ensures agents remain functional and helpful even when encountering
incomplete information or system limitations.
"""

from typing import Optional
from openai import OpenAI
from pydantic import BaseModel


class RestaurantReservation(BaseModel):
    """Schema for restaurant reservation data extraction."""
    restaurant_name: str
    date: str
    time: str
    party_size: int
    special_requests: Optional[str] = None  # Optional field
    phone_number: Optional[str] = None     # Optional field


def agent_with_graceful_failures(reservation_request: str) -> str:
    """
    Demonstrates how agents can gracefully handle missing or incomplete information
    while still providing useful responses and alternative solutions.
    """
    client = OpenAI()

    try:
        # Attempt to extract complete reservation information
        response = client.responses.parse(
            model="gpt-4o",
            input=[
                {
                    "role": "system", 
                    "content": "Extract restaurant reservation details from the user's request. Extract what you can and leave optional fields empty if not provided."
                },
                {"role": "user", "content": reservation_request},
            ],
            text_format=RestaurantReservation,
            temperature=0.0,
        )

        reservation_data = response.output_parsed

        # Try to process complete reservation
        if reservation_data.phone_number and reservation_data.special_requests:
            return f"✅ Complete reservation processed for {reservation_data.restaurant_name} on {reservation_data.date} at {reservation_data.time} for {reservation_data.party_size} people. Contact: {reservation_data.phone_number}. Special requests: {reservation_data.special_requests}"

        # Handle partial information gracefully
        elif reservation_data.phone_number:
            print("⚠️ Some details missing, but we have contact info...")
            return f"📞 Partial reservation for {reservation_data.restaurant_name} on {reservation_data.date} at {reservation_data.time} for {reservation_data.party_size} people. We'll call {reservation_data.phone_number} to confirm details."

        else:
            print("⚠️ Missing contact information, providing alternative...")
            return f"📝 Reservation request noted for {reservation_data.restaurant_name} on {reservation_data.date} at {reservation_data.time} for {reservation_data.party_size} people. Please provide a phone number to complete the booking."

    except Exception as e:
        print(f"❌ Extraction failed: {e}, using fallback approach...")
        
        # Fallback: Provide general assistance
        return f"🤝 I understand you'd like to make a restaurant reservation. While I couldn't process all the details from your request: '{reservation_request[:100]}...', I can help you connect with our reservation team who can assist you directly."


if __name__ == "__main__":
    print("=== Graceful Failure Handling Demonstration ===\n")
    
    # Test scenarios with varying completeness of information
    test_requests = [
        # Complete information
        "I'd like to book a table at Mario's Italian Restaurant for tomorrow at 7 PM for 4 people. My phone is 555-0123 and we'll need a high chair for our toddler.",
        
        # Missing special requests
        "Please reserve a table at The Blue Bistro for Friday at 6:30 PM for 2 people. You can reach me at 555-0456.",
        
        # Missing phone number
        "Can you book us at Sakura Sushi for Saturday at 8 PM, party of 6?",
        
        # Very incomplete/unclear request
        "Restaurant sometime next week maybe dinner"
    ]

    for i, request in enumerate(test_requests, 1):
        print(f"Test {i}: {request}")
        result = agent_with_graceful_failures(request)
        print(f"Agent Response: {result}\n")
        print("-" * 80 + "\n")