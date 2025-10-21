"""
Pattern 3: Parallelization

This module demonstrates the parallelization pattern, where multiple LLM calls are 
executed simultaneously to improve efficiency and gather diverse perspectives on 
the same input or related tasks.

Parallelization enables:
- Concurrent execution of independent LLM tasks
- Faster overall processing through simultaneous operations
- Multi-perspective analysis of the same content
- Improved throughput for batch operations

This pattern is particularly valuable when you need multiple independent analyses
or when processing time is critical and tasks can be executed concurrently.

Example: Content analysis system with parallel sentiment, topic, and quality assessment
"""

import asyncio
import logging
import os

import nest_asyncio
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

nest_asyncio.apply()

# Set up logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
model = "gpt-4o"

# --------------------------------------------------------------
# Step 1: Define parallel analysis models
# --------------------------------------------------------------


class SentimentAnalysis(BaseModel):
    """Analyze emotional tone and sentiment of content"""

    overall_sentiment: str = Field(description="Overall sentiment: positive, negative, or neutral")
    confidence_score: float = Field(description="Confidence score between 0 and 1")
    emotional_tone: str = Field(description="Specific emotional tone detected")
    key_sentiment_phrases: list[str] = Field(description="Phrases that indicate sentiment")


class TopicDistribution(BaseModel):
    """Topic distribution entry"""
    topic: str = Field(description="Topic name")
    percentage: float = Field(description="Percentage of content related to this topic")


class TopicAnalysis(BaseModel):
    """Identify main topics and themes in content"""

    primary_topics: list[str] = Field(description="Main topics discussed")
    topic_distribution: list[TopicDistribution] = Field(description="Topic distribution percentages")
    content_category: str = Field(description="Overall category of the content")
    key_themes: list[str] = Field(description="Central themes identified")


class QualityAssessment(BaseModel):
    """Assess content quality and engagement potential"""

    readability_score: float = Field(description="Readability score from 0-10")
    engagement_potential: str = Field(description="High, medium, or low engagement potential")
    content_structure_rating: float = Field(description="Structure quality from 0-10")
    improvement_suggestions: list[str] = Field(description="Specific suggestions for improvement")


# --------------------------------------------------------------
# Step 2: Define parallel analysis tasks
# --------------------------------------------------------------


async def analyze_sentiment(content: str) -> SentimentAnalysis:
    """Analyze sentiment and emotional tone of content"""
    logger.info("Starting sentiment analysis")
    completion = await client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Analyze the sentiment, emotional tone, and key phrases that indicate the emotional state of this content.",
            },
            {"role": "user", "content": content},
        ],
        response_format=SentimentAnalysis,
    )
    result = completion.choices[0].message.parsed
    logger.info(f"Sentiment analysis complete: {result.overall_sentiment} ({result.confidence_score:.2f})")
    return result


async def analyze_topics(content: str) -> TopicAnalysis:
    """Identify main topics and themes in content"""
    logger.info("Starting topic analysis")
    completion = await client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Identify the main topics, themes, and categorize this content. Provide topic distribution as percentages.",
            },
            {"role": "user", "content": content},
        ],
        response_format=TopicAnalysis,
    )
    result = completion.choices[0].message.parsed
    logger.info(f"Topic analysis complete: {result.content_category}, {len(result.primary_topics)} topics identified")
    return result


async def assess_quality(content: str) -> QualityAssessment:
    """Assess content quality and engagement potential"""
    logger.info("Starting quality assessment")
    completion = await client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Assess the quality, readability, structure, and engagement potential of this content. Provide specific improvement suggestions.",
            },
            {"role": "user", "content": content},
        ],
        response_format=QualityAssessment,
    )
    result = completion.choices[0].message.parsed
    logger.info(f"Quality assessment complete: Readability {result.readability_score}/10, Engagement: {result.engagement_potential}")
    return result


# --------------------------------------------------------------
# Step 3: Main parallel analysis function
# --------------------------------------------------------------


async def analyze_content_parallel(content: str) -> dict:
    """Run multiple content analyses in parallel for comprehensive insights"""
    logger.info("Starting parallel content analysis")
    
    # Execute all three analyses simultaneously
    sentiment_result, topic_result, quality_result = await asyncio.gather(
        analyze_sentiment(content),
        analyze_topics(content), 
        assess_quality(content)
    )
    
    logger.info("All parallel analyses completed")
    
    return {
        "sentiment": sentiment_result,
        "topics": topic_result,
        "quality": quality_result
    }


# --------------------------------------------------------------
# Step 4: Test with blog post content
# --------------------------------------------------------------

print("=== Parallelization Pattern Demonstration ===\n")

async def analyze_blog_post():
    """Test parallel analysis with a sample blog post"""
    sample_content = """
    The future of artificial intelligence in healthcare is incredibly promising. AI technologies are revolutionizing 
    how we diagnose diseases, develop treatments, and manage patient care. Machine learning algorithms can now 
    analyze medical images with remarkable accuracy, often surpassing human radiologists in detecting certain conditions.
    
    However, we must also consider the ethical implications and ensure that AI implementation prioritizes patient 
    privacy and safety. The integration of AI in healthcare should augment human expertise rather than replace it, 
    creating a collaborative environment where technology enhances medical decision-making.
    
    As we move forward, continued research, regulatory oversight, and interdisciplinary collaboration will be 
    essential to realize AI's full potential in improving healthcare outcomes for patients worldwide.
    """
    
    print("Analyzing blog post content in parallel...")
    print("Content preview:", sample_content[:100] + "...\n")
    
    results = await analyze_content_parallel(sample_content)
    
    print("=== PARALLEL ANALYSIS RESULTS ===\n")
    
    # Sentiment Analysis Results
    sentiment = results["sentiment"]
    print("📊 SENTIMENT ANALYSIS:")
    print(f"   Overall Sentiment: {sentiment.overall_sentiment}")
    print(f"   Emotional Tone: {sentiment.emotional_tone}")
    print(f"   Confidence: {sentiment.confidence_score:.2f}")
    print(f"   Key Phrases: {', '.join(sentiment.key_sentiment_phrases)}\n")
    
    # Topic Analysis Results  
    topics = results["topics"]
    print("🎯 TOPIC ANALYSIS:")
    print(f"   Content Category: {topics.content_category}")
    print(f"   Primary Topics: {', '.join(topics.primary_topics)}")
    print(f"   Key Themes: {', '.join(topics.key_themes)}")
    print("   Topic Distribution:")
    for dist in topics.topic_distribution:
        print(f"     • {dist.topic}: {dist.percentage}%")
    print()
    
    # Quality Assessment Results
    quality = results["quality"]
    print("⭐ QUALITY ASSESSMENT:")
    print(f"   Readability Score: {quality.readability_score}/10")
    print(f"   Engagement Potential: {quality.engagement_potential}")
    print(f"   Structure Rating: {quality.content_structure_rating}/10")
    print(f"   Improvement Suggestions:")
    for suggestion in quality.improvement_suggestions:
        print(f"     • {suggestion}")

# Run the parallel analysis
asyncio.run(analyze_blog_post())

print("\n" + "="*80)
print("All analyses completed simultaneously, demonstrating the power of parallelization!")