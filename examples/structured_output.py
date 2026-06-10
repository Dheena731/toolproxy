"""
examples/structured_output.py — toolproxy v0.5

Demonstrates StructuredOutputAgent: get a typed Pydantic model back
from the agent instead of a plain string.

Run:
    export OPENROUTER_API_KEY=sk-...
    python examples/structured_output.py
"""
import os
from pydantic import BaseModel
from typing import List, Optional
from toolproxy import UniversalAgent, tool
from toolproxy.structured import StructuredOutputAgent


# ---------------------------------------------------------------------------
# Define output schemas
# ---------------------------------------------------------------------------

class WeatherReport(BaseModel):
    city: str
    temperature_celsius: float
    condition: str
    humidity_percent: Optional[int] = None
    wind_speed_kmh: Optional[float] = None


class MovieReview(BaseModel):
    title: str
    rating: float  # 0.0 - 10.0
    pros: List[str]
    cons: List[str]
    recommendation: str


# ---------------------------------------------------------------------------
# Define tools
# ---------------------------------------------------------------------------

@tool
def get_weather(city: str) -> str:
    """Get current weather data for a city."""
    # Simulated data
    return (
        f"City: {city}, Temperature: 28°C, Condition: Partly Cloudy, "
        f"Humidity: 72%, Wind: 15 km/h"
    )


@tool
def get_movie_info(title: str) -> str:
    """Get reviews and info about a movie."""
    return (
        f"Movie: {title}. Critics say: visually stunning, great acting, "
        f"but the pacing is slow in act 2. Overall well received."
    )


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

def main():
    model = os.environ.get("OPENROUTER_MODEL", "openrouter/mistralai/mistral-7b-instruct")
    api_key = os.environ.get("OPENROUTER_API_KEY", "")

    print("=" * 60)
    print("  toolproxy v0.5 — Structured Output Demo")
    print("=" * 60)
    print(f"  Model: {model}")
    print()

    # ---- Demo 1: WeatherReport ----
    agent = UniversalAgent(
        model=model,
        api_key=api_key,
        tools=[get_weather],
    )
    weather_agent = StructuredOutputAgent(agent, output_schema=WeatherReport)

    print("Demo 1: Weather Report (typed Pydantic model)")
    print("-" * 40)
    result = weather_agent.run("What's the weather like in Chennai?")
    report: WeatherReport = result.data
    print(f"City:         {report.city}")
    print(f"Temperature:  {report.temperature_celsius}°C")
    print(f"Condition:    {report.condition}")
    print(f"Humidity:     {report.humidity_percent}%")
    print(f"Steps taken:  {result.steps_taken}")
    print()

    # ---- Demo 2: MovieReview ----
    agent2 = UniversalAgent(
        model=model,
        api_key=api_key,
        tools=[get_movie_info],
    )
    movie_agent = StructuredOutputAgent(agent2, output_schema=MovieReview)

    print("Demo 2: Movie Review (typed Pydantic model)")
    print("-" * 40)
    result2 = movie_agent.run("Give me a review of Inception")
    review: MovieReview = result2.data
    print(f"Title:          {review.title}")
    print(f"Rating:         {review.rating}/10")
    print(f"Pros:           {', '.join(review.pros)}")
    print(f"Cons:           {', '.join(review.cons)}")
    print(f"Recommendation: {review.recommendation}")
    print()

    print("✓ Both responses returned as validated Pydantic models!")


if __name__ == "__main__":
    main()
