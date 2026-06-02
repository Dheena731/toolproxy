"""
toolproxy.adapters — provider-specific LLM client implementations.

New providers added in v0.3:
    AnthropicClient    — Claude models via the Anthropic API.
    GeminiClient       — Gemini models via Google's OpenAI-compat endpoint.
    AzureOpenAIClient  — GPT models via Azure OpenAI Service.
    GroqClient         — Fast inference via Groq's OpenAI-compat API.
    CohereClient       — Command R+ via Cohere's OpenAI-compat v2 API.

Each adapter uses optional imports: the underlying SDK or httpx is imported
only when the client is instantiated, giving a clear error message if the
required package is not installed.
"""
from .anthropic import AnthropicClient
from .gemini import GeminiClient
from .azure import AzureOpenAIClient
from .groq import GroqClient
from .cohere import CohereClient

__all__ = [
    "AnthropicClient",
    "GeminiClient",
    "AzureOpenAIClient",
    "GroqClient",
    "CohereClient",
]
