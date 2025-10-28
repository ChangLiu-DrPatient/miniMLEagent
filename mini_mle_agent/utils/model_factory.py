import os

from strands.models.anthropic import AnthropicModel
from strands.models.openai import OpenAIModel


def create_model(model_name: str, max_tokens: int = 8192, temperature: float = 0.7):
    """
    Centralized model/provider factory.

    Resolution order:
    1) If OPENROUTER_API_KEY is set and model_name looks like an OpenRouter catalog id,
       use OpenRouter (OpenAI-compatible) directly.
    2) Provider-specific heuristics by model name substring.
    3) Fallback to OpenRouter if available, else OpenAI-compatible.
    """
    model_lc = (model_name or "").lower()

    # Prefer OpenRouter when key is present and model id includes a vendor prefix
    # (e.g., x-ai/..., meta/..., mistralai/...)
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if openrouter_key and "/" in (model_name or ""):
        client_args = {
            "api_key": openrouter_key,
            "base_url": "https://openrouter.ai/api/v1",
        }
        return OpenAIModel(
            client_args=client_args,
            model_id=model_name,
            params={
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )

    # OpenAI
    if "gpt" in model_lc:
        openai_key = os.getenv("OPENAI_API_KEY")
        params = (
            {"max_completion_tokens": max_tokens}
            if "gpt-5" in model_lc
            else {
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        return OpenAIModel(
            client_args={"api_key": openai_key},
            model_id=model_name,
            params=params,
        )

    # Anthropic
    if "claude" in model_lc:
        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        return AnthropicModel(
            client_args={"api_key": anthropic_key},
            model_id=model_name,
            max_tokens=max_tokens,
            params={
                "temperature": temperature,
            },
        )

    # DashScope (Qwen, DeepSeek compatible endpoints)
    dashscope_key = os.getenv("DASHSCOPE_API_KEY")
    if "qwen" in model_lc or "deepseek" in model_lc:
        client_args = {
            "api_key": dashscope_key,
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        }
        # DeepSeek uses openai/{model} on compatible endpoints
        model_id = f"openai/{model_name}" if "deepseek" in model_lc else f"{model_name}"
        return OpenAIModel(
            client_args=client_args,
            model_id=model_id,
            params={
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )

    # Fallbacks
    if openrouter_key:
        client_args = {
            "api_key": openrouter_key,
            "base_url": "https://openrouter.ai/api/v1",
        }
        return OpenAIModel(
            client_args=client_args,
            model_id=model_name,
            params={
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )

    openai_key = os.getenv("OPENAI_API_KEY")
    return OpenAIModel(
        client_args={"api_key": openai_key},
        model_id=model_name,
        params={
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
    )
