"""
StructuredOutputAgent — v0.5

Wraps a UniversalAgent and post-processes its final answer into a validated
Pydantic model. Automatically retries once if the model's output isn't
valid JSON matching the schema.

Usage::

    from pydantic import BaseModel
    from toolproxy.structured import StructuredOutputAgent

    class WeatherReport(BaseModel):
        city: str
        temperature: float
        condition: str

    s_agent = StructuredOutputAgent(agent, output_schema=WeatherReport)
    report = s_agent.run("What's the weather in Chennai?")
    print(report.city, report.temperature)

The agent is instructed (via an extra system hint appended to the prompt)
to format its final answer as JSON matching the schema. If the first attempt
fails, a correction prompt is sent and the agent retries once.
"""
from __future__ import annotations

import json
from typing import Any, Generic, Optional, Type, TypeVar

from pydantic import BaseModel

from .exceptions import StructuredOutputError
from .schemas import AgentResponse, StructuredAgentResponse

T = TypeVar("T", bound=BaseModel)


def _schema_hint(schema: Type[BaseModel]) -> str:
    """Return a prompt fragment describing the required JSON schema."""
    json_schema = schema.model_json_schema()
    # Remove verbose 'title' entries for brevity
    json_schema.pop("title", None)
    for prop in json_schema.get("properties", {}).values():
        prop.pop("title", None)
    return (
        f"\n\nIMPORTANT: Your final answer MUST be valid JSON that matches this schema:\n"
        f"{json.dumps(json_schema, indent=2)}\n"
        "Respond with ONLY the JSON object — no explanation, no markdown."
    )


def _try_parse(content: str, schema: Type[T]) -> Optional[T]:
    """Try to parse *content* as an instance of *schema*. Returns None on failure."""
    content = content.strip()
    # Strip markdown code fences if present
    if content.startswith("```"):
        lines = content.splitlines()
        content = "\n".join(
            line for line in lines if not line.startswith("```")
        ).strip()
    try:
        return schema.model_validate_json(content)
    except Exception:
        pass
    # Fallback: try extracting the first JSON object
    start = content.find("{")
    if start != -1:
        end = content.rfind("}") + 1
        if end > start:
            try:
                return schema.model_validate_json(content[start:end])
            except Exception:
                pass
    return None


class StructuredOutputAgent(Generic[T]):
    """
    Wraps a UniversalAgent to return a typed Pydantic model.

    Parameters
    ----------
    agent:
        A fully configured UniversalAgent instance.
    output_schema:
        The Pydantic model class the agent should return.
    max_retries:
        How many times to retry if the model doesn't produce valid JSON (default: 1).
    """

    def __init__(
        self,
        agent: Any,  # UniversalAgent — avoid circular import
        output_schema: Type[T],
        max_retries: int = 1,
    ) -> None:
        self._agent = agent
        self._schema = output_schema
        self._max_retries = max_retries

    @property
    def agent(self) -> Any:
        return self._agent

    @property
    def output_schema(self) -> Type[T]:
        return self._schema

    def run(
        self,
        prompt: str,
        *,
        return_trace: bool = False,
        max_steps: Optional[int] = None,
        extra_tools: Optional[list] = None,
    ) -> StructuredAgentResponse:
        """
        Run the agent and return a StructuredAgentResponse.

        The ``data`` field holds the validated Pydantic model instance.
        Raises StructuredOutputError if the model never produces valid output.
        """
        hint = _schema_hint(self._schema)
        augmented_prompt = prompt + hint

        last_content = ""
        last_response: Optional[AgentResponse] = None

        for attempt in range(self._max_retries + 1):
            if attempt == 0:
                p = augmented_prompt
            else:
                # Retry: tell the model what went wrong
                p = (
                    f"{augmented_prompt}\n\n"
                    f"[Attempt {attempt + 1}] Your previous response was not valid JSON. "
                    f"Raw output was:\n{last_content!r}\n\n"
                    "Please try again. Respond ONLY with a valid JSON object."
                )

            kwargs: dict = {"return_trace": return_trace}
            if max_steps is not None:
                kwargs["max_steps"] = max_steps
            if extra_tools is not None:
                kwargs["extra_tools"] = extra_tools

            resp: AgentResponse = self._agent.run(p, **kwargs)
            last_content = resp.content
            last_response = resp

            parsed = _try_parse(resp.content, self._schema)
            if parsed is not None:
                return StructuredAgentResponse(
                    data=parsed,
                    content=resp.content,
                    steps_taken=resp.steps_taken,
                    trace=resp.trace,
                )

        raise StructuredOutputError(
            f"Model failed to produce valid {self._schema.__name__} JSON "
            f"after {self._max_retries + 1} attempt(s). "
            f"Last output: {last_content!r}"
        )

    async def arun(
        self,
        prompt: str,
        *,
        return_trace: bool = False,
        max_steps: Optional[int] = None,
        extra_tools: Optional[list] = None,
    ) -> StructuredAgentResponse:
        """Async version of run()."""
        hint = _schema_hint(self._schema)
        augmented_prompt = prompt + hint

        last_content = ""
        last_response: Optional[AgentResponse] = None

        for attempt in range(self._max_retries + 1):
            if attempt == 0:
                p = augmented_prompt
            else:
                p = (
                    f"{augmented_prompt}\n\n"
                    f"[Attempt {attempt + 1}] Your previous response was not valid JSON. "
                    f"Raw output was:\n{last_content!r}\n\n"
                    "Please try again. Respond ONLY with a valid JSON object."
                )

            kwargs: dict = {"return_trace": return_trace}
            if max_steps is not None:
                kwargs["max_steps"] = max_steps
            if extra_tools is not None:
                kwargs["extra_tools"] = extra_tools

            resp: AgentResponse = await self._agent.arun(p, **kwargs)
            last_content = resp.content
            last_response = resp

            parsed = _try_parse(resp.content, self._schema)
            if parsed is not None:
                return StructuredAgentResponse(
                    data=parsed,
                    content=resp.content,
                    steps_taken=resp.steps_taken,
                    trace=resp.trace,
                )

        raise StructuredOutputError(
            f"Model failed to produce valid {self._schema.__name__} JSON "
            f"after {self._max_retries + 1} attempt(s). "
            f"Last output: {last_content!r}"
        )

    def __repr__(self) -> str:
        return (
            f"StructuredOutputAgent("
            f"agent={self._agent!r}, "
            f"schema={self._schema.__name__!r})"
        )
