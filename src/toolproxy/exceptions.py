"""
Custom exceptions for toolproxy.
"""


class UniversalAgentError(Exception):
    """Base exception for all toolproxy errors."""


class ToolNotFoundError(UniversalAgentError):
    """
    Raised when a requested tool is not in the registry.

    When *available* tool names are supplied, the error message includes a
    "did you mean …?" suggestion for the closest match. This directly mitigates
    *tool type hallucination* — a model inventing or slightly misspelling a tool
    name — by feeding a corrective hint back into the conversation.
    """

    def __init__(self, tool_name: str, available: "list[str] | None" = None) -> None:
        msg = f"Tool '{tool_name}' not found in registry."
        suggestion = None
        if available:
            import difflib

            matches = difflib.get_close_matches(tool_name, available, n=1, cutoff=0.6)
            if matches:
                suggestion = matches[0]
                msg += f" Did you mean '{suggestion}'?"
        super().__init__(msg)
        self.tool_name = tool_name
        self.suggestion = suggestion


class ToolExecutionError(UniversalAgentError):
    """Raised when a tool callable raises an exception during execution."""

    def __init__(self, tool_name: str, cause: Exception) -> None:
        super().__init__(f"Tool '{tool_name}' raised an error: {cause}")
        self.tool_name = tool_name
        self.cause = cause


class MaxStepsExceededError(UniversalAgentError):
    """Raised when the agent loop exceeds max_steps without a final answer."""

    def __init__(self, max_steps: int) -> None:
        super().__init__(
            f"Agent did not produce a final answer within {max_steps} step(s)."
        )
        self.max_steps = max_steps


class SchemaValidationError(UniversalAgentError):
    """Raised when the model's output cannot be validated against the Action schema."""

    def __init__(self, message: str) -> None:
        super().__init__(f"Schema validation failed: {message}")


class ModelError(UniversalAgentError):
    """Raised when the underlying LLM returns an error or unexpected response."""

    def __init__(self, message: str) -> None:
        super().__init__(f"Model error: {message}")


class ExecutionPolicyError(UniversalAgentError):
    """Raised when a tool is blocked by the execution policy."""

    def __init__(self, tool_name: str) -> None:
        super().__init__(
            f"Tool '{tool_name}' is blocked by the current execution policy."
        )
        self.tool_name = tool_name


class ToolTimeoutError(UniversalAgentError):
    """Raised when a tool call exceeds its configured timeout."""

    def __init__(self, tool_name: str, timeout: float) -> None:
        super().__init__(
            f"Tool '{tool_name}' timed out after {timeout}s."
        )
        self.tool_name = tool_name
        self.timeout = timeout


class StructuredOutputError(UniversalAgentError):
    """Raised when StructuredOutputAgent cannot parse the model's response."""

    def __init__(self, message: str) -> None:
        super().__init__(f"Structured output parsing failed: {message}")


class BudgetExceededError(UniversalAgentError):
    """
    Raised when an agent run exceeds a configured resource budget (v0.6).

    Guards against runaway cost/latency — the "one helpful call quietly
    paginating into a \\$2,000 bill" failure mode — by capping the number of
    tool calls and/or the approximate token usage of a single run.
    """

    def __init__(self, limit_kind: str, limit: float, used: float) -> None:
        super().__init__(
            f"Budget exceeded: {limit_kind} limit of {limit:g} reached "
            f"(used {used:g})."
        )
        self.limit_kind = limit_kind
        self.limit = limit
        self.used = used


class RepeatedToolCallError(UniversalAgentError):
    """
    Raised when the model calls the same tool with identical arguments too
    many times in a single run (v0.6).

    This catches *tool timing hallucination* — a model stuck calling the same
    tool with the same inputs in a loop — before it burns the entire step
    budget or runs forever.
    """

    def __init__(self, tool_name: str, count: int) -> None:
        super().__init__(
            f"Tool '{tool_name}' was called {count} times with identical "
            f"arguments — aborting to break a likely loop."
        )
        self.tool_name = tool_name
        self.count = count
