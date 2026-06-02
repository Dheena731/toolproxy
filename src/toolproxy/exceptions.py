"""
Custom exceptions for toolproxy.
"""


class UniversalAgentError(Exception):
    """Base exception for all toolproxy errors."""


class ToolNotFoundError(UniversalAgentError):
    """Raised when a requested tool is not in the registry."""

    def __init__(self, tool_name: str) -> None:
        super().__init__(f"Tool '{tool_name}' not found in registry.")
        self.tool_name = tool_name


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
