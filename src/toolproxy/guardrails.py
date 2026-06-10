"""
Reliability guardrails for toolproxy (v0.6).

Real-world LLM tool calling fails in a handful of well-documented ways:

- **Tool format hallucination** — invalid JSON, wrong parameter names, missing
  required parameters, or values of the wrong type.
- **Tool timing hallucination** — the model calls the same tool with identical
  arguments over and over, stuck in a loop.
- **Cost / latency blowups** — a runaway agent quietly racks up tool calls (and
  tokens) until it exhausts the step budget or a real bill.

This module provides three small, dependency-free building blocks that the
``Executor`` and ``LoopController`` use to defend against those failures:

- :func:`repair_arguments` — best-effort coercion of model-supplied arguments to
  match a tool's Pydantic schema (fuzzy key matching, JSON-string unwrapping,
  bool/number coercion, payload unwrapping) *before* validation runs.
- :class:`UsageTracker` — counts steps, tool calls, and approximate tokens for a
  single run and enforces optional ceilings.
- :class:`CallSignatureCounter` — detects repeated identical tool calls.

All three are intentionally provider-agnostic and have no third-party deps
beyond Pydantic (already a core dependency).
"""
from __future__ import annotations

import difflib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple, Type, get_args, get_origin

from pydantic import BaseModel

from .exceptions import BudgetExceededError, RepeatedToolCallError

__all__ = [
    "repair_arguments",
    "UsageTracker",
    "CallSignatureCounter",
    "approx_tokens",
]


# ---------------------------------------------------------------------------
# Argument repair
# ---------------------------------------------------------------------------

_TRUE_WORDS = {"true", "yes", "y", "1", "on"}
_FALSE_WORDS = {"false", "no", "n", "0", "off"}

# Keys models commonly use to wrap the *real* arguments in an extra layer.
_WRAPPER_KEYS = ("arguments", "args", "parameters", "params", "input", "kwargs")


def _is_union(annotation: Any) -> bool:
    import typing

    if get_origin(annotation) is typing.Union:
        return True
    # Python 3.10+ ``X | Y`` syntax
    try:
        import types

        return isinstance(annotation, types.UnionType)  # type: ignore[attr-defined]
    except Exception:
        return False


def _field_origin(annotation: Any) -> Any:
    """Return the base type of *annotation*, unwrapping Optional/Union arms."""
    if _is_union(annotation):
        # Unwrap Optional[X] / Union[X, None] to X when there is one real arm.
        arms = [a for a in get_args(annotation) if a is not type(None)]
        if len(arms) == 1:
            return _field_origin(arms[0])
        return annotation
    origin = get_origin(annotation)
    return origin if origin is not None else annotation


def _expected_types(schema: Type[BaseModel]) -> Dict[str, Any]:
    """Map each field name to its (origin) annotation for coercion decisions."""
    out: Dict[str, Any] = {}
    for name, fld in schema.model_fields.items():
        out[name] = fld.annotation
    return out


def _coerce_scalar(value: Any, annotation: Any) -> Any:
    """Coerce a single scalar string toward *annotation* where it is safe."""
    if not isinstance(value, str):
        return value
    target = annotation
    if _is_union(annotation):
        arms = [a for a in get_args(annotation) if a is not type(None)]
        target = arms[0] if len(arms) == 1 else annotation

    stripped = value.strip()
    if target is bool:
        low = stripped.lower()
        if low in _TRUE_WORDS:
            return True
        if low in _FALSE_WORDS:
            return False
        return value
    if target is int:
        try:
            # Reject floats like "3.5" for int targets — let validation flag it.
            return int(stripped)
        except (ValueError, TypeError):
            return value
    if target is float:
        try:
            return float(stripped)
        except (ValueError, TypeError):
            return value
    return value


def _maybe_json(value: Any) -> Any:
    """Parse a JSON-looking string into a dict/list; otherwise return as-is."""
    if not isinstance(value, str):
        return value
    s = value.strip()
    if s[:1] in ("{", "[") and s[-1:] in ("}", "]"):
        try:
            return json.loads(s)
        except (ValueError, TypeError):
            return value
    return value


def repair_arguments(
    schema: Type[BaseModel],
    raw: Dict[str, Any],
    *,
    fuzzy_cutoff: float = 0.7,
) -> Dict[str, Any]:
    """
    Best-effort repair of model-supplied *raw* arguments against *schema*.

    The goal is to turn *almost right* tool calls into *valid* ones so the agent
    can make progress instead of bouncing a validation error back to the model.
    Repairs applied (each is conservative and only fires when unambiguous):

    1. **Payload unwrapping** — ``{"arguments": {...}}`` → ``{...}`` when the
       sole key is a known wrapper key and its value is a dict.
    2. **Fuzzy key matching** — ``{"citi": "Paris"}`` → ``{"city": "Paris"}``
       using difflib against the real field names (only when the target field
       wasn't already provided).
    3. **JSON-string unwrapping** — a string value for a dict/list/model field is
       parsed with ``json.loads``.
    4. **Scalar coercion** — ``"5"`` → ``5`` for int fields, ``"true"`` → ``True``
       for bool fields, etc.

    The original dict is never mutated; a new dict is returned. This function
    never raises — anything it cannot confidently fix is passed through untouched
    so that normal Pydantic validation produces the canonical error message.
    """
    if not isinstance(raw, dict):
        return raw  # nothing we can do; let validation handle it

    expected = _expected_types(schema)
    field_names = list(expected.keys())

    # 1. Unwrap a single wrapper key whose value is a dict.
    if len(raw) == 1:
        (only_key, only_val), = raw.items()
        if (
            only_key not in expected
            and only_key.lower() in _WRAPPER_KEYS
            and isinstance(only_val, dict)
        ):
            raw = only_val

    repaired: Dict[str, Any] = {}
    for key, value in raw.items():
        target_key = key
        # 2. Fuzzy-match unknown keys to a real field name.
        if key not in expected:
            candidates = difflib.get_close_matches(
                key, field_names, n=1, cutoff=fuzzy_cutoff
            )
            if candidates and candidates[0] not in raw and candidates[0] not in repaired:
                target_key = candidates[0]

        annotation = expected.get(target_key)
        if annotation is not None:
            origin = _field_origin(annotation)
            # 3. JSON-string unwrapping for structured fields.
            if origin in (dict, list) or (
                isinstance(origin, type) and issubclass(origin, BaseModel)
            ):
                value = _maybe_json(value)
            else:
                # 4. Scalar coercion.
                value = _coerce_scalar(value, annotation)

        repaired[target_key] = value

    return repaired


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

def approx_tokens(text: str) -> int:
    """
    Rough token estimate using the common ``chars / 4`` heuristic.

    Deliberately provider-agnostic and dependency-free — exact token counting
    would require a model-specific tokenizer. Good enough to enforce a budget
    ceiling and warn before costs spiral.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Usage tracking + budget enforcement
# ---------------------------------------------------------------------------

@dataclass
class UsageTracker:
    """
    Accumulates per-run usage and enforces optional ceilings.

    Parameters
    ----------
    max_tool_calls:
        Hard cap on the number of tool executions in a single run. When
        exceeded, :class:`BudgetExceededError` is raised.
    token_budget:
        Hard cap on the approximate number of tokens (model outputs + tool
        results) consumed in a single run.

    The tracker is created fresh for each ``run``/``arun`` so limits apply
    per-run, not for the lifetime of the agent.
    """

    max_tool_calls: Optional[int] = None
    token_budget: Optional[int] = None

    steps: int = 0
    tool_calls: int = 0
    tokens: int = 0

    def add_step(self) -> None:
        self.steps += 1

    def add_model_output(self, text: str) -> None:
        self.tokens += approx_tokens(text or "")
        self._check_tokens()

    def add_tool_call(self, output: str = "") -> None:
        self.tool_calls += 1
        self.tokens += approx_tokens(output or "")
        if self.max_tool_calls is not None and self.tool_calls > self.max_tool_calls:
            raise BudgetExceededError("tool_calls", self.max_tool_calls, self.tool_calls)
        self._check_tokens()

    def _check_tokens(self) -> None:
        if self.token_budget is not None and self.tokens > self.token_budget:
            raise BudgetExceededError("tokens", self.token_budget, self.tokens)

    def as_dict(self) -> Dict[str, int]:
        return {"steps": self.steps, "tool_calls": self.tool_calls, "tokens": self.tokens}


# ---------------------------------------------------------------------------
# Repeated-call detection
# ---------------------------------------------------------------------------

@dataclass
class CallSignatureCounter:
    """
    Tracks how many times each ``(tool_name, arguments)`` signature is seen.

    When a single signature is requested ``max_repeats`` times within one run,
    :meth:`record` raises :class:`RepeatedToolCallError`. This breaks the
    "model keeps calling the same tool with the same inputs" loop early.

    A ``max_repeats`` of ``None`` disables the check.
    """

    max_repeats: Optional[int] = None
    _seen: Dict[Tuple[str, str], int] = field(default_factory=dict)

    @staticmethod
    def _signature(tool_name: str, arguments: Dict[str, Any]) -> Tuple[str, str]:
        try:
            arg_key = json.dumps(arguments, sort_keys=True, default=str)
        except (TypeError, ValueError):
            arg_key = repr(arguments)
        return (tool_name, arg_key)

    def record(self, tool_name: str, arguments: Dict[str, Any]) -> None:
        if self.max_repeats is None:
            return
        sig = self._signature(tool_name, arguments)
        self._seen[sig] = self._seen.get(sig, 0) + 1
        if self._seen[sig] >= self.max_repeats:
            raise RepeatedToolCallError(tool_name, self._seen[sig])
