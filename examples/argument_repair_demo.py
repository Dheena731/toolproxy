"""
examples/argument_repair_demo.py — toolproxy v0.6

Demonstrates repair_arguments(): best-effort coercion of messy,
model-supplied tool arguments to match a Pydantic schema *before*
validation runs. This turns "almost right" tool calls into valid ones
so the agent can make progress instead of bouncing an error back.

Four common failure modes are repaired here:
  1. Misspelled key      — {"cty": "Paris"}        → {"city": "Paris"}
  2. Stringified number  — {"days": "3"}           → {"days": 3}
  3. Stringified JSON     — {"opts": '{"a": "b"}'} → {"opts": {"a": "b"}}
  4. Wrapper unwrapping   — {"arguments": {...}}    → {...}

Run:
    python examples/argument_repair_demo.py

No API key needed (pure function calls + Pydantic models).
"""
import sys
from typing import Dict, Optional

from pydantic import BaseModel

# Make the ✓ / unicode banner printable on Windows consoles (cp1252).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# repair_arguments is part of the v0.6 public API. Fall back to the
# guardrails module for installs where the top-level re-export isn't present.
try:
    from toolproxy import repair_arguments
except ImportError:  # pragma: no cover
    from toolproxy.guardrails import repair_arguments


# ---------------------------------------------------------------------------
# Define a couple of tool-argument schemas
# ---------------------------------------------------------------------------

class WeatherArgs(BaseModel):
    city: str
    days: int


class SearchArgs(BaseModel):
    location: str
    options: Dict[str, str]
    verbose: Optional[bool] = None


# ---------------------------------------------------------------------------
# Messy inputs a model might realistically produce, paired with the schema
# they should be repaired against.
# ---------------------------------------------------------------------------

cases = [
    # 1. Misspelled key — fuzzy-matched back to the real field name.
    (WeatherArgs, {"cty": "Paris", "days": 3}, "Misspelled key"),
    # 2. Stringified number — coerced to int.
    (WeatherArgs, {"city": "Tokyo", "days": "5"}, "Stringified number"),
    # 3. Stringified-JSON dict value — parsed into a real dict (+ bool coercion).
    (
        SearchArgs,
        {"location": "Berlin", "options": '{"unit": "metric"}', "verbose": "true"},
        "Stringified-JSON dict value",
    ),
    # 4. {"arguments": {...}} wrapper — unwrapped to the inner payload.
    (
        WeatherArgs,
        {"arguments": {"city": "Chennai", "days": "2"}},
        "Wrapper key unwrapping",
    ),
]


def main():
    print("=" * 60)
    print("  toolproxy v0.6 — Argument Repair Demo")
    print("=" * 60)
    print("  No API key needed — pure repair_arguments() calls.")
    print("=" * 60)
    print()

    for schema, raw, label in cases:
        fixed = repair_arguments(schema, raw)
        print(f"{label}  (schema: {schema.__name__})")
        print(f"  before: {raw}")
        print(f"  after:  {fixed}")
        # The repaired dict should now validate cleanly against the schema.
        validated = schema(**fixed)
        print(f"  valid:  {validated!r}")
        print()

    print("✓ Every messy input was repaired into a valid tool call.")


if __name__ == "__main__":
    main()
