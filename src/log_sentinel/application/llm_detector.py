"""Asking a general LLM the same question the specialist answers: is this log sequence anomalous?"""
from collections import Counter

from log_sentinel.ports.llm import LLM

SCHEMA = {
    "type": "object",
    "properties": {"anomalous": {"type": "boolean"}, "reason": {"type": "string"},
                   "confidence": {"type": "integer", "minimum": 0, "maximum": 100}},
    "required": ["anomalous", "reason", "confidence"],
}

PROMPT = """You are a site reliability engineer. Below are the log lines of {what} from {system}.
Decide whether this {unit} shows anomalous behaviour (a failure or an abnormal execution) or is normal.
Answer with anomalous true or false, a one-sentence reason, and your confidence from 0 to 100.
{examples}
Logs:
{logs}"""

EXAMPLE = """
Example ({label}):
{logs}
"""


def render(lines: list[str], dedupe: bool, max_lines: int = 60, max_chars: int = 200) -> str:
    """Raw lines, or for long windows each distinct message once with how many times it appeared.
    Capped so a 5-minute BGL window (some have hundreds of distinct messages) still fits the model's context."""
    if not dedupe:
        return "\n".join(line[:max_chars] for line in lines[:max_lines * 2])
    counted = Counter(lines).most_common(max_lines)
    return "\n".join(f"[{n}x] {line[:max_chars]}" for line, n in counted)


def ask(llm: LLM, logs: str, system: str, what: str, unit: str, examples: list[tuple[str, str]] = ()) -> dict:
    shots = "".join(EXAMPLE.format(label=label, logs=text) for label, text in examples)
    return llm.json(PROMPT.format(what=what, system=system, unit=unit, logs=logs,
                                  examples=("\nHere are labelled examples first." + shots) if shots else ""), SCHEMA)


def precision_at_prevalence(recall: float, false_positive_rate: float, prevalence: float) -> float:
    """Precision a detector would have on the real stream, from a balanced sample's recall and false-positive rate."""
    tp = recall * prevalence
    fp = false_positive_rate * (1 - prevalence)
    return tp / (tp + fp) if tp + fp else 0.0
