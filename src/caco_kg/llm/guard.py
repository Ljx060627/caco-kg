"""Strict JSON schema and answer-leak guardrails for LLM node scoring."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

FORBIDDEN_KEYS = {"answer", "entity", "explanation", "reason", "path", "best_entity"}
ANSWER_PHRASE_RE = re.compile(
    r"(答案是|正确答案|最终答案|the\s+answer\s+is|final\s+answer\s+is)", re.IGNORECASE
)


@dataclass
class GuardStats:
    """Counters summarizing LLM guardrail interventions."""

    requests: int = 0
    schema_violations: int = 0
    parse_failures: int = 0
    range_clipped: int = 0
    answer_leaks: int = 0
    http_failures: int = 0

    @property
    def total_violations(self) -> int:
        """Total hard violations (schema, parse, answer leak, HTTP failure)."""
        return (
            self.schema_violations
            + self.parse_failures
            + self.answer_leaks
            + self.http_failures
        )

    def to_dict(self) -> dict[str, int]:
        """Return serializable counters."""
        return {
            "requests": self.requests,
            "schema_violations": self.schema_violations,
            "parse_failures": self.parse_failures,
            "range_clipped": self.range_clipped,
            "answer_leaks": self.answer_leaks,
            "http_failures": self.http_failures,
            "total_violations": self.total_violations,
        }


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from raw model output (tolerating code fences)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if 0 <= start < end:
            try:
                obj = json.loads(cleaned[start : end + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
        return None


def validate_scores_payload(
    raw_text: str,
    candidate_cids: list[str],
    stats: GuardStats,
) -> dict[str, float] | None:
    """Validate raw LLM output and extract ``cid -> score in [0,1]`` mapping.

    Guardrail rules (checked in order):
    1. No forbidden top-level keys (``answer``, ``reason``, ...) and no ``答案是 / the
    answer is``
       phrases in raw output; otherwise record ``answer_leaks`` and reject.
    2. Valid JSON object with top-level key ``scores`` as a dict whose keys are a
    subset of
       requested candidate IDs; otherwise record ``parse_failures`` /
       ``schema_violations``.
    3. Numeric finite scores are clipped to ``[0, 1]`` (counted in ``range_clipped``).

    Returns ``None`` if hard validation fails (caller applies neutral 0.5 fallback and
    logs it).
    """
    stats.requests += 1
    if ANSWER_PHRASE_RE.search(raw_text):
        stats.answer_leaks += 1
        return None

    obj = _extract_json_object(raw_text)
    if obj is None:
        stats.parse_failures += 1
        return None

    lower_keys = {str(k).lower() for k in obj}
    if lower_keys & FORBIDDEN_KEYS:
        stats.answer_leaks += 1
        return None
    if set(obj.keys()) != {"scores"} or not isinstance(obj.get("scores"), dict):
        stats.schema_violations += 1
        return None

    allowed = set(candidate_cids)
    out: dict[str, float] = {}
    for k, v in obj["scores"].items():
        if str(k) not in allowed:
            stats.schema_violations += 1
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            stats.schema_violations += 1
            continue
        fv = float(v)
        if fv != fv or fv in (float("inf"), float("-inf")):
            stats.parse_failures += 1
            return None
        if fv < 0.0 or fv > 1.0:
            stats.range_clipped += 1
            fv = min(1.0, max(0.0, fv))
        out[str(k)] = fv

    if not out:
        stats.schema_violations += 1
        return None
    return out
