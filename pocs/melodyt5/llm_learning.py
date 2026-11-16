"""Optional LLM writing layer for rule-grounded harmony lessons.

The deterministic music-theory analyzer remains the source of truth. This
module only turns those structured facts into concise teaching language.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import re
from typing import Any, Mapping

from pocs.melodyt5.learning import ChordLesson, ProgressionLesson


KIMI_BASE_URL = "https://api.moonshot.cn/v1"
DEFAULT_KIMI_MODEL = "kimi-k3"
REQUIRED_OUTPUT_FIELDS = (
    "short_explanation",
    "why_it_fits",
    "what_to_listen_for",
    "advanced_note",
)


class LearningLLMError(RuntimeError):
    """Raised when the optional explanation service cannot return safe JSON."""


@dataclass(frozen=True)
class LearningLLMExplanation:
    short_explanation: str
    why_it_fits: str
    what_to_listen_for: str
    advanced_note: str


def build_learning_facts(
    *,
    key: str,
    chord: ChordLesson,
    progression: ProgressionLesson,
    learner_level: str = "beginner",
) -> dict[str, object]:
    """Serialize verified rule output for the LLM without raw MIDI or user data."""

    if learner_level not in {"beginner", "intermediate", "advanced"}:
        raise ValueError("learner_level must be beginner, intermediate, or advanced")
    return {
        "learner_level": learner_level,
        "key": key,
        "selected_chord": asdict(chord),
        "progression": asdict(progression),
    }


class KimiLearningExplainer:
    """Use Kimi as a constrained prose layer over verified lesson facts."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model or os.environ.get(
            "KIMI_MODEL",
            DEFAULT_KIMI_MODEL,
        )
        if client is not None:
            self._client = client
            return

        resolved_key = api_key or os.environ.get("MOONSHOT_API_KEY")
        if not resolved_key:
            raise LearningLLMError(
                "MOONSHOT_API_KEY is not set. Export it in your terminal before running."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LearningLLMError(
                "The openai package is missing. Re-run scripts/setup_melodyt5_poc.sh."
            ) from exc
        self._client = OpenAI(api_key=resolved_key, base_url=KIMI_BASE_URL)

    def explain(
        self,
        facts: Mapping[str, object],
        *,
        max_tokens: int = 700,
    ) -> LearningLLMExplanation:
        """Return a validated explanation while preserving the supplied facts."""

        if not facts:
            raise ValueError("facts must not be empty")
        request: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _system_prompt()},
                {
                    "role": "user",
                    "content": "Verified music-analysis JSON:\n"
                    + json.dumps(facts, ensure_ascii=False, sort_keys=True),
                },
            ],
            "response_format": {"type": "json_object"},
            "max_completion_tokens": max_tokens,
            "temperature": 0.2,
            "stream": False,
        }
        if self.model.startswith("kimi-k2."):
            request["extra_body"] = {"thinking": {"type": "disabled"}}
        try:
            content = self._request_content(request)
            payload = _parse_json_object(content)
        except LearningLLMError as first_error:
            if "valid JSON" not in str(first_error):
                raise
            repair_request = dict(request)
            repair_request["messages"] = [
                *request["messages"],
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": (
                        "Rewrite the previous answer as one complete JSON object only. "
                        "Use exactly the four required string fields, with no Markdown fence or commentary."
                    ),
                },
            ]
            repair_request["max_completion_tokens"] = max(max_tokens, 900)
            repaired_content = self._request_content(repair_request)
            payload = _parse_json_object(repaired_content)
        return _validate_explanation(payload)

    def _request_content(self, request: Mapping[str, object]) -> str:
        try:
            response = self._client.chat.completions.create(**request)
        except Exception as exc:
            raise LearningLLMError(
                "the request failed. Check the API key, model access, network connection, and account balance."
            ) from exc
        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError) as exc:
            raise LearningLLMError("Kimi returned an unexpected response shape") from exc
        if not content or not content.strip():
            raise LearningLLMError("Kimi returned an empty explanation; please retry")
        return content


def _parse_json_object(content: str) -> object:
    """Accept strict JSON plus common harmless wrappers from compatible APIs."""

    cleaned = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        if start >= 0:
            try:
                payload, _ = json.JSONDecoder().raw_decode(cleaned[start:])
                return payload
            except json.JSONDecodeError:
                pass
    raise LearningLLMError("Kimi did not return valid JSON")


def _validate_explanation(payload: object) -> LearningLLMExplanation:
    if not isinstance(payload, dict):
        raise LearningLLMError("The explanation JSON must be an object")
    cleaned: dict[str, str] = {}
    for field in REQUIRED_OUTPUT_FIELDS:
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            raise LearningLLMError(f"The explanation is missing a non-empty {field!r}")
        cleaned[field] = value.strip()
    return LearningLLMExplanation(**cleaned)


def _system_prompt() -> str:
    return """You are the optional teaching-language layer in a music co-creation app.
The user message contains verified JSON produced by deterministic music-theory rules.
Treat the supplied key, chord spelling, Roman numeral, function, scores, note
categories, cadence, and voicing as authoritative. Never recalculate or contradict
them. You may explain standard music-theory concepts, but do not invent notes,
scores, chords, user intentions, emotional certainty, or historical claims.
Preserve uppercase and lowercase Roman numerals exactly. Do not describe a
borrowed chord as diatonic; clearly distinguish it from its diatonic counterpart.
If the facts are insufficient, state that the interpretation depends on context.
Adapt vocabulary to learner_level and keep each field to one or two short sentences.
Return one complete JSON object only, with no Markdown fence or commentary and
with exactly these string fields:
{
  "short_explanation": "plain-language harmonic role",
  "why_it_fits": "how the verified melody and progression evidence supports it",
  "what_to_listen_for": "one concrete listening cue",
  "advanced_note": "one deeper but cautious theoretical observation"
}
"""
