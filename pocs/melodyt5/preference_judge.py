"""Grounded, auditable LLM judgments for MelodyT5 preference data.

The deterministic metrics are evidence, not labels.  The language model may
also make qualitative observations from the ABC, but it must tie them to
specific symbolic events and keep them separate from the supplied metrics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import re
from typing import Any, Mapping


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-plus"

METRIC_DEFINITIONS = {
    "motif_similarity": (
        "0-1 overlap of transposition-invariant interval, contour, onset-gap, "
        "and duration patterns. High values may mean meaningful recall or mechanical copying."
    ),
    "rhythm_similarity": (
        "0-1 overlap of phrase-relative onsets, within-bar onsets, and note durations. "
        "High values are evidence of rhythmic continuity, not proof of phrase quality."
    ),
    "pitch_class_similarity": (
        "0-1 overlap of seed and continuation pitch-class distributions. It describes "
        "shared pitch material, not harmonic correctness by itself."
    ),
    "boundary_smoothness": (
        "0-1 heuristic based on the interval from the seed's final note to the "
        "continuation's first note. It only describes the local join."
    ),
    "register_similarity": (
        "0-1 similarity of average pitch register. A deliberate register change can still be musical."
    ),
    "density_similarity": (
        "0-1 similarity of notes per bar. It is descriptive and should not automatically reward sameness."
    ),
    "repetition_sanity": (
        "0-1 heuristic that penalizes excess consecutive pitch repetition relative to the seed "
        "and frequent leaps larger than a fifth."
    ),
    "key_adherence": (
        "Fraction of continuation notes inside the declared major or natural-minor scale. "
        "Chromatic notes can be expressive, so this is supporting evidence rather than a veto."
    ),
    "notes_per_bar": "Continuation note density, reported as notes per bar.",
    "rest_fraction": "Fraction of continuation time steps not covered by a sounding note.",
    "sounding_coverage": "Fraction of continuation time steps covered by a sounding note.",
}

REQUIRED_FIELDS = (
    "preferred",
    "a_acceptable",
    "b_acceptable",
    "confidence",
    "summary",
    "metric_evidence",
    "additional_observations",
    "limitations",
)


class PreferenceJudgeError(RuntimeError):
    """Raised when the judge request or response is unusable."""


@dataclass(frozen=True)
class PairDecision:
    preferred: str
    a_acceptable: bool
    b_acceptable: bool
    confidence: float
    summary: str
    metric_evidence: tuple[str, ...]
    additional_observations: tuple[str, ...]
    limitations: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        value = asdict(self)
        for field in ("metric_evidence", "additional_observations", "limitations"):
            value[field] = list(value[field])
        return value


def evidence_measurements(metrics: Mapping[str, object]) -> dict[str, object]:
    """Keep independent evidence while removing existing aggregate scores."""

    components = metrics.get("continuity_components", {})
    if not isinstance(components, Mapping):
        components = {}
    result: dict[str, object] = {
        key: metrics[key]
        for key in ("notes_per_bar", "sounding_coverage", "rest_fraction", "key_adherence")
        if key in metrics
    }
    for key in (
        "motif_similarity",
        "rhythm_similarity",
        "pitch_class_similarity",
        "boundary_smoothness",
        "register_similarity",
        "density_similarity",
        "repetition_sanity",
    ):
        if key in components:
            result[key] = components[key]
    return result


def build_pair_payload(
    request: Mapping[str, object],
    candidate_a: Mapping[str, object],
    candidate_b: Mapping[str, object],
) -> dict[str, object]:
    """Build one comparison without leaking an existing aggregate ranking."""

    from pocs.melodyt5.abc_codec import abc_to_material
    def events(abc, bars):
        material = abc_to_material(abc, material_id="judge", bar_count=bars)
        return [asdict(note) for note in material.notes]

    bars = int(request["seed_bars"]) + int(request["target_bars"])
    return {
        "event_units": "NoteEvent positions and durations use 16 steps per 4/4 bar. ABC suffixes are durations, not octaves or repeated notes. G2 and G4 have identical pitch.",
        "key_context": "ABC and events are normalized to model_key; source_key describes the original before transposition, not a conflicting annotation.",
        "seed_note_events": events(request["seed_abc"], int(request["seed_bars"])),
        "task": "pairwise_seed_conditioned_melody_continuation_judgment",
        "seed_id": request["seed_id"],
        "declared_source_key": request.get("source_key"),
        "model_key": request.get("model_key"),
        "seed_bars": request.get("seed_bars"),
        "continuation_bars": request.get("target_bars"),
        "seed_abc": request["seed_abc"],
        "metric_definitions": METRIC_DEFINITIONS,
        "candidate_a": {
            "full_note_events": events(candidate_a["generated_full_abc"], bars),
            "candidate_id": candidate_a["candidate_id"],
            "full_seed_and_continuation_abc": candidate_a["generated_full_abc"],
            "computed_evidence": evidence_measurements(candidate_a.get("measurements", {})),
        },
        "candidate_b": {
            "full_note_events": events(candidate_b["generated_full_abc"], bars),
            "candidate_id": candidate_b["candidate_id"],
            "full_seed_and_continuation_abc": candidate_b["generated_full_abc"],
            "computed_evidence": evidence_measurements(candidate_b.get("measurements", {})),
        },
    }


class PreferenceJudge:
    """Call an OpenAI-compatible API and validate one pairwise judgment."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        enable_thinking: bool = False,
        client: Any | None = None,
    ) -> None:
        self.model = model or os.environ.get("JUDGE_MODEL", DEFAULT_MODEL)
        self.base_url = base_url or os.environ.get("JUDGE_BASE_URL", DEFAULT_BASE_URL)
        self.enable_thinking = enable_thinking
        if client is not None:
            self._client = client
            return

        resolved_key = (
            api_key
            or os.environ.get("JUDGE_API_KEY")
            or os.environ.get("DASHSCOPE_API_KEY")
        )
        if not resolved_key:
            raise PreferenceJudgeError(
                "Set JUDGE_API_KEY or DASHSCOPE_API_KEY before calling the judge."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise PreferenceJudgeError(
                "The openai package is missing. Re-run scripts/setup_melodyt5_poc.sh."
            ) from exc
        self._client = OpenAI(
            api_key=resolved_key,
            base_url=self.base_url,
            max_retries=3,
            timeout=90.0,
        )

    def compare(self, payload: Mapping[str, object]) -> PairDecision:
        if not payload:
            raise ValueError("payload must not be empty")
        request = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt()},
                {
                    "role": "user",
                    "content": "Comparison input JSON:\n"
                    + json.dumps(payload, ensure_ascii=False, sort_keys=True),
                },
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
            "max_tokens": 1100,
            "stream": False,
        }
        if self.enable_thinking:
            request["extra_body"] = {"enable_thinking": True}
            # Reasoning tokens share the output budget on thinking models.
            request["max_tokens"] = 4096
            request["stream"] = True
        try:
            response = self._client.chat.completions.create(**request)
            if self.enable_thinking:
                # The provider emits private reasoning separately. Keep only the
                # final answer so the JSON validator receives one clean object.
                content = "".join(
                    chunk.choices[0].delta.content or ""
                    for chunk in response
                    if chunk.choices
                )
            else:
                content = response.choices[0].message.content
        except Exception as exc:
            causes = []
            cause = exc.__cause__
            while cause is not None and len(causes) < 5:
                causes.append(f"{type(cause).__name__}: {cause}")
                cause = cause.__cause__
            raise PreferenceJudgeError(
                "Judge request failed: "
                f"{type(exc).__name__}: {exc}. "
                + ("Underlying cause: " + " -> ".join(causes) + ". " if causes else "")
                +
                "Check the API key, base URL, model access, network, and balance."
            ) from exc
        if not content or not content.strip():
            raise PreferenceJudgeError("Judge returned empty content")
        return validate_decision(parse_json_object(content))


def system_prompt() -> str:
    return """You are an auditable evaluator of symbolic melody continuations.

Compare A and B for the same seed. Judge (1) whether each continuation follows or meaningfully
develops the seed, (2) whether it forms a convincing musical phrase, and (3) whether the boundary
from seed to continuation is natural.

Use the parsed NoteEvent table as authoritative for pitches and durations. ABC L:1/16 means
a16 is ONE whole-bar note, not sixteen notes; numerical suffixes do not change pitch.
No chords or bass are supplied. Do not assert specific harmonic progressions, chord functions,
authentic/half/plagal cadences, or tonic prolongations. You may describe a melodic sense of
rest or continuation with concrete note evidence and uncertainty. Do not require every excerpt
to close. Avoid inventing harmonic explanations for a preferred candidate.

The computed metrics are supporting evidence, not a fixed weighted score. Interpret them in context:
high similarity may be coherent or mechanically repetitive; lower similarity may be purposeful
development or unrelated drift. Do not copy any hidden or aggregate rank because none is supplied.

You may add qualitative musical observations that the metrics do not capture, including phrase arc,
motivic transformation, rhythmic direction, internal repetition, interval handling, tension and
release, and the sense of continuation versus abrupt restart. This is a real part of the judgment,
not merely a reweighting of metrics. Every additional observation must cite a concrete ABC pattern,
bar, note relation, rhythm, or contour. Do not claim to hear timbre, dynamics, expression, or audio.
Do not invent metric values or notes.

Choose A, B, or tie. Acceptability is stricter than preference: mark a candidate acceptable only if it
could reasonably serve as a positive training example without repair. Both may be unacceptable.
Use confidence to express evidence strength, not rhetorical certainty.

Return one JSON object only with exactly these fields:
{
  "preferred": "A" | "B" | "tie",
  "a_acceptable": true | false,
  "b_acceptable": true | false,
  "confidence": number from 0 to 1,
  "summary": "brief comparative conclusion",
  "metric_evidence": ["brief observations tied to supplied metric values"],
  "additional_observations": ["brief ABC-grounded observations not reducible to the metrics"],
  "limitations": ["uncertainties or limits of symbolic-only evaluation"]
}
Do not provide hidden chain-of-thought. Keep each list concise and evidence-based."""


def parse_json_object(content: str) -> object:
    cleaned = content.strip()
    fenced = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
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
    raise PreferenceJudgeError("Judge did not return valid JSON")


def validate_decision(payload: object) -> PairDecision:
    if not isinstance(payload, dict):
        raise PreferenceJudgeError("Judge JSON must be an object")
    missing = [field for field in REQUIRED_FIELDS if field not in payload]
    if missing:
        raise PreferenceJudgeError(f"Judge JSON is missing fields: {missing}")

    preferred = payload["preferred"]
    if preferred not in {"A", "B", "tie"}:
        raise PreferenceJudgeError("preferred must be A, B, or tie")
    for field in ("a_acceptable", "b_acceptable"):
        if not isinstance(payload[field], bool):
            raise PreferenceJudgeError(f"{field} must be boolean")
    confidence = payload["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise PreferenceJudgeError("confidence must be numeric")
    confidence = float(confidence)
    if not 0.0 <= confidence <= 1.0:
        raise PreferenceJudgeError("confidence must be between 0 and 1")
    summary = payload["summary"]
    if not isinstance(summary, str) or not summary.strip():
        raise PreferenceJudgeError("summary must be a non-empty string")

    lists: dict[str, tuple[str, ...]] = {}
    for field in ("metric_evidence", "additional_observations", "limitations"):
        value = payload[field]
        if not isinstance(value, list) or any(
            not isinstance(item, str) or not item.strip() for item in value
        ):
            raise PreferenceJudgeError(f"{field} must be a list of non-empty strings")
        lists[field] = tuple(item.strip() for item in value)

    return PairDecision(
        preferred=preferred,
        a_acceptable=payload["a_acceptable"],
        b_acceptable=payload["b_acceptable"],
        confidence=confidence,
        summary=summary.strip(),
        metric_evidence=lists["metric_evidence"],
        additional_observations=lists["additional_observations"],
        limitations=lists["limitations"],
    )
