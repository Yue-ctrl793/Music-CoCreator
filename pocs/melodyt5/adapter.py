"""Canonical study adapter for seed-conditioned MelodyT5 continuation."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math
from typing import Any

from pocs.melodyt5.abc_codec import abc_to_material, build_generation_prompt
from pocs.melodyt5.engine import MelodyT5Engine, MelodyT5PocError
from src.study.continuity import notes_in_window, score_continuation
from src.study.generation import GenerationRequest
from src.study.models import Candidate, MusicalMaterial, NoteEvent


STEPS_PER_BAR = 16
DENSITY_TARGET_BANDS = {
    "LOW": (0.55, 0.80),
    "MED": (0.90, 1.10),
    "MEDIUM": (0.90, 1.10),
    "HIGH": (1.20, 1.55),
}

# Continuity remains comparable across every Variation setting. Variation is a
# separate control-fit score; it must not redefine weak continuity as quality.
CONTINUITY_QUALITY_WEIGHTS = {
    "motif_similarity": 0.30,
    "rhythm_similarity": 0.20,
    "pitch_class_similarity": 0.10,
    "boundary_smoothness": 0.15,
    "register_similarity": 0.10,
    "repetition_sanity": 0.10,
    "key_adherence": 0.05,
}
VARIATION_CHANGE_WEIGHTS = {
    "motif_change": 0.50,
    "rhythm_change": 0.25,
    "pitch_class_change": 0.15,
    "register_change": 0.10,
}
VARIATION_TARGET_BANDS = {
    "LOW": (0.10, 0.30),
    "MED": (0.30, 0.55),
    "MEDIUM": (0.30, 0.55),
    "HIGH": (0.55, 0.75),
}
CONTINUITY_RANK_WEIGHT = 0.80
VARIATION_MATCH_RANK_WEIGHT = 0.20
VARIATION_MATCH_TOLERANCE = 0.25

_ROOT_PITCH_CLASSES = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
}
_SCALE_INTERVALS = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
}


class MelodyT5AdapterError(RuntimeError):
    """Raised when MelodyT5 cannot produce a complete ranked candidate set."""


@dataclass(frozen=True)
class MelodyT5AdapterSettings:
    model_id: str = "melodyt5-zero-shot-continuation-v1"
    model_pool_multiplier: int = 2
    max_attempt_multiplier: int = 3


class MelodyT5ContinuationAdapter:
    """Generate a pool, remove duplicates, and rerank MelodyT5 continuations."""

    def __init__(
        self,
        settings: MelodyT5AdapterSettings | None = None,
        *,
        runtime: MelodyT5Engine | Any | None = None,
    ) -> None:
        self.settings = settings or MelodyT5AdapterSettings()
        self._runtime = runtime

    @property
    def model_id(self) -> str:
        return self.settings.model_id

    def generate(self, request: GenerationRequest) -> tuple[Candidate, ...]:
        self._validate_request(request)
        runtime = self._runtime or MelodyT5Engine()
        context_material = _merge_context_materials(
            request.context_materials,
            target_start_bar=request.target_start_bar,
            steps_per_bar=request.beats_per_bar * request.steps_per_beat,
        )
        key = str(request.controls.get("key", "C major"))
        density = str(request.controls.get("density", "MED")).upper()
        variation = str(request.controls.get("variation", "LOW")).upper()
        cadence_requested = _control_enabled(
            request.controls.get("closing", request.is_final_segment)
        )
        enforce_cadence = request.is_final_segment and cadence_requested
        sampling = _sampling_for_variation(variation)
        prompt = build_generation_prompt(context_material, key=key)

        reference_bars = min(context_material.bar_count, 4)
        reference_notes = notes_in_window(
            request.context_materials,
            start_bar=request.target_start_bar - reference_bars,
            bar_count=reference_bars,
            steps_per_bar=request.beats_per_bar * request.steps_per_beat,
        )
        desired_pool = max(
            request.candidate_count,
            request.candidate_count * max(1, self.settings.model_pool_multiplier),
        )
        max_attempts = max(
            desired_pool,
            desired_pool * max(1, self.settings.max_attempt_multiplier),
        )
        pool: list[Candidate] = []
        signatures: set[tuple[tuple[int, int, int], ...]] = set()
        failures: list[str] = []
        key_filter_rejections = 0

        for attempt_index in range(max_attempts):
            if len(pool) >= desired_pool:
                break
            sampling_seed = _sampling_seed(request.request_id, attempt_index)
            try:
                abc = runtime.generate(
                    prompt,
                    target_bars=request.target_bar_count,
                    seed=sampling_seed,
                    top_p=sampling["top_p"],
                    top_k=sampling["top_k"],
                    temperature=sampling["temperature"],
                    enforce_bar_duration=True,
                )
                full = abc_to_material(
                    abc,
                    material_id=f"{request.request_id}:full:{attempt_index + 1}",
                    bar_count=context_material.bar_count + request.target_bar_count,
                )
                continuation = _continuation_slice(
                    full,
                    material_id=f"{request.request_id}:material:{attempt_index + 1}",
                    start_bar=request.target_start_bar,
                    bar_count=request.target_bar_count,
                )
                if enforce_cadence:
                    continuation = _enforce_melodic_cadence(continuation, key=key)
            except (MelodyT5PocError, ValueError) as exc:
                failures.append(f"attempt {attempt_index + 1}: {exc}")
                continue

            key_filter = _key_filter(continuation, key=key)
            if not key_filter["passes"]:
                key_filter_rejections += 1
                continue

            signature = tuple(
                (note.onset_step, note.duration_steps, note.pitch)
                for note in continuation.notes
            )
            if signature in signatures:
                continue
            signatures.add(signature)

            ranking = _rank_continuation(
                reference_notes,
                continuation,
                key=key,
                density=density,
                variation=variation,
                steps_per_bar=request.beats_per_bar * request.steps_per_beat,
                reference_bars=reference_bars,
            )
            pool.append(
                Candidate(
                    candidate_id=f"{request.request_id}:pool:{attempt_index + 1}",
                    generation_id=request.request_id,
                    scope=request.candidate_scope,
                    material=continuation,
                    model_id=self.model_id,
                    sampling_seed=sampling_seed,
                    controls=dict(request.controls),
                    phrase_index=request.phrase_index,
                    model_metadata={
                        "adapter": "MelodyT5ContinuationAdapter",
                        "candidate_source": "melodyt5_sample",
                        "training_task": "MelodyT5 generation-prefix zero-shot continuation",
                        "sampling": sampling,
                        "abc": abc,
                        "melodic_cadence_enforced": enforce_cadence,
                        "key_filter": key_filter,
                        "reranking": ranking,
                    },
                )
            )

        if len(pool) < request.candidate_count:
            detail = f" Last error: {failures[-1]}" if failures else ""
            if key_filter_rejections:
                detail += (
                    f" {key_filter_rejections} sample(s) exceeded the allowed number "
                    "of out-of-key notes."
                )
            raise MelodyT5AdapterError(
                "MelodyT5 did not produce three distinct, parseable continuations. "
                "Try generating another set or lowering Variation." + detail
            )

        pool.sort(key=_candidate_selection_key, reverse=True)
        selected = pool[: request.candidate_count]
        return tuple(
            replace(
                candidate,
                model_metadata={
                    **candidate.model_metadata,
                    "reranking": {
                        **candidate.model_metadata["reranking"],
                        "model_pool_size": len(pool),
                    },
                    "presentation_rank": index + 1,
                },
            )
            for index, candidate in enumerate(selected)
        )

    def _validate_request(self, request: GenerationRequest) -> None:
        if request.model_id != self.model_id:
            raise MelodyT5AdapterError(
                f"Request model_id {request.model_id!r} does not match {self.model_id!r}"
            )
        if request.beats_per_bar != 4 or request.steps_per_beat != 4:
            raise MelodyT5AdapterError("MelodyT5 POC requires a 4/4, 16-step grid")
        if request.target_bar_count not in {2, 4, 6, 8, 16}:
            raise MelodyT5AdapterError(
                "Continuation length must be 2, 4, 6, 8, or 16 bars"
            )
        if request.candidate_count != 3:
            raise MelodyT5AdapterError("This listening interface requires three candidates")


def _merge_context_materials(
    materials: tuple[MusicalMaterial, ...],
    *,
    target_start_bar: int,
    steps_per_bar: int,
) -> MusicalMaterial:
    """Assemble the seed and committed phrases into one contiguous model prefix."""

    ordered = sorted(materials, key=lambda material: material.start_bar)
    cursor = 0
    notes: list[NoteEvent] = []
    for material in ordered:
        if material.start_bar != cursor:
            raise MelodyT5AdapterError(
                "Continuation context must cover every bar before the generation target"
            )
        end_step = (material.start_bar + material.bar_count) * steps_per_bar
        if any(
            note.onset_step < material.start_bar * steps_per_bar
            or note.onset_step + note.duration_steps > end_step
            for note in material.notes
        ):
            raise MelodyT5AdapterError("Continuation context contains an out-of-range note")
        notes.extend(material.notes)
        cursor += material.bar_count

    if cursor != target_start_bar:
        raise MelodyT5AdapterError(
            "Continuation context does not end at the requested generation target"
        )
    return MusicalMaterial(
        material_id="merged-generation-context",
        start_bar=0,
        bar_count=target_start_bar,
        notes=tuple(notes),
    )


def _continuation_slice(
    full: MusicalMaterial,
    *,
    material_id: str,
    start_bar: int,
    bar_count: int,
) -> MusicalMaterial:
    start_step = start_bar * STEPS_PER_BAR
    end_step = (start_bar + bar_count) * STEPS_PER_BAR
    notes = tuple(
        NoteEvent(
            note_id=f"{material_id}:{index}",
            onset_step=note.onset_step,
            duration_steps=min(note.duration_steps, end_step - note.onset_step),
            pitch=note.pitch,
            velocity=note.velocity,
            origin="ai:melodyt5",
        )
        for index, note in enumerate(full.notes)
        if start_step <= note.onset_step < end_step
    )
    if not notes:
        raise ValueError("MelodyT5 output contained no notes after the seed")
    return MusicalMaterial(
        material_id=material_id,
        start_bar=start_bar,
        bar_count=bar_count,
        notes=notes,
    )


def _enforce_melodic_cadence(
    material: MusicalMaterial,
    *,
    key: str,
) -> MusicalMaterial:
    """Give a final continuation a clear two-beat dominant-to-tonic arrival."""

    try:
        root_name, _mode = key.split()
        tonic_pc = _ROOT_PITCH_CLASSES[root_name]
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Unsupported key: {key}") from exc

    end_step = (material.start_bar + material.bar_count) * STEPS_PER_BAR
    cadence_onset = end_step - 8
    reference_pitch = max(
        material.notes,
        key=lambda note: (note.onset_step, note.pitch),
    ).pitch
    dominant_pc = (tonic_pc + 7) % 12
    dominant_pitch = _nearest_pitch_class(reference_pitch, dominant_pc)
    tonic_pitch = _nearest_pitch_class(dominant_pitch, tonic_pc)
    retained: list[NoteEvent] = []
    for note in material.notes:
        if note.onset_step >= cadence_onset:
            continue
        duration = min(note.duration_steps, cadence_onset - note.onset_step)
        if duration > 0:
            retained.append(replace(note, duration_steps=duration))
    retained.extend(
        (
            NoteEvent(
                note_id=f"{material.material_id}:cadence-dominant",
                onset_step=cadence_onset,
                duration_steps=4,
                pitch=dominant_pitch,
                velocity=80,
                origin="ai:melodyt5-cadence",
            ),
            NoteEvent(
                note_id=f"{material.material_id}:cadence-tonic",
                onset_step=cadence_onset + 4,
                duration_steps=4,
                pitch=tonic_pitch,
                velocity=82,
                origin="ai:melodyt5-cadence",
            ),
        )
    )
    return replace(material, notes=tuple(retained))


def _nearest_pitch_class(reference_pitch: int, pitch_class: int) -> int:
    return min(
        (pitch for pitch in range(pitch_class, 128, 12)),
        key=lambda pitch: abs(pitch - reference_pitch),
    )


def _candidate_selection_key(candidate: Candidate) -> tuple[bool, float, float]:
    ranking = candidate.model_metadata["reranking"]
    density_control = ranking["density_control"]
    return (
        bool(density_control["in_target_band"]),
        -float(density_control["distance_to_band"]),
        float(ranking.get("selection_score", ranking["overall"])),
    )


def _density_control(
    seed_notes_per_bar: float,
    candidate_notes_per_bar: float,
    density: str,
) -> dict[str, object]:
    low, high = DENSITY_TARGET_BANDS.get(density, DENSITY_TARGET_BANDS["MED"])
    ratio = candidate_notes_per_bar / max(0.25, seed_notes_per_bar)
    if ratio < low:
        distance = low - ratio
    elif ratio > high:
        distance = ratio - high
    else:
        distance = 0.0
    scale = max(low, high - low)
    return {
        "ratio_to_reference": round(ratio, 6),
        "target_band": (low, high),
        "in_target_band": distance == 0.0,
        "distance_to_band": round(distance, 6),
        "fit": round(max(0.0, 1.0 - distance / scale), 6),
    }


def _rank_continuation(
    reference_notes: tuple[NoteEvent, ...],
    continuation: MusicalMaterial,
    *,
    key: str,
    density: str,
    variation: str,
    steps_per_bar: int,
    reference_bars: int,
) -> dict[str, object]:
    continuity = score_continuation(
        reference_notes,
        continuation,
        steps_per_bar=steps_per_bar,
        segment_bars=4,
        reference_bars=reference_bars,
    )
    components = dict(continuity["components"])
    raw_motif_similarity = float(components["motif_similarity"])
    density_control = _density_control(
        len(reference_notes) / max(1, reference_bars),
        len(continuation.notes) / continuation.bar_count,
        density,
    )
    key_adherence = _key_adherence(continuation.notes, key)
    ranking_components = {
        "motif_similarity": raw_motif_similarity,
        "rhythm_similarity": float(components["rhythm_similarity"]),
        "pitch_class_similarity": float(components["pitch_class_similarity"]),
        "boundary_smoothness": float(components["boundary_smoothness"]),
        "register_similarity": float(components["register_similarity"]),
        "repetition_sanity": float(components["repetition_sanity"]),
        "key_adherence": key_adherence,
    }
    continuity_quality = sum(
        ranking_components[name] * weight
        for name, weight in CONTINUITY_QUALITY_WEIGHTS.items()
    )
    variation_control = _variation_target_match(ranking_components, variation)
    variation_target_match = float(variation_control["fit"])
    overall = (
        CONTINUITY_RANK_WEIGHT * continuity_quality
        + VARIATION_MATCH_RANK_WEIGHT * variation_target_match
    )
    breathing_preference = _breathing_preference(
        reference_notes,
        continuation,
        steps_per_bar=steps_per_bar,
        reference_bars=reference_bars,
    )
    breathing_weight = float(breathing_preference["weight"])
    selection_score = (
        (1.0 - breathing_weight) * overall
        + breathing_weight * float(breathing_preference["score"])
    )
    return {
        "overall": round(overall, 6),
        "selection_score": round(selection_score, 6),
        "continuity_quality": round(continuity_quality, 6),
        "variation_target_match": round(variation_target_match, 6),
        "components": {
            name: round(value, 6) for name, value in ranking_components.items()
        },
        "weights": dict(CONTINUITY_QUALITY_WEIGHTS),
        "rank_weights": {
            "continuity_quality": CONTINUITY_RANK_WEIGHT,
            "variation_target_match": VARIATION_MATCH_RANK_WEIGHT,
        },
        "variation_profile": variation,
        "variation_control": variation_control,
        "density_control": density_control,
        "breathing_preference": breathing_preference,
        "ranking_method": "continuity_quality_plus_variation_match_v5",
    }


def _breathing_preference(
    reference_notes: tuple[NoteEvent, ...],
    continuation: MusicalMaterial,
    *,
    steps_per_bar: int,
    reference_bars: int,
) -> dict[str, object]:
    """Apply a tiny, non-blocking preference for rests or sustained notes.

    It activates only when the seed is an uninterrupted chain of quarter notes,
    and never rejects a candidate when the sampled pool contains no breathing.
    """

    ordered_reference = tuple(sorted(reference_notes, key=lambda note: note.onset_step))
    unbroken_quarters = (
        bool(ordered_reference)
        and all(note.duration_steps == 4 for note in ordered_reference)
        and len(ordered_reference) * 4 == reference_bars * steps_per_bar
        and all(
            current.onset_step == previous.onset_step + previous.duration_steps
            for previous, current in zip(ordered_reference, ordered_reference[1:])
        )
    )
    if not unbroken_quarters or continuation.bar_count < 4:
        return {
            "active": False,
            "score": 0.0,
            "weight": 0.0,
            "reason": "Seed already has rhythmic space or the continuation is short",
        }

    ordered = tuple(sorted(continuation.notes, key=lambda note: note.onset_step))
    start_step = continuation.start_bar * steps_per_bar
    end_step = (continuation.start_bar + continuation.bar_count) * steps_per_bar
    gaps = [max(0, ordered[0].onset_step - start_step)] if ordered else [end_step - start_step]
    gaps.extend(
        max(0, current.onset_step - (previous.onset_step + previous.duration_steps))
        for previous, current in zip(ordered, ordered[1:])
    )
    if ordered:
        gaps.append(max(0, end_step - (ordered[-1].onset_step + ordered[-1].duration_steps)))
    longest_gap = max(gaps, default=0)
    longest_note = max((note.duration_steps for note in ordered), default=0)
    if longest_gap >= 4:
        score = 1.0
    elif longest_gap >= 2:
        score = 0.85
    elif longest_note >= 8:
        score = 0.75
    elif longest_note >= 6:
        score = 0.60
    else:
        score = 0.0
    weight = 0.02 if continuation.bar_count == 4 else 0.03
    return {
        "active": True,
        "score": round(score, 6),
        "weight": weight,
        "longest_rest_steps": longest_gap,
        "longest_note_steps": longest_note,
    }


def _variation_target_match(
    continuity_components: dict[str, float],
    level: str,
) -> dict[str, object]:
    """Measure requested change separately from continuity quality."""

    changes = {
        "motif_change": 1.0 - continuity_components["motif_similarity"],
        "rhythm_change": 1.0 - continuity_components["rhythm_similarity"],
        "pitch_class_change": 1.0
        - continuity_components["pitch_class_similarity"],
        "register_change": 1.0 - continuity_components["register_similarity"],
    }
    observed = sum(
        changes[name] * weight for name, weight in VARIATION_CHANGE_WEIGHTS.items()
    )
    normalized = "MED" if level == "MEDIUM" else level
    low, high = VARIATION_TARGET_BANDS.get(
        normalized,
        VARIATION_TARGET_BANDS["MED"],
    )
    if observed < low:
        distance = low - observed
    elif observed > high:
        distance = observed - high
    else:
        distance = 0.0
    fit = max(0.0, 1.0 - distance / VARIATION_MATCH_TOLERANCE)
    return {
        "observed_change": round(observed, 6),
        "target_band": (low, high),
        "distance_to_band": round(distance, 6),
        "fit": round(fit, 6),
        "components": {name: round(value, 6) for name, value in changes.items()},
        "weights": dict(VARIATION_CHANGE_WEIGHTS),
    }


def _key_adherence(notes: tuple[NoteEvent, ...], key: str) -> float:
    allowed = _scale_pitch_classes(key)
    return sum(note.pitch % 12 in allowed for note in notes) / len(notes)


def _scale_pitch_classes(key: str) -> set[int]:
    try:
        root_name, mode = key.split()
        root = _ROOT_PITCH_CLASSES[root_name]
        return {(root + interval) % 12 for interval in _SCALE_INTERVALS[mode]}
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Unsupported key: {key}") from exc


def _key_filter(material: MusicalMaterial, *, key: str) -> dict[str, object]:
    """Reject strongly chromatic continuations before density and quality ranking."""

    allowed_pitch_classes = _scale_pitch_classes(key)
    out_of_key = tuple(
        note for note in material.notes if note.pitch % 12 not in allowed_pitch_classes
    )
    # Short continuations may contain one expressive chromatic note; six bars or
    # longer may contain two. The ceiling stays at two even for a 16-bar draft.
    allowed_count = max(1, min(2, math.ceil(material.bar_count / 4)))
    return {
        "passes": len(out_of_key) <= allowed_count,
        "allowed_out_of_key_notes": allowed_count,
        "out_of_key_note_count": len(out_of_key),
        "out_of_key_pitches": tuple(note.pitch for note in out_of_key),
        "key_adherence": round(_key_adherence(material.notes, key), 6),
    }


def _sampling_for_variation(level: str) -> dict[str, float | int]:
    return {
        "LOW": {"temperature": 0.9, "top_p": 0.75, "top_k": 6},
        "MED": {"temperature": 1.2, "top_p": 0.85, "top_k": 8},
        "MEDIUM": {"temperature": 1.2, "top_p": 0.85, "top_k": 8},
        "HIGH": {"temperature": 1.6, "top_p": 0.92, "top_k": 12},
    }.get(level, {"temperature": 1.2, "top_p": 0.85, "top_k": 8})


def _control_enabled(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().upper() in {"1", "TRUE", "YES", "ON"}
    return bool(value)


def _sampling_seed(request_id: str, attempt_index: int) -> int:
    digest = hashlib.sha256(f"{request_id}:{attempt_index}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 2_147_483_647
