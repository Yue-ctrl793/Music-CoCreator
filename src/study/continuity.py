"""Model-independent continuity scoring and a conservative seed variation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import random
from typing import Any, Iterable, Sequence

from .models import MusicalMaterial, NoteEvent


@dataclass(frozen=True)
class ContinuityWeights:
    """Auditable weights used to rank model continuations."""

    motif_similarity: float = 0.25
    rhythm_similarity: float = 0.20
    pitch_class_similarity: float = 0.15
    boundary_smoothness: float = 0.15
    register_similarity: float = 0.10
    density_similarity: float = 0.10
    repetition_sanity: float = 0.05

    def as_dict(self) -> dict[str, float]:
        return {
            "motif_similarity": self.motif_similarity,
            "rhythm_similarity": self.rhythm_similarity,
            "pitch_class_similarity": self.pitch_class_similarity,
            "boundary_smoothness": self.boundary_smoothness,
            "register_similarity": self.register_similarity,
            "density_similarity": self.density_similarity,
            "repetition_sanity": self.repetition_sanity,
        }


DEFAULT_CONTINUITY_WEIGHTS = ContinuityWeights()


def notes_in_window(
    materials: Iterable[MusicalMaterial],
    *,
    start_bar: int,
    bar_count: int,
    steps_per_bar: int,
) -> tuple[NoteEvent, ...]:
    start_step = start_bar * steps_per_bar
    end_step = (start_bar + bar_count) * steps_per_bar
    return tuple(
        sorted(
            (
                note
                for material in materials
                for note in material.notes
                if start_step <= note.onset_step < end_step
            ),
            key=lambda note: (note.onset_step, note.pitch),
        )
    )


def score_continuation(
    reference_notes: Sequence[NoteEvent],
    continuation: MusicalMaterial,
    *,
    steps_per_bar: int,
    segment_bars: int = 4,
    reference_bars: int | None = None,
    weights: ContinuityWeights = DEFAULT_CONTINUITY_WEIGHTS,
) -> dict[str, object]:
    """Score each four-bar transition and average its musical continuity."""
    if not reference_notes:
        raise ValueError("Continuity scoring requires reference notes")

    segment_steps = segment_bars * steps_per_bar
    root_reference_bars = reference_bars or segment_bars
    root_reference = tuple(sorted(reference_notes, key=lambda note: note.onset_step))
    immediate_reference = root_reference
    segment_rows: list[dict[str, float | int]] = []

    for segment_index in range(math.ceil(continuation.bar_count / segment_bars)):
        start_step = (continuation.start_bar * steps_per_bar) + segment_index * segment_steps
        end_step = min(
            start_step + segment_steps,
            (continuation.start_bar + continuation.bar_count) * steps_per_bar,
        )
        segment_notes = tuple(
            note for note in continuation.notes if start_step <= note.onset_step < end_step
        )
        if not segment_notes:
            segment_rows.append(
                {
                    "segment_index": segment_index,
                    **{name: 0.0 for name in weights.as_dict()},
                    "overall": 0.0,
                }
            )
            continue

        components = _score_pair(
            immediate_reference,
            segment_notes,
            steps_per_bar=steps_per_bar,
            reference_bars=(
                root_reference_bars if segment_index == 0 else segment_bars
            ),
            continuation_bars=min(segment_bars, continuation.bar_count - segment_index * segment_bars),
        )
        if segment_index > 0:
            root_components = _score_pair(
                root_reference,
                segment_notes,
                steps_per_bar=steps_per_bar,
                reference_bars=root_reference_bars,
                continuation_bars=min(
                    segment_bars,
                    continuation.bar_count - segment_index * segment_bars,
                ),
            )
            # Keep the chain locally coherent while still rewarding recall of
            # the participant's original motif in later generated phrases.
            components["motif_similarity"] = (
                0.70 * components["motif_similarity"]
                + 0.30 * root_components["motif_similarity"]
            )
            components["rhythm_similarity"] = (
                0.80 * components["rhythm_similarity"]
                + 0.20 * root_components["rhythm_similarity"]
            )

        overall = sum(
            components[name] * weight for name, weight in weights.as_dict().items()
        )
        segment_rows.append(
            {
                "segment_index": segment_index,
                **{name: round(value, 6) for name, value in components.items()},
                "overall": round(overall, 6),
            }
        )
        immediate_reference = segment_notes

    averaged = {
        name: sum(float(row[name]) for row in segment_rows) / len(segment_rows)
        for name in weights.as_dict()
    }
    overall = sum(averaged[name] * weight for name, weight in weights.as_dict().items())
    return {
        "overall": round(overall, 6),
        "components": {name: round(value, 6) for name, value in averaged.items()},
        "weights": weights.as_dict(),
        "segments": segment_rows,
    }


def build_faithful_variation(
    reference_notes: Sequence[NoteEvent],
    *,
    material_id: str,
    target_start_bar: int,
    target_bar_count: int,
    steps_per_bar: int,
    segment_bars: int,
    reference_bars: int | None = None,
    creativity: str,
    random_seed: int,
) -> tuple[MusicalMaterial, dict[str, object]]:
    """Copy the seed's form and make sparse, scale-aware pitch changes."""
    if not reference_notes:
        raise ValueError("A faithful variation requires reference notes")
    source_bars = reference_bars or segment_bars
    if source_bars <= 0:
        raise ValueError("reference_bars must be positive")

    level = creativity.upper().strip()
    variation_rate = {"LOW": 0.10, "MED": 0.20, "MEDIUM": 0.20, "HIGH": 0.30}.get(
        level,
        0.20,
    )
    rng = random.Random(random_seed)
    root_pc, mode, scale_pitch_classes = _infer_scale(reference_notes)
    original_pitches = [note.pitch for note in reference_notes]
    pitch_floor = max(0, min(original_pitches) - 3)
    pitch_ceiling = min(127, max(original_pitches) + 3)
    source_steps = source_bars * steps_per_bar
    current_reference = tuple(sorted(reference_notes, key=lambda note: note.onset_step))
    current_reference_start = (target_start_bar - source_bars) * steps_per_bar
    output_notes: list[NoteEvent] = []
    changed_total = 0

    chunk_count = math.ceil(target_bar_count / source_bars)
    for segment_index in range(chunk_count):
        segment_start = target_start_bar * steps_per_bar + segment_index * source_steps
        remaining_steps = (
            (target_start_bar + target_bar_count) * steps_per_bar - segment_start
        )
        chunk_steps = min(source_steps, remaining_steps)
        local_notes = [
            (
                note.onset_step - current_reference_start,
                note.duration_steps,
                note.pitch,
                note.velocity,
            )
            for note in current_reference
            if current_reference_start
            <= note.onset_step
            < current_reference_start + chunk_steps
        ]
        local_notes.sort(key=lambda item: (item[0], item[2]))
        if not local_notes:
            raise ValueError("The immediate reference phrase contains no notes")

        eligible = list(range(1, max(1, len(local_notes) - 1)))
        mutation_count = min(
            len(eligible),
            max(1 if len(local_notes) >= 4 else 0, round(len(local_notes) * variation_rate)),
        )
        mutation_indices = set(rng.sample(eligible, mutation_count)) if mutation_count else set()
        segment_output: list[NoteEvent] = []

        for note_index, (local_onset, duration, pitch, velocity) in enumerate(local_notes):
            varied_pitch = pitch
            if note_index in mutation_indices:
                varied_pitch = _neighboring_scale_pitch(
                    pitch,
                    scale_pitch_classes,
                    pitch_floor,
                    pitch_ceiling,
                    rng,
                )
            if segment_index == chunk_count - 1 and note_index == len(local_notes) - 1:
                varied_pitch = _nearest_cadence_pitch(
                    pitch,
                    root_pc,
                    pitch_floor,
                    pitch_ceiling,
                )
            if varied_pitch != pitch:
                changed_total += 1

            absolute_onset = segment_start + local_onset
            segment_end = segment_start + chunk_steps
            segment_output.append(
                NoteEvent(
                    note_id=f"{material_id}:segment:{segment_index}:note:{note_index}",
                    onset_step=absolute_onset,
                    duration_steps=max(1, min(duration, segment_end - absolute_onset)),
                    pitch=varied_pitch,
                    velocity=velocity,
                    origin="rule:faithful-variation-v1",
                )
            )

        output_notes.extend(segment_output)
        current_reference = tuple(segment_output)
        current_reference_start = segment_start

    material = MusicalMaterial(
        material_id=material_id,
        start_bar=target_start_bar,
        bar_count=target_bar_count,
        notes=tuple(output_notes),
    )
    metadata = {
        "generator": "faithful_seed_variation_v1",
        "model_involvement": False,
        "variation_rate": variation_rate,
        "changed_pitch_count": changed_total,
        "rhythm_and_duration_retention": 1.0,
        "inferred_scale": {"root_pitch_class": root_pc, "mode": mode},
        "reference_bars": source_bars,
        "strategy": "repeat_seed_form_with_sparse_scale_aware_pitch_changes",
    }
    return material, metadata


def _score_pair(
    reference: Sequence[NoteEvent],
    continuation: Sequence[NoteEvent],
    *,
    steps_per_bar: int,
    reference_bars: int,
    continuation_bars: int,
) -> dict[str, float]:
    ref = tuple(sorted(reference, key=lambda note: (note.onset_step, note.pitch)))
    cont = tuple(sorted(continuation, key=lambda note: (note.onset_step, note.pitch)))
    if not ref or not cont:
        return {
            "motif_similarity": 0.0,
            "rhythm_similarity": 0.0,
            "pitch_class_similarity": 0.0,
            "boundary_smoothness": 0.0,
            "register_similarity": 0.0,
            "density_similarity": 0.0,
            "repetition_sanity": 0.0,
        }

    ref_intervals = _pitch_intervals(ref)
    cont_intervals = _pitch_intervals(cont)
    motif_similarity = _motif_similarity(ref, cont)

    phrase_onset_overlap = _counter_overlap(
        Counter(note.onset_step % (steps_per_bar * reference_bars) for note in ref),
        Counter(note.onset_step % (steps_per_bar * continuation_bars) for note in cont),
    )
    within_bar_onset_overlap = _counter_overlap(
        Counter(note.onset_step % steps_per_bar for note in ref),
        Counter(note.onset_step % steps_per_bar for note in cont),
    )
    duration_overlap = _counter_overlap(
        Counter(min(note.duration_steps, steps_per_bar * 2) for note in ref),
        Counter(min(note.duration_steps, steps_per_bar * 2) for note in cont),
    )
    rhythm_similarity = (
        0.55 * phrase_onset_overlap
        + 0.25 * within_bar_onset_overlap
        + 0.20 * duration_overlap
    )

    pitch_class_similarity = _counter_overlap(
        Counter(note.pitch % 12 for note in ref),
        Counter(note.pitch % 12 for note in cont),
    )
    boundary_interval = abs(cont[0].pitch - ref[-1].pitch)
    if boundary_interval <= 2:
        boundary_smoothness = 1.0
    elif boundary_interval <= 5:
        boundary_smoothness = 0.85
    elif boundary_interval <= 7:
        boundary_smoothness = 0.65
    elif boundary_interval <= 12:
        boundary_smoothness = 0.25
    else:
        boundary_smoothness = 0.0

    register_difference = abs(
        sum(note.pitch for note in ref) / len(ref)
        - sum(note.pitch for note in cont) / len(cont)
    )
    register_similarity = max(0.0, 1.0 - register_difference / 12.0)
    ref_density = len(ref) / max(1, reference_bars)
    cont_density = len(cont) / max(1, continuation_bars)
    density_similarity = min(ref_density, cont_density) / max(ref_density, cont_density)

    ref_repeat = _consecutive_repeat_ratio(ref)
    cont_repeat = _consecutive_repeat_ratio(cont)
    repeat_score = max(0.0, 1.0 - max(0.0, cont_repeat - ref_repeat - 0.10) / 0.50)
    leap_score = (
        sum(abs(value) <= 7 for value in cont_intervals) / len(cont_intervals)
        if cont_intervals
        else 1.0
    )

    return {
        "motif_similarity": motif_similarity,
        "rhythm_similarity": rhythm_similarity,
        "pitch_class_similarity": pitch_class_similarity,
        "boundary_smoothness": boundary_smoothness,
        "register_similarity": register_similarity,
        "density_similarity": density_similarity,
        "repetition_sanity": 0.65 * repeat_score + 0.35 * leap_score,
    }


def _pitch_intervals(notes: Sequence[NoteEvent]) -> list[int]:
    pitches = [note.pitch for note in notes]
    return [max(-12, min(12, right - left)) for left, right in zip(pitches, pitches[1:])]


def _motif_similarity(
    reference: Sequence[NoteEvent],
    continuation: Sequence[NoteEvent],
) -> float:
    """Compare ordered, transposition-invariant pitch-and-rhythm motifs."""

    ref_intervals = _pitch_intervals(reference)
    cont_intervals = _pitch_intervals(continuation)
    interval_vocabulary = _counter_overlap(
        Counter(ref_intervals),
        Counter(cont_intervals),
    )
    ordered_intervals = _multi_ngram_overlap(
        ref_intervals,
        cont_intervals,
        sizes=(2, 3),
    )
    ordered_contour = _multi_ngram_overlap(
        [_sign(value) for value in ref_intervals],
        [_sign(value) for value in cont_intervals],
        sizes=(2, 3),
    )
    interval_rhythm = _multi_ngram_overlap(
        _transition_motif_tokens(reference),
        _transition_motif_tokens(continuation),
        sizes=(1, 2),
    )
    return (
        0.20 * interval_vocabulary
        + 0.35 * ordered_intervals
        + 0.20 * ordered_contour
        + 0.25 * interval_rhythm
    )


def _transition_motif_tokens(notes: Sequence[NoteEvent]) -> list[tuple[int, int, int]]:
    ordered = sorted(notes, key=lambda note: (note.onset_step, note.pitch))
    return [
        (
            max(-12, min(12, right.pitch - left.pitch)),
            min(16, right.onset_step - left.onset_step),
            min(16, left.duration_steps),
        )
        for left, right in zip(ordered, ordered[1:])
    ]


def _multi_ngram_overlap(
    left: Sequence[Any],
    right: Sequence[Any],
    *,
    sizes: tuple[int, ...],
) -> float:
    scores = [
        _counter_overlap(Counter(_ngrams(left, size)), Counter(_ngrams(right, size)))
        for size in sizes
    ]
    return sum(scores) / len(scores) if scores else 0.0


def _ngrams(values: Sequence[Any], size: int) -> list[tuple[Any, ...]]:
    if len(values) < size:
        return [tuple(values)] if values else []
    return [tuple(values[index : index + size]) for index in range(len(values) - size + 1)]


def _counter_overlap(left: Counter, right: Counter) -> float:
    left_total = sum(left.values())
    right_total = sum(right.values())
    if left_total == 0 and right_total == 0:
        return 1.0
    if left_total == 0 or right_total == 0:
        return 0.0
    shared = sum(min(left[key], right[key]) for key in left.keys() | right.keys())
    return shared / max(left_total, right_total)


def _sign(value: int) -> int:
    return 0 if value == 0 else (1 if value > 0 else -1)


def _consecutive_repeat_ratio(notes: Sequence[NoteEvent]) -> float:
    if len(notes) < 2:
        return 0.0
    repeats = sum(left.pitch == right.pitch for left, right in zip(notes, notes[1:]))
    return repeats / (len(notes) - 1)


def _infer_scale(notes: Sequence[NoteEvent]) -> tuple[int, str, set[int]]:
    histogram = Counter(note.pitch % 12 for note in notes)
    major = {0, 2, 4, 5, 7, 9, 11}
    minor = {0, 2, 3, 5, 7, 8, 10}
    best: tuple[float, int, str, set[int]] | None = None
    for root in range(12):
        for mode, intervals in (("major", major), ("minor", minor)):
            pitch_classes = {(root + interval) % 12 for interval in intervals}
            score = sum(count for pc, count in histogram.items() if pc in pitch_classes)
            score += 0.35 * histogram[root]
            candidate = (score, root, mode, pitch_classes)
            if best is None or candidate[:3] > best[:3]:
                best = candidate
    assert best is not None
    return best[1], best[2], best[3]


def _neighboring_scale_pitch(
    pitch: int,
    scale_pitch_classes: set[int],
    pitch_floor: int,
    pitch_ceiling: int,
    rng: random.Random,
) -> int:
    scale_pitches = [
        value
        for value in range(pitch_floor, pitch_ceiling + 1)
        if value % 12 in scale_pitch_classes
    ]
    if not scale_pitches:
        return pitch
    nearest_index = min(range(len(scale_pitches)), key=lambda index: abs(scale_pitches[index] - pitch))
    direction = rng.choice((-1, 1))
    distance = rng.choice((1, 1, 1, 2))
    target_index = max(0, min(len(scale_pitches) - 1, nearest_index + direction * distance))
    result = scale_pitches[target_index]
    if result == pitch and len(scale_pitches) > 1:
        target_index = max(0, min(len(scale_pitches) - 1, nearest_index - direction))
        result = scale_pitches[target_index]
    return result


def _nearest_cadence_pitch(
    pitch: int,
    root_pc: int,
    pitch_floor: int,
    pitch_ceiling: int,
) -> int:
    cadence_pcs = {root_pc, (root_pc + 7) % 12}
    options = [
        value
        for value in range(pitch_floor, pitch_ceiling + 1)
        if value % 12 in cadence_pcs and abs(value - pitch) <= 7
    ]
    return min(options, key=lambda value: (abs(value - pitch), value % 12 != root_pc)) if options else pitch
