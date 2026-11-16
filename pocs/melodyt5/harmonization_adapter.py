"""Experimental adapter for MelodyT5's named harmonization task."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import secrets
from typing import Any

from pocs.melodyt5.abc_codec import build_harmonization_prompt
from pocs.melodyt5.engine import MelodyT5Engine, MelodyT5PocError
from pocs.melodyt5.harmonizer import (
    ChordEvent,
    HarmonyCandidate,
    harmony_candidate_from_symbols,
)
from src.study.models import MusicalMaterial


class MelodyT5HarmonizationError(RuntimeError):
    """Raised when the experimental model cannot return enough valid harmonies."""


@dataclass(frozen=True)
class MelodyT5HarmonizationSettings:
    pool_multiplier: int = 2
    max_attempt_multiplier: int = 3
    top_p: float = 0.8
    top_k: int = 8
    temperature: float = 1.6


class MelodyT5HarmonizationAdapter:
    """Sample harmonized ABC, reduce it to the UI grid, and rule-rerank it."""

    def __init__(
        self,
        settings: MelodyT5HarmonizationSettings | None = None,
        *,
        runtime: MelodyT5Engine | Any | None = None,
    ) -> None:
        self.settings = settings or MelodyT5HarmonizationSettings()
        self._runtime = runtime

    def generate(
        self,
        melody: MusicalMaterial,
        *,
        key: str,
        chords_per_bar: int = 2,
        candidate_count: int = 3,
        harmony_color: str = "ADVENTUROUS",
        closing: bool = False,
        locked_chords: tuple[ChordEvent, ...] = (),
    ) -> tuple[HarmonyCandidate, ...]:
        if not melody.notes:
            raise MelodyT5HarmonizationError("Add melody notes before harmonizing")
        if chords_per_bar not in {1, 2}:
            raise MelodyT5HarmonizationError("Harmonic rhythm must be one or two chords per bar")
        locked_end = max(
            (chord.start_step + chord.duration_steps for chord in locked_chords),
            default=0,
        )
        if locked_end > melody.bar_count * 16:
            raise MelodyT5HarmonizationError("Saved harmony is longer than the melody")

        runtime = self._runtime or MelodyT5Engine()
        prompt = build_harmonization_prompt(melody, key=key)
        desired_pool = max(candidate_count, candidate_count * self.settings.pool_multiplier)
        max_attempts = max(desired_pool, candidate_count * self.settings.max_attempt_multiplier)
        pool: list[HarmonyCandidate] = []
        seen: set[tuple[str, ...]] = set()
        failures: list[str] = []
        duplicate_count = 0
        batch_nonce = secrets.token_hex(8)

        for attempt in range(max_attempts):
            if len(pool) >= desired_pool:
                break
            try:
                abc = runtime.generate(
                    prompt,
                    task="harmonization",
                    target_bars=melody.bar_count,
                    seed=_sampling_seed(melody, key, attempt, batch_nonce=batch_nonce),
                    top_p=self.settings.top_p,
                    top_k=self.settings.top_k,
                    temperature=self.settings.temperature,
                )
                symbols = extract_slot_chords(
                    abc,
                    bar_count=melody.bar_count,
                    chords_per_bar=chords_per_bar,
                )
                slot_duration = 16 // chords_per_bar
                prefix_slots = locked_end // slot_duration
                new_symbols = symbols[prefix_slots:]
                signature = (
                    tuple(chord.symbol for chord in locked_chords) + new_symbols
                )
                if signature in seen:
                    duplicate_count += 1
                    continue
                seen.add(signature)
                pool.append(
                    harmony_candidate_from_symbols(
                        melody,
                        new_symbols,
                        key=key,
                        chords_per_bar=chords_per_bar,
                        candidate_id=f"melodyt5-harmony-{attempt + 1}",
                        harmony_color=harmony_color,
                        closing=closing,
                        source="melodyt5",
                        locked_chords=locked_chords,
                    )
                )
            except (MelodyT5PocError, ValueError) as exc:
                failures.append(f"attempt {attempt + 1}: {exc}")

        if len(pool) < candidate_count:
            sampled_count = len(pool) + duplicate_count + len(failures)
            reasons = []
            if failures:
                no_chords = sum("did not contain chord symbols" in item for item in failures)
                if no_chords:
                    reasons.append(f"{no_chords} contained no chord labels")
                other_invalid = len(failures) - no_chords
                if other_invalid:
                    reasons.append(f"{other_invalid} could not be parsed")
            if duplicate_count:
                reasons.append(f"{duplicate_count} duplicated another result")
            detail = "; ".join(reasons) or "the remaining samples were unusable"
            raise MelodyT5HarmonizationError(
                f"MelodyT5 produced {len(pool)} usable progression(s) from {sampled_count} "
                f"samples; {detail}. Try again for a new sample batch, or switch to "
                "Rule-based for guaranteed results."
            )

        ordered = sorted(pool, key=lambda candidate: candidate.overall, reverse=True)
        return tuple(
            replace(candidate, candidate_id=f"melodyt5-harmony-{rank}")
            for rank, candidate in enumerate(ordered[:candidate_count], start=1)
        )


def extract_slot_chords(
    abc_text: str,
    *,
    bar_count: int,
    chords_per_bar: int,
) -> tuple[str, ...]:
    """Reduce free harmonic rhythm in harmonized ABC to one or two UI slots per bar."""

    try:
        from music21 import converter, harmony

        score = converter.parseData(abc_text, format="abc")
        annotations = sorted(
            (
                (round(float(item.getOffsetInHierarchy(score)) * 4), item.figure)
                for item in score.recurse()
                if isinstance(item, harmony.ChordSymbol)
            ),
            key=lambda item: item[0],
        )
    except Exception as exc:
        raise ValueError(f"MelodyT5 harmonization ABC could not be parsed: {exc}") from exc
    if not annotations:
        raise ValueError("MelodyT5 output did not contain chord symbols")

    total_steps = bar_count * 16
    slot_duration = 16 // chords_per_bar
    segments = [
        (start, annotations[index + 1][0] if index + 1 < len(annotations) else total_steps, symbol)
        for index, (start, symbol) in enumerate(annotations)
        if start < total_steps
    ]
    symbols: list[str] = []
    for slot_start in range(0, total_steps, slot_duration):
        slot_end = slot_start + slot_duration
        coverage: dict[str, int] = {}
        for start, end, symbol in segments:
            overlap = max(0, min(slot_end, end) - max(slot_start, start))
            if overlap:
                coverage[symbol] = coverage.get(symbol, 0) + overlap
        if coverage:
            symbols.append(max(coverage, key=lambda symbol: (coverage[symbol], -list(coverage).index(symbol))))
            continue
        previous = [symbol for start, _, symbol in segments if start <= slot_start]
        following = [symbol for start, _, symbol in segments if start < slot_end]
        if previous:
            symbols.append(previous[-1])
        elif following:
            symbols.append(following[0])
        else:
            raise ValueError("MelodyT5 left a harmony slot empty")
    return tuple(symbols)


def _sampling_seed(
    melody: MusicalMaterial,
    key: str,
    attempt: int,
    *,
    batch_nonce: str = "",
) -> int:
    signature = ";".join(
        f"{note.onset_step}:{note.duration_steps}:{note.pitch}" for note in melody.notes
    )
    digest = sha256(
        f"{key}|{signature}|{batch_nonce}|{attempt}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
