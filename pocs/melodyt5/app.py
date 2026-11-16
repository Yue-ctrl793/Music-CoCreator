"""Research Listening Lab for melody continuation and melody-to-chord."""

from __future__ import annotations

from dataclasses import asdict, replace
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pocs.melodyt5.adapter import (  # noqa: E402
    MelodyT5AdapterError,
    MelodyT5ContinuationAdapter,
)
from pocs.melodyt5.engine import MelodyT5Engine  # noqa: E402
from pocs.melodyt5.harmonization_adapter import (  # noqa: E402
    MelodyT5HarmonizationAdapter,
    MelodyT5HarmonizationError,
)
from pocs.melodyt5.harmonizer import (  # noqa: E402
    HarmonyCandidate,
    chord_editor_options,
    chord_lane_svg,
    harmonize_melody,
    replace_harmony_chords,
    rescore_harmony_candidate,
)
from pocs.melodyt5.learning import explain_chord, explain_progression  # noqa: E402
from pocs.melodyt5.llm_learning import (  # noqa: E402
    KimiLearningExplainer,
    LearningLLMError,
    build_learning_facts,
)
from pocs.melodyt5.midi_seed import parse_midi_seed_tracks  # noqa: E402
from src.study import (  # noqa: E402
    MusicalMaterial,
    StudyGenerationService,
    StudyStateMachine,
    WorkflowState,
    load_study_protocol,
)
from src.study.media import (  # noqa: E402
    piano_roll_svg,
    render_midi_bytes,
    render_multitrack_midi_bytes,
    render_wav_bytes,
)
from src.study.chord_editor_component import chord_progression_editor  # noqa: E402
from src.study.piano_roll_component import piano_roll_editor  # noqa: E402
from src.study.seed_editor import (  # noqa: E402
    KEY_OPTIONS,
    cells_to_material,
    editor_notes_to_material,
    material_to_editor_notes,
    parse_number_notation,
)


PROTOCOL_PATH = PROJECT_ROOT / "configs/study_protocol_v0_1.json"
MODEL_ID = "melodyt5-zero-shot-continuation-v1"
STUDY_TARGET_BARS = 6
WORKFLOW_CONDITIONS = {
    "One-shot": "full_draft_first",
    "Step-by-step": "phrase_interleaved",
}
LEVELS = ("LOW", "MED", "HIGH")
LEVEL_LABELS = {"LOW": "Low", "MED": "Medium", "HIGH": "High"}
# Keep the optional Kimi prose layer available in code and terminal scripts,
# but do not expose network-dependent controls in the product UI for now.
KIMI_UI_ENABLED = False
METRIC_LABELS = {
    "motif_similarity": "Motif continuity",
    "rhythm_similarity": "Rhythm",
    "pitch_class_similarity": "Pitch class",
    "boundary_smoothness": "Boundary",
    "register_similarity": "Register",
    "repetition_sanity": "Repetition",
    "key_adherence": "Key fit",
}


st.set_page_config(page_title="Music Co-Creation Lab", page_icon="🎹", layout="wide")
st.markdown(
    """
    <style>
      :root {
        --lab-paper: #f2ebdd;
        --lab-paper-deep: #e7ddca;
        --lab-ink: #171b1e;
        --lab-green: #30483f;
        --lab-green-soft: #527568;
        --lab-rule: #a99f8d;
        --lab-orange: #d85b3f;
        --lab-focus: #f3a276;
      }
      html { color-scheme: light; }
      body, [data-testid="stAppViewContainer"] {
        color: var(--lab-ink);
        background-color: var(--lab-paper);
      }
      [data-testid="stHeader"] { background: rgba(242,235,221,.92); }
      .block-container { max-width: 1440px; padding: 1.35rem 1.55rem 4rem; }
      section[data-testid="stSidebar"] {
        width: 280px !important;
        background: var(--lab-green);
        border-right: 1px solid #172720;
      }
      section[data-testid="stSidebar"] > div { width: 280px !important; }
      section[data-testid="stSidebar"] * { color: #f7f0e2; }
      section[data-testid="stSidebar"] label,
      section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #e1d8c6 !important; }
      section[data-testid="stSidebar"] [data-baseweb="select"] > div,
      section[data-testid="stSidebar"] [data-baseweb="input"] > div {
        background: #f2ebdd;
        border: 1px solid #9f947f;
        border-radius: 3px;
      }
      section[data-testid="stSidebar"] [data-baseweb="select"] *,
      section[data-testid="stSidebar"] [data-baseweb="input"] * { color: #171b1e !important; }
      section[data-testid="stSidebar"] [data-testid="stBaseButton-segmented_control"] {
        background: #f2ebdd;
        border-color: #9f947f;
      }
      section[data-testid="stSidebar"] [data-testid="stBaseButton-segmented_control"] * {
        color: #263b33 !important;
      }
      section[data-testid="stSidebar"] [data-testid="stBaseButton-segmented_controlActive"] {
        background: var(--lab-orange);
        border-color: #91351f;
      }
      section[data-testid="stSidebar"] [data-testid="stBaseButton-segmented_controlActive"] * {
        color: #fff8ed !important;
      }
      section[data-testid="stSidebar"] [role="radiogroup"] {
        border-top: 1px solid rgba(242,235,221,.32);
        border-bottom: 1px solid rgba(242,235,221,.32);
        padding: .55rem 0 .7rem;
        margin-bottom: .45rem;
      }
      .lab-name {
        margin: -.25rem 0 1.35rem;
        padding: 1rem .2rem 1.05rem;
        border-bottom: 1px solid rgba(242,235,221,.42);
        font-family: "Avenir Next Condensed", "Arial Narrow", sans-serif;
        font-size: 1.55rem;
        font-weight: 750;
        line-height: 1.02;
        letter-spacing: .015em;
        text-transform: uppercase;
      }
      h1, h2, h3 {
        color: var(--lab-ink) !important;
        font-family: "Avenir Next", ui-sans-serif, system-ui, sans-serif !important;
        letter-spacing: -.025em;
      }
      h2 { margin-top: 1.8rem !important; }
      [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(247,241,229,.93);
        border: 1px solid var(--lab-rule) !important;
        border-radius: 4px !important;
        box-shadow: 0 8px 22px rgba(42,49,45,.10);
      }
      .seed-heading, .candidate-heading {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 1rem;
        margin: 0 0 .55rem;
        font-family: "Avenir Next", ui-sans-serif, system-ui, sans-serif;
        color: var(--lab-ink);
      }
      .seed-heading strong, .candidate-heading strong { font-size: 1.15rem; }
      .candidate-score {
        color: var(--lab-green-soft);
        font-variant-numeric: tabular-nums;
        font-weight: 750;
      }
      .metric-table { width: 100%; border-collapse: collapse; margin: .4rem 0 .75rem; }
      .metric-table th, .metric-table td {
        border-bottom: 1px solid #cec3b1;
        padding: .42rem .2rem;
        text-align: left;
        font-size: .86rem;
      }
      .metric-table th { color: #40564d; font-weight: 650; }
      .metric-table td { font-variant-numeric: tabular-nums; }
      .lesson-overview {
        margin: .15rem 0 .8rem;
        padding: .2rem 0 .8rem;
        border-bottom: 1px solid #cec3b1;
        color: #33433d;
        line-height: 1.55;
      }
      .lesson-overview strong { color: var(--lab-ink); }
      .lesson-progression {
        margin: .15rem 0 .35rem;
        color: var(--lab-green);
        font-family: "Avenir Next", ui-sans-serif, system-ui, sans-serif;
        font-size: 1.08rem;
        font-weight: 750;
        letter-spacing: .01em;
      }
      .lesson-chord-heading {
        display: flex;
        align-items: baseline;
        gap: .65rem;
        margin: 1rem 0 .3rem;
        color: var(--lab-ink);
      }
      .lesson-chord-heading strong { font-size: 1.08rem; }
      .lesson-chord-heading span { color: #40564d; font-weight: 650; }
      .lesson-facts {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 1px;
        margin: .45rem 0 .85rem;
        background: #b7ac99;
        border: 1px solid #b7ac99;
      }
      .lesson-fact { padding: .62rem .7rem; background: #f2ebdd; }
      .lesson-fact small {
        display: block;
        margin-bottom: .15rem;
        color: #52635d;
        font-size: .72rem;
        font-weight: 750;
        letter-spacing: .055em;
        text-transform: uppercase;
      }
      .lesson-copy { color: #283a33; line-height: 1.55; }
      .lesson-copy p { margin: .5rem 0; }
      .lesson-copy strong { color: var(--lab-ink); }
      .lane-label {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 1rem;
        color: #40564d;
        font-size: .82rem;
        font-weight: 700;
        letter-spacing: .055em;
        margin: .65rem 0 .15rem;
        text-transform: uppercase;
      }
      .import-note { color: #4d5c56; font-size: .86rem; max-width: 72ch; }
      .workflow-status {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 1rem;
        margin: 1.3rem 0 .75rem;
        padding: .7rem 0;
        border-top: 1px solid var(--lab-rule);
        border-bottom: 1px solid var(--lab-rule);
        color: #40564d;
        font-size: .92rem;
      }
      .workflow-status strong { color: var(--lab-ink); }
      .workflow-status span { font-variant-numeric: tabular-nums; }
      .stButton > button[kind="primary"],
      .stDownloadButton > button[kind="primary"] {
        background: var(--lab-orange);
        border: 1px solid #91351f;
        border-radius: 3px;
        color: #fff8ed;
        font-weight: 750;
      }
      .stButton > button:not([kind="primary"]),
      .stDownloadButton > button:not([kind="primary"]) {
        background: #f4ecdd;
        border: 1px solid #617268;
        border-radius: 3px;
        color: #263b33;
      }
      section[data-testid="stSidebar"] .stButton > button:not([kind="primary"]) *,
      section[data-testid="stSidebar"] .stDownloadButton > button:not([kind="primary"]) * {
        color: #263b33 !important;
      }
      .stButton > button:focus-visible,
      .stDownloadButton > button:focus-visible,
      input:focus-visible, textarea:focus-visible {
        outline: 3px solid var(--lab-focus) !important;
        outline-offset: 2px !important;
      }
      ::selection { background: #d85b3f; color: #fff8ed; }
      [data-testid="stAudio"] { margin-top: .35rem; }
      [data-testid="stExpander"] {
        border: 1px solid #b7ac99;
        border-radius: 3px;
        background: #eee5d5;
      }
      [data-testid="stAlert"] { border-radius: 3px; }
      @media (max-width: 900px) {
        .block-container { padding: 1rem .85rem 3rem; }
        section[data-testid="stSidebar"] { width: 250px !important; }
        section[data-testid="stSidebar"] > div { width: 250px !important; }
        .lesson-facts { grid-template-columns: 1fr; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def melodyt5_engine() -> MelodyT5Engine:
    return MelodyT5Engine()


@st.cache_resource(show_spinner=False)
def model_adapter() -> MelodyT5ContinuationAdapter:
    return MelodyT5ContinuationAdapter(runtime=melodyt5_engine())


@st.cache_resource(show_spinner=False)
def harmony_model_adapter() -> MelodyT5HarmonizationAdapter:
    return MelodyT5HarmonizationAdapter(runtime=melodyt5_engine())


@st.cache_data(show_spinner=False)
def cached_wav(materials: tuple[MusicalMaterial, ...], bpm: int) -> bytes:
    return render_wav_bytes(materials, steps_per_beat=4, bpm=bpm)


@st.cache_data(show_spinner=False)
def cached_midi(materials: tuple[MusicalMaterial, ...], bpm: int) -> bytes:
    return render_midi_bytes(materials, steps_per_beat=4, bpm=bpm)


@st.cache_data(show_spinner=False)
def cached_layered_midi(
    melody_materials: tuple[MusicalMaterial, ...],
    harmony_material: MusicalMaterial,
    bpm: int,
) -> bytes:
    return render_multitrack_midi_bytes(
        (("Melody", melody_materials), ("Chords", (harmony_material,))),
        steps_per_beat=4,
        bpm=bpm,
    )


def clear_workflow() -> None:
    for key in ("melodyt5_machine", "melodyt5_signature", "melodyt5_error"):
        st.session_state.pop(key, None)
    clear_selected_editor()


def clear_harmony() -> None:
    """Clear temporary harmony search state without discarding the composition."""

    for key in (
        "melodyt5_harmony_candidates",
        "melodyt5_harmony_signature",
        "melodyt5_selected_harmony",
        "melodyt5_selected_harmony_symbols",
        "melodyt5_harmony_error",
    ):
        st.session_state.pop(key, None)
    clear_selected_editor()


def clear_committed_harmony() -> None:
    st.session_state.pop("melodyt5_committed_harmony", None)


def committed_harmony_context() -> dict[str, object] | None:
    value = st.session_state.get("melodyt5_committed_harmony")
    return value if isinstance(value, dict) else None


def committed_harmony() -> HarmonyCandidate | None:
    context = committed_harmony_context()
    candidate = context.get("candidate") if context else None
    return candidate if isinstance(candidate, HarmonyCandidate) else None


def remember_harmony(
    candidate: HarmonyCandidate,
    *,
    bar_count: int,
    key: str,
    chords_per_bar: int,
) -> None:
    st.session_state.melodyt5_committed_harmony = {
        "candidate": candidate,
        "bar_count": bar_count,
        "key": key,
        "chords_per_bar": chords_per_bar,
        "harmony_color": candidate.harmony_color,
        "closing": candidate.closing,
    }


def compatible_harmony_prefix(
    *,
    bar_count: int,
    key: str,
    chords_per_bar: int,
) -> HarmonyCandidate | None:
    context = committed_harmony_context()
    candidate = committed_harmony()
    if not context or candidate is None:
        return None
    covered_steps = max(
        (chord.start_step + chord.duration_steps for chord in candidate.chords),
        default=0,
    )
    compatible = (
        context.get("key") == key
        and covered_steps < bar_count * 16
    )
    return candidate if compatible else None


def key_signature_summary(key_name: str) -> str:
    """Return the compact accidental reminder shown below the key picker."""

    from music21 import key as music21_key

    root, mode = key_name.split()
    tonal_key = music21_key.Key(root, mode)
    fifths = int(tonal_key.sharps)
    if fifths > 0:
        accidentals = ("F#", "C#", "G#", "D#", "A#", "E#", "B#")[:fifths]
        signature = f"{fifths} sharp{'s' if fifths != 1 else ''}: {', '.join(accidentals)}"
    elif fifths < 0:
        accidentals = ("Bb", "Eb", "Ab", "Db", "Gb", "Cb", "Fb")[:abs(fifths)]
        signature = f"{abs(fifths)} flat{'s' if fifths != -1 else ''}: {', '.join(accidentals)}"
    else:
        signature = "No sharps or flats"

    return signature


def clear_selected_editor() -> None:
    for key in (
        "melodyt5_selected_edit_notes",
        "melodyt5_selected_edit_revision",
        "melodyt5_selected_edit_source",
    ):
        st.session_state.pop(key, None)


def start_selected_editor(
    materials: tuple[MusicalMaterial, ...],
    *,
    source: str,
) -> None:
    notes = [
        record
        for material in materials
        for record in material_to_editor_notes(material)
    ]
    st.session_state.melodyt5_selected_edit_notes = notes
    st.session_state.melodyt5_selected_edit_revision = 0
    st.session_state.melodyt5_selected_edit_source = source


def sync_selected_composition(
    machine: StudyStateMachine,
    composition: MusicalMaterial,
) -> None:
    """Keep the accepted study material aligned with post-selection edits."""

    machine.session.seed_material = _composition_region(
        composition,
        material_id=f"{machine.session.session_id}:edited-seed",
        start_bar=0,
        bar_count=machine.protocol.seed_bars,
    )
    machine.session.final_continuation = _composition_region(
        composition,
        material_id=f"{machine.session.session_id}:edited-continuation",
        start_bar=machine.protocol.seed_bars,
        bar_count=machine.protocol.target_bars,
    )


def sync_committed_context(
    machine: StudyStateMachine,
    composition: MusicalMaterial,
) -> None:
    """Apply between-round edits to the exact context used by the next request."""

    expected_bars = (
        machine.protocol.seed_bars
        + machine.session.current_phrase_index * machine.protocol.phrase_bars
    )
    if composition.bar_count != expected_bars:
        raise ValueError("Edited phrase context has an unexpected length")
    machine.session.seed_material = _composition_region(
        composition,
        material_id=f"{machine.session.session_id}:edited-seed",
        start_bar=0,
        bar_count=machine.protocol.seed_bars,
    )
    for phrase_index, candidate_id in enumerate(machine.session.accepted_candidate_ids):
        candidate = machine.session.candidate_history[candidate_id]
        start_bar = machine.protocol.seed_bars + phrase_index * machine.protocol.phrase_bars
        material = _composition_region(
            composition,
            material_id=f"{machine.session.session_id}:phrase:{phrase_index}:edited",
            start_bar=start_bar,
            bar_count=machine.protocol.phrase_bars,
        )
        machine.session.candidate_history[candidate_id] = replace(
            candidate,
            material=material,
        )


def _composition_region(
    composition: MusicalMaterial,
    *,
    material_id: str,
    start_bar: int,
    bar_count: int,
) -> MusicalMaterial:
    start_step = start_bar * 16
    end_step = (start_bar + bar_count) * 16
    notes = []
    for index, note in enumerate(
        sorted(composition.notes, key=lambda item: (item.onset_step, item.pitch))
    ):
        overlap_start = max(start_step, note.onset_step)
        overlap_end = min(end_step, note.onset_step + note.duration_steps)
        if overlap_end <= overlap_start:
            continue
        notes.append(
            replace(
                note,
                note_id=f"{material_id}:note:{index}",
                onset_step=overlap_start,
                duration_steps=overlap_end - overlap_start,
                origin="participant-edit",
            )
        )
    return MusicalMaterial(
        material_id=material_id,
        start_bar=start_bar,
        bar_count=bar_count,
        notes=tuple(notes),
    )


def clear_generated_results() -> None:
    clear_workflow()
    clear_harmony()
    clear_committed_harmony()


def show_manual_seed_length_control() -> None:
    """Let a blank/manual canvas change size without overriding imported material."""

    current = int(st.session_state.get("melodyt5_seed_bar_count", 2))
    if current not in (2, 4, 8):
        current = 2
    if "melodyt5_manual_seed_length" not in st.session_state:
        st.session_state.melodyt5_manual_seed_length = current
    selected = st.selectbox(
        "Seed length",
        (2, 4, 8),
        format_func=lambda value: f"{value} bars",
        key="melodyt5_manual_seed_length",
        help="Sets the length of the melody you write before asking the AI to continue.",
    )
    if selected != st.session_state.get("melodyt5_seed_bar_count", 2):
        st.session_state.melodyt5_seed_bar_count = selected
        st.session_state.melodyt5_seed_source = "manual"
        st.session_state.melodyt5_editor_revision += 1
        clear_generated_results()
        st.rerun()


def start_over() -> None:
    """Reset composition state before Streamlit rebuilds keyed widgets."""

    clear_generated_results()
    st.session_state.pop("melodyt5_chord_seed_notes", None)
    st.session_state.pop("melodyt5_chord_seed_bar_count", None)
    st.session_state.pop("melodyt5_chord_seed_source", None)
    st.session_state.pop("melodyt5_pending_chord_handoff", None)
    st.session_state.pop("melodyt5_pending_continuation_handoff", None)
    st.session_state.melodyt5_seed_bar_count = 2
    st.session_state.melodyt5_seed_source = "manual"
    st.session_state.melodyt5_manual_seed_length = 2
    st.session_state.melodyt5_seed_notes = []
    st.session_state.melodyt5_editor_revision += 1
    st.session_state.melodyt5_number_notation = ""
    st.session_state.pop("melodyt5_notation_error", None)


def create_machine(
    seed: MusicalMaterial,
    target_bars: int,
    controls: dict[str, str],
    condition: str,
) -> StudyStateMachine:
    phrase_bars = 2 if condition == "phrase_interleaved" else target_bars
    protocol = replace(
        load_study_protocol(PROTOCOL_PATH),
        seed_bars=seed.bar_count,
        target_bars=target_bars,
        phrase_bars=phrase_bars,
        shared_controls=tuple(controls),
        max_regeneration_requests_per_task=sys.maxsize,
    )
    protocol.validate()
    machine = StudyStateMachine(
        protocol,
        session_id=f"melodyt5-{uuid4().hex[:10]}",
        condition=condition,
        model_id=MODEL_ID,
        controls=controls,
    )
    machine.load_seed(seed)
    return machine


def run_generation(machine: StudyStateMachine) -> None:
    if machine.session.state is WorkflowState.READY:
        machine.request_generation()
    if machine.session.state is WorkflowState.GENERATING:
        StudyGenerationService(model_adapter()).generate_and_register(machine)


def playback_materials(
    machine: StudyStateMachine,
    candidate_material: MusicalMaterial | None = None,
) -> tuple[MusicalMaterial, ...]:
    materials: list[MusicalMaterial] = []
    if machine.session.seed_material is not None:
        materials.append(machine.session.seed_material)
    if candidate_material is not None:
        materials.extend(
            machine.session.candidate_history[candidate_id].material
            for candidate_id in machine.session.accepted_candidate_ids
        )
        materials.append(candidate_material)
    elif machine.session.final_continuation is not None:
        materials.append(machine.session.final_continuation)
    else:
        materials.extend(
            machine.session.candidate_history[candidate_id].material
            for candidate_id in machine.session.accepted_candidate_ids
        )
    return tuple(materials)


def show_preview(
    materials: tuple[MusicalMaterial, ...],
    bpm: int,
    *,
    harmony: HarmonyCandidate | None = None,
) -> None:
    st.markdown(
        piano_roll_svg(materials, height=235, theme="research_lab"),
        unsafe_allow_html=True,
    )
    bar_count = max(
        (material.start_bar + material.bar_count for material in materials),
        default=1,
    )
    if harmony:
        st.markdown(
            chord_lane_svg(harmony.chords, total_steps=bar_count * 16),
            unsafe_allow_html=True,
        )
    harmony_material = harmony.material(bar_count=bar_count) if harmony else None
    playback = (*materials, harmony_material) if harmony_material else materials
    st.audio(cached_wav(playback, bpm), format="audio/wav")


def show_composition_lanes(
    melody: MusicalMaterial,
    harmony: HarmonyCandidate | None,
    bpm: int,
) -> None:
    harmony_material = harmony.material(bar_count=melody.bar_count) if harmony else None
    materials = (melody, harmony_material) if harmony_material else (melody,)
    st.markdown('<div class="lane-label"><span>Melody</span></div>', unsafe_allow_html=True)
    st.markdown(piano_roll_svg((melody,), height=205, theme="research_lab"), unsafe_allow_html=True)
    st.markdown('<div class="lane-label"><span>Chords</span></div>', unsafe_allow_html=True)
    st.markdown(
        chord_lane_svg(harmony.chords if harmony else (), total_steps=melody.bar_count * 16),
        unsafe_allow_html=True,
    )
    st.audio(cached_wav(materials, bpm), format="audio/wav")


def show_selected_editor(
    *,
    bar_count: int,
    bpm: int,
    harmony: HarmonyCandidate | None = None,
    machine: StudyStateMachine | None = None,
) -> MusicalMaterial:
    st.markdown(
        '<div class="lane-label"><span>Melody</span><span>Editable selection</span></div>',
        unsafe_allow_html=True,
    )
    edited = piano_roll_editor(
        st.session_state.melodyt5_selected_edit_notes,
        key=(
            f"melodyt5_selected_roll_"
            f"{st.session_state.get('melodyt5_selected_edit_source', 'selection')}_"
            f"{st.session_state.get('melodyt5_selected_edit_revision', 0)}"
        ),
        bars=bar_count,
        theme="research_lab",
        bpm=bpm,
        playback_notes=(
            material_to_editor_notes(harmony.material(bar_count=bar_count))
            if harmony
            else None
        ),
    )
    melody = editor_notes_to_material(
        edited,
        material_id="editable-selected-composition",
        bar_count=bar_count,
    )
    normalized = material_to_editor_notes(melody)
    if normalized != st.session_state.melodyt5_selected_edit_notes:
        st.session_state.melodyt5_selected_edit_notes = normalized
        if machine is not None:
            edit_payload = {"note_count": len(normalized), "bar_count": bar_count}
            if machine.session.state is WorkflowState.REFINING:
                sync_selected_composition(machine, melody)
                machine.record_edit("piano_roll_edit", edit_payload)
            elif (
                machine.session.state is WorkflowState.READY
                and machine.session.accepted_candidate_ids
            ):
                sync_committed_context(machine, melody)
                record_context_edit = getattr(machine, "record_context_edit", None)
                if callable(record_context_edit):
                    record_context_edit("piano_roll_edit", edit_payload)
        st.rerun()

    harmony_material = harmony.material(bar_count=bar_count) if harmony else None
    if harmony:
        st.markdown(
            '<div class="lane-label"><span>Chords</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            chord_lane_svg(harmony.chords, total_steps=bar_count * 16),
            unsafe_allow_html=True,
        )
    return melody


def show_selected_harmony_editor(
    melody: MusicalMaterial,
    candidate: HarmonyCandidate,
    *,
    key: str,
    bpm: int,
) -> HarmonyCandidate:
    """Edit chord symbols on an aligned timeline and rebuild their voicings."""

    state_key = "melodyt5_selected_harmony_symbols"
    if state_key not in st.session_state:
        st.session_state[state_key] = [chord.symbol for chord in candidate.chords]
    st.markdown(
        '<div class="lane-label"><span>Chords</span><span>Editable selection</span></div>',
        unsafe_allow_html=True,
    )
    slot_duration = candidate.chords[0].duration_steps
    symbols = chord_progression_editor(
        st.session_state[state_key],
        options=chord_editor_options(
            key,
            candidate.harmony_color,
            extra_symbols=tuple(chord.symbol for chord in candidate.chords),
        ),
        melody_notes=material_to_editor_notes(melody),
        slot_duration=slot_duration,
        slot_events=[
            {"start": chord.start_step, "duration": chord.duration_steps}
            for chord in candidate.chords
        ],
        bars=melody.bar_count,
        bpm=bpm,
        key=f"selected-chords-{candidate.candidate_id}-{key}",
    )
    if symbols != st.session_state[state_key]:
        st.session_state[state_key] = symbols
        st.rerun()
    edited = replace_harmony_chords(candidate, symbols, key=key)
    return rescore_harmony_candidate(melody, edited)


def harmony_ranking_table(candidate: HarmonyCandidate) -> str:
    labels = {
        "melody_fit": "Melody-note fit",
        "progression_flow": "Progression flow",
        "cadence": "Cadence",
        "simplicity": "Simplicity",
    }
    rows = [
        f"<tr><th>{labels[name]}</th><td>{round(candidate.components[name] * 100)}</td>"
        f"<td>{round(candidate.weights[name] * 100)}%</td></tr>"
        for name in labels
        if name in candidate.components
    ]
    return (
        '<table class="metric-table"><thead><tr><th>Measure</th><th>Score</th>'
        '<th>Weight</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>"
    )


def show_harmony_learning(
    seed: MusicalMaterial,
    candidate: HarmonyCandidate,
    *,
    key: str,
    section_key: str,
    learner_level: str,
) -> None:
    """Reveal grounded chord and progression explanations on demand."""

    progression = explain_progression(candidate, key=key)
    with st.expander("Learning notes"):
        ending = (
            f'<br><strong>Ending:</strong> {escape(progression.cadence_explanation)}'
            if candidate.closing
            else ""
        )
        st.markdown(
            '<div class="lesson-overview">'
            f'<div class="lesson-progression">{escape(progression.roman_progression)}</div>'
            f'<strong>{escape(key)}</strong> · {escape(progression.harmonic_rhythm)}<br>'
            f'{escape(progression.palette_explanation)}<br>'
            f'<strong>Functional path:</strong> {escape(progression.functional_arc)}'
            f'{ending}'
            '</div>',
            unsafe_allow_html=True,
        )
        chord_index = st.pills(
            "Choose a chord to inspect",
            list(range(len(candidate.chords))),
            default=0,
            format_func=lambda index: (
                f"{candidate.chords[index].start_step // 16 + 1}."
                f"{(candidate.chords[index].start_step % 16) // 4 + 1}  "
                f"{candidate.chords[index].symbol}"
            ),
            key=f"learning-chord-{section_key}-{hash(tuple(chord.symbol for chord in candidate.chords))}",
        )
        if chord_index is None:
            return
        lesson = explain_chord(seed, candidate, int(chord_index), key=key)
        st.markdown(
            '<div class="lesson-chord-heading">'
            f'<strong>{escape(lesson.symbol)}</strong>'
            f'<span>{escape(lesson.roman_numeral)} · {escape(lesson.function_name)}</span>'
            '</div>'
            '<div class="lesson-facts">'
            f'<div class="lesson-fact"><small>Chord tones</small>{escape(" – ".join(lesson.chord_tones))}</div>'
            f'<div class="lesson-fact"><small>Melody fit</small>{lesson.melody_fit_score}/100</div>'
            f'<div class="lesson-fact"><small>Harmony source</small>{escape(lesson.harmony_source)}</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        kimi_explanation = None
        if KIMI_UI_ENABLED:
            facts = build_learning_facts(
                key=key,
                chord=lesson,
                progression=progression,
                learner_level=learner_level,
            )
            facts_digest = sha256(
                json.dumps(facts, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()[:16]
            kimi_state_key = f"melodyt5_kimi_explanation_{facts_digest}"
            kimi_explanation = st.session_state.get(kimi_state_key)

            if os.environ.get("MOONSHOT_API_KEY"):
                if st.button(
                    "Explain with Kimi",
                    key=f"kimi-{section_key}-{facts_digest}",
                    help=(
                        "Ask Kimi to turn the verified analysis into a shorter "
                        "teaching explanation."
                    ),
                ):
                    try:
                        with st.spinner("Writing a guided explanation…"):
                            generated = KimiLearningExplainer().explain(facts)
                    except LearningLLMError as exc:
                        st.warning(
                            f"Kimi is unavailable: {exc} "
                            "The rule-based notes are still available below."
                        )
                    else:
                        kimi_explanation = asdict(generated)
                        st.session_state[kimi_state_key] = kimi_explanation
            else:
                st.caption(
                    "Optional Kimi explanations are not configured for this session. "
                    "Set MOONSHOT_API_KEY before starting the app to enable them."
                )

        if kimi_explanation:
            explanation_html = (
                '<div class="lesson-copy">'
                f'<p><strong>In plain language.</strong> {escape(kimi_explanation["short_explanation"])}</p>'
                f'<p><strong>Why it works here.</strong> {escape(kimi_explanation["why_it_fits"])}</p>'
                f'<p><strong>Listen for.</strong> {escape(kimi_explanation["what_to_listen_for"])}</p>'
                f'<p><strong>A deeper idea.</strong> {escape(kimi_explanation["advanced_note"])}</p>'
                f'<p><strong>Voicing and voice leading.</strong> {escape(lesson.voicing_explanation)}</p>'
                '</div>'
            )
        else:
            explanation_html = (
                '<div class="lesson-copy">'
                f'<p><strong>Character and role.</strong> {escape(lesson.function_explanation)} '
                f'{escape(lesson.sound)} {escape(lesson.common_use)}</p>'
                f'<p><strong>Why it fits here.</strong> {escape(lesson.melody_explanation)}</p>'
                f'<p><strong>How it connects.</strong> {escape(lesson.movement_explanation)}</p>'
                f'<p><strong>Voicing and voice leading.</strong> {escape(lesson.voicing_explanation)}</p>'
                '</div>'
            )
        st.markdown(explanation_html, unsafe_allow_html=True)


def show_harmony_candidate(
    seed: MusicalMaterial,
    candidate: HarmonyCandidate,
    index: int,
    bpm: int,
    *,
    key: str,
    learning_mode: bool,
    learner_level: str,
) -> None:
    label = chr(65 + index)
    harmony_material = candidate.material(bar_count=seed.bar_count)
    with st.container(border=True):
        st.markdown(
            f'<div class="candidate-heading"><strong>Candidate {label}</strong>'
            f'<span class="candidate-score">Harmonic fit {round(candidate.overall * 100)}</span></div>',
            unsafe_allow_html=True,
        )
        show_composition_lanes(seed, candidate, bpm)
        select_col, download_col = st.columns((1.15, 2))
        if select_col.button(
            "Select",
            key=f"select-{candidate.candidate_id}",
            type="primary",
            width="stretch",
        ):
            st.session_state.melodyt5_selected_harmony = candidate.candidate_id
            st.session_state.melodyt5_selected_harmony_symbols = [
                chord.symbol for chord in candidate.chords
            ]
            clear_selected_editor()
            st.rerun()
        download_col.download_button(
            "Download melody + chords MIDI",
            cached_layered_midi((seed,), harmony_material, bpm),
            file_name=f"melody-chords-candidate-{label}.mid",
            mime="audio/midi",
            key=f"harmony-midi-{candidate.candidate_id}",
            width="stretch",
        )
        with st.expander("Why this rank"):
            st.markdown(harmony_ranking_table(candidate), unsafe_allow_html=True)
        if learning_mode:
            show_harmony_learning(
                seed,
                candidate,
                key=key,
                section_key=f"candidate-{candidate.candidate_id}",
                learner_level=learner_level,
            )


def ranking_table(candidate) -> str:
    ranking = candidate.model_metadata["reranking"]
    components = ranking["components"]
    weights = ranking["weights"]
    rows = []
    for name, label in METRIC_LABELS.items():
        value = round(float(components[name]) * 100)
        weight = round(float(weights[name]) * 100)
        rows.append(
            f"<tr><th>{escape(label)}</th><td>{value}</td><td>{weight}%</td></tr>"
        )
    return (
        '<table class="metric-table"><thead><tr><th>Measure</th><th>Score</th>'
        '<th>Weight</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table>"
    )


def show_candidate(
    machine: StudyStateMachine,
    candidate_id: str,
    index: int,
    bpm: int,
    *,
    show_ranking: bool = True,
    harmony: HarmonyCandidate | None = None,
) -> None:
    candidate = machine.session.active_candidates[candidate_id]
    ranking = candidate.model_metadata["reranking"]
    continuity_score = round(float(ranking["continuity_quality"]) * 100)
    label = chr(65 + index)
    with st.container(border=True):
        score_markup = (
            f'<span class="candidate-score">Continuity {continuity_score}</span>'
            if show_ranking
            else ""
        )
        st.markdown(
            f'<div class="candidate-heading"><strong>Candidate {label}</strong>'
            f'{score_markup}</div>',
            unsafe_allow_html=True,
        )
        candidate_materials = playback_materials(machine, candidate.material)
        show_preview(candidate_materials, bpm, harmony=harmony)
        action_left, action_mid, action_right = st.columns((1.15, 1, 1))
        if action_left.button(
            "Select",
            key=f"select-{candidate_id}",
            type="primary",
            width="stretch",
        ):
            machine.audition_candidate(candidate_id)
            machine.accept_candidate(candidate_id)
            start_selected_editor(
                playback_materials(machine),
                source=f"continuation:{candidate_id}",
            )
            st.rerun()
        action_mid.download_button(
            "Download MIDI",
            cached_midi(
                (
                    *candidate_materials,
                    *(
                        (harmony.material(
                            bar_count=max(
                                material.start_bar + material.bar_count
                                for material in candidate_materials
                            )
                        ),)
                        if harmony
                        else ()
                    ),
                ),
                bpm,
            ),
            file_name=f"melodyt5-candidate-{label}.mid",
            mime="audio/midi",
            key=f"midi-{candidate_id}",
            width="stretch",
        )
        action_right.download_button(
            "Download ABC",
            str(candidate.model_metadata["abc"]).encode("utf-8"),
            file_name=f"melodyt5-candidate-{label}.abc",
            mime="text/plain",
            key=f"abc-{candidate_id}",
            width="stretch",
        )
        if show_ranking:
            with st.expander("Continuity details"):
                st.markdown(ranking_table(candidate), unsafe_allow_html=True)


if "melodyt5_seed_notes" not in st.session_state:
    st.session_state.melodyt5_seed_notes = []
if "melodyt5_seed_bar_count" not in st.session_state:
    st.session_state.melodyt5_seed_bar_count = 2
if "melodyt5_seed_source" not in st.session_state:
    st.session_state.melodyt5_seed_source = "manual"
if "melodyt5_editor_revision" not in st.session_state:
    st.session_state.melodyt5_editor_revision = 0

pending_chord_handoff = st.session_state.pop("melodyt5_pending_chord_handoff", None)
if pending_chord_handoff is not None:
    clear_harmony()
    st.session_state.melodyt5_chord_seed_notes = pending_chord_handoff["notes"]
    st.session_state.melodyt5_chord_seed_bar_count = pending_chord_handoff["bar_count"]
    st.session_state.melodyt5_chord_seed_source = "composition"
    st.session_state.melodyt5_task = "Add chords"
    st.session_state.melodyt5_editor_revision += 1

pending_continuation_handoff = st.session_state.pop(
    "melodyt5_pending_continuation_handoff",
    None,
)
if pending_continuation_handoff is not None:
    clear_workflow()
    st.session_state.pop("melodyt5_chord_seed_notes", None)
    st.session_state.pop("melodyt5_chord_seed_bar_count", None)
    st.session_state.melodyt5_seed_notes = pending_continuation_handoff["notes"]
    st.session_state.melodyt5_seed_bar_count = pending_continuation_handoff["bar_count"]
    st.session_state.melodyt5_seed_source = "composition"
    handed_off_harmony = pending_continuation_handoff.get("harmony")
    if isinstance(handed_off_harmony, HarmonyCandidate):
        remember_harmony(
            handed_off_harmony,
            bar_count=pending_continuation_handoff["bar_count"],
            key=pending_continuation_handoff["key"],
            chords_per_bar=pending_continuation_handoff["chords_per_bar"],
        )
    st.session_state.melodyt5_study_mode = False
    st.session_state.melodyt5_task = "Continue melody"
    st.session_state.melodyt5_editor_revision += 1


with st.sidebar:
    st.markdown('<div class="lab-name">Music<br>Co-Creation<br>Lab</div>', unsafe_allow_html=True)
    task = st.radio("Task", ("Continue melody", "Add chords"), key="melodyt5_task")
    previous_task = st.session_state.get("melodyt5_last_task", task)
    if task != previous_task:
        if task == "Continue melody" and "melodyt5_chord_seed_notes" in st.session_state:
            st.session_state.melodyt5_seed_notes = list(
                st.session_state.melodyt5_chord_seed_notes
            )
            st.session_state.melodyt5_seed_bar_count = int(
                st.session_state.get("melodyt5_chord_seed_bar_count", 2)
            )
            st.session_state.melodyt5_seed_source = "composition"
            clear_workflow()
        elif task == "Add chords" and st.session_state.get("melodyt5_selected_edit_notes"):
            selected_notes = list(st.session_state.melodyt5_selected_edit_notes)
            final_step = max(
                note["onset"] + note["duration"] for note in selected_notes
            )
            active_machine = st.session_state.get("melodyt5_machine")
            selected_bar_count = max(1, (final_step + 15) // 16)
            if isinstance(active_machine, StudyStateMachine):
                if active_machine.session.state in {
                    WorkflowState.REFINING,
                    WorkflowState.COMPLETED,
                }:
                    selected_bar_count = (
                        active_machine.protocol.seed_bars
                        + active_machine.protocol.target_bars
                    )
                elif active_machine.session.accepted_candidate_ids:
                    selected_bar_count = (
                        active_machine.protocol.seed_bars
                        + active_machine.session.current_phrase_index
                        * active_machine.protocol.phrase_bars
                    )
            st.session_state.melodyt5_chord_seed_notes = selected_notes
            st.session_state.melodyt5_chord_seed_bar_count = selected_bar_count
            st.session_state.melodyt5_chord_seed_source = "composition"
            clear_harmony()
            st.session_state.melodyt5_chord_seed_notes = selected_notes
    st.session_state.melodyt5_last_task = task
    learning_mode = st.toggle(
        "Learning mode",
        value=False,
        key="melodyt5_learning_mode",
        help="Show rule-grounded explanations for chord tones, functions, melody fit, movement, voicing, and cadences.",
    )
    # The rule-based lesson text currently has one shared explanation style.
    # Keep a default for the dormant Kimi layer without exposing a control that
    # does not change the visible rule-based notes.
    learner_level = "beginner"
    key = st.selectbox("Key", KEY_OPTIONS, index=0, key="melodyt5_key")
    st.caption(key_signature_summary(key))
    bpm = st.slider("Tempo", 80, 140, 112, 4, format="%d BPM")
    if task == "Continue melody":
        study_mode = st.checkbox(
            "Study mode",
            value=False,
            key="melodyt5_study_mode",
            on_change=clear_workflow,
            help="Turn this on to compare the two fixed 8-bar study conditions.",
        )
        if study_mode:
            workflow_label = st.segmented_control(
                "Study condition",
                tuple(WORKFLOW_CONDITIONS),
                default="One-shot",
                key="melodyt5_workflow",
                on_change=clear_workflow,
            )
            workflow_label = workflow_label or "One-shot"
            if workflow_label == "One-shot":
                st.caption("Choose bars 3–8 from one set.")
            else:
                st.caption("Choose and edit two bars at a time across three rounds.")
            target_bars = STUDY_TARGET_BARS
        else:
            seed_source = st.session_state.get("melodyt5_seed_source", "manual")
            if seed_source == "manual":
                show_manual_seed_length_control()
            else:
                st.caption(
                    f"Seed length: {st.session_state.melodyt5_seed_bar_count} bars · "
                    f"from {'MIDI' if seed_source == 'midi' else 'current composition'}"
                )
            workflow_label = "One-shot"
            target_bars = st.selectbox(
                "Continuation",
                (2, 4, 8, 16),
                index=1,
                format_func=lambda value: f"{value} bars",
                key="melodyt5_target_bars",
            )
        sidebar_machine: StudyStateMachine | None = st.session_state.get(
            "melodyt5_machine"
        )
        controls_locked = sidebar_machine is not None and not (
            (
                not study_mode
                and sidebar_machine.session.state
                in {WorkflowState.READY, WorkflowState.REVIEWING}
            )
            or (
                study_mode
                and workflow_label == "Step-by-step"
                and sidebar_machine.session.state is WorkflowState.READY
            )
        )
        density = st.select_slider(
            "Note density",
            options=LEVELS,
            value="MED",
            format_func=LEVEL_LABELS.get,
            help="Used by the reranker to prefer a sparser, similar, or denser result than the seed.",
            disabled=controls_locked,
        )
        variation = st.select_slider(
            "Variation",
            options=LEVELS,
            value="LOW",
            format_func=LEVEL_LABELS.get,
            help="Controls MelodyT5 sampling freedom. Lower values are more conservative.",
            disabled=controls_locked,
        )
        closing = (
            True
            if study_mode
            else st.checkbox(
                "This continuation ends the melody",
                value=False,
                key="melodyt5_continuation_closing",
                help=(
                    "Favor a dominant-to-tonic ending in the final generated bar. "
                    "Leave this off when you plan to continue composing."
                ),
                disabled=controls_locked,
            )
        )
        chords_per_bar, harmony_color = 2, "FAMILIAR"
        harmony_engine = "Rule-based"
    else:
        if "melodyt5_chord_seed_notes" not in st.session_state:
            seed_source = st.session_state.get("melodyt5_seed_source", "manual")
            if seed_source == "manual":
                show_manual_seed_length_control()
            else:
                st.caption(
                    f"Melody length: {st.session_state.melodyt5_seed_bar_count} bars · "
                    f"from {'MIDI' if seed_source == 'midi' else 'current composition'}"
                )
        harmony_engine = st.selectbox(
            "Chord engine",
            ("Rule-based", "MelodyT5 (experimental)"),
            help=(
                "Rule-based searches a transparent music-theory palette. MelodyT5 uses "
                "the checkpoint's trained harmonization task, then applies the same fit scoring."
            ),
        )
        chords_per_bar = st.selectbox(
            "Harmonic rhythm",
            (1, 2),
            index=0,
            format_func=lambda value: f"{value} chord{'s' if value > 1 else ''} per bar",
        )
        if harmony_engine == "Rule-based":
            harmony_color = st.selectbox(
                "Harmony color",
                ("FAMILIAR", "COLORFUL", "ADVENTUROUS"),
                format_func=lambda value: value.title(),
                help=(
                    "Familiar uses diatonic triads. Colorful adds seventh chords. "
                    "Adventurous also allows selected borrowed and secondary chords."
                ),
            )
        else:
            harmony_color = "ADVENTUROUS"
            st.caption(
                "The selected key guides the model but does not restrict it. The model may "
                "propose inversions, seventh chords, and chromatic harmony; invalid outputs "
                "are discarded before ranking."
            )
        closing = st.checkbox(
            "This melody ends here",
            value=False,
            help=(
                "Turn this on to include cadence in the ranking and favor a closing tonic or "
                "dominant chord. Leave it off when the melody will continue."
            ),
        )
        study_mode = False
        workflow_label = "One-shot"
        target_bars, density, variation = 4, "MED", "LOW"
    primary_action = st.empty()
    regeneration_action = st.empty()
    st.divider()
    if st.button("Start over", width="stretch", on_click=start_over):
        st.rerun()


using_handoff = task == "Add chords" and "melodyt5_chord_seed_notes" in st.session_state
working_notes_key = "melodyt5_chord_seed_notes" if using_handoff else "melodyt5_seed_notes"
if using_handoff:
    working_bar_count = int(st.session_state.get("melodyt5_chord_seed_bar_count", 2))
elif task == "Continue melody":
    working_bar_count = int(st.session_state.get("melodyt5_seed_bar_count", 2))
else:
    working_bar_count = int(st.session_state.get("melodyt5_seed_bar_count", 2))
harmony_selection_active = task == "Add chords" and bool(
    st.session_state.get("melodyt5_selected_harmony")
)
carried_harmony = committed_harmony()
melody_state_label = "Selected · editable" if harmony_selection_active else "Input"
st.markdown(
    f'<div class="seed-heading"><strong>Melody</strong><span>{melody_state_label} · '
    f'{working_bar_count} bars · monophonic</span></div>',
    unsafe_allow_html=True,
)
if using_handoff:
    st.caption("Continuing from your selected and edited melody.")
if st.session_state.pop("melodyt5_clear_notation_after_import", False):
    st.session_state.melodyt5_number_notation = ""
if not harmony_selection_active:
    notation_col, apply_col = st.columns((5.4, 1), vertical_alignment="bottom")
    with notation_col:
        notation = st.text_input(
            "Number notation",
            value="",
            key="melodyt5_number_notation",
            help=(
                "1–7 are scale degrees; 0 is a rest; - extends the previous note; "
                "#/b adds an accidental; apostrophe/comma changes octave; | separates bars."
            ),
        )
    with apply_col:
        apply_notation = st.button("Apply", width="stretch")

    if apply_notation:
        try:
            parsed_cells, parsed_onsets = parse_number_notation(
                notation,
                key=key,
                note_steps=4,
                bar_count=working_bar_count,
                return_onsets=True,
            )
            parsed = cells_to_material(
                parsed_cells,
                forced_onsets=parsed_onsets,
                bar_count=working_bar_count,
            )
        except ValueError as exc:
            st.session_state.melodyt5_notation_error = str(exc)
        else:
            st.session_state[working_notes_key] = material_to_editor_notes(parsed)
            st.session_state.melodyt5_editor_revision += 1
            st.session_state.pop("melodyt5_notation_error", None)
            clear_workflow() if task == "Continue melody" else clear_harmony()
            st.rerun()

    if st.session_state.get("melodyt5_notation_error"):
        st.error(st.session_state.melodyt5_notation_error)

    guide_col, midi_col = st.columns(2)
    with guide_col.expander("Number notation guide"):
        st.markdown(
            "`1–7` scale notes · `0` rest · `-` hold · `#`/`b` accidental · "
            "`'`/`,` octave · `|` bar divider. Each bar has four quarter-note slots, "
            "so the shorthand can enter up to four note attacks per bar; `-` and `0` "
            "also use a slot. Use the piano roll for eighth or sixteenth notes, syncopation, "
            "and precise note lengths."
        )
    with midi_col.expander("Import MIDI seed"):
        uploaded_midi = st.file_uploader(
            "MIDI file", type=("mid", "midi"), label_visibility="collapsed"
        )
        if uploaded_midi is not None:
            try:
                midi_tracks = parse_midi_seed_tracks(uploaded_midi.getvalue())
            except ValueError as exc:
                st.error(str(exc))
            else:
                chosen_track = st.selectbox(
                    "Melody track",
                    midi_tracks,
                    format_func=lambda track: track.label,
                    key=f"midi-track-{uploaded_midi.name}-{uploaded_midi.size}",
                )
                st.markdown(
                    f'<p class="import-note">This track is {chosen_track.material.bar_count} '
                    'bars after shifting it to bar 1 and quantizing it to 1/16 notes. '
                    'Up to 16 bars are imported and overlapping notes are reduced to one '
                    'sounding note at a time.</p>',
                    unsafe_allow_html=True,
                )
                if st.button("Use this track as melody", width="stretch"):
                    st.session_state[working_notes_key] = material_to_editor_notes(
                        chosen_track.material
                    )
                    if working_notes_key == "melodyt5_chord_seed_notes":
                        st.session_state.melodyt5_chord_seed_bar_count = (
                            chosen_track.material.bar_count
                        )
                        st.session_state.melodyt5_chord_seed_source = "midi"
                    else:
                        st.session_state.melodyt5_seed_bar_count = (
                            chosen_track.material.bar_count
                        )
                        st.session_state.melodyt5_seed_source = "midi"
                    st.session_state.melodyt5_editor_revision += 1
                    st.session_state.melodyt5_clear_notation_after_import = True
                    st.session_state.pop("melodyt5_notation_error", None)
                    clear_workflow() if task == "Continue melody" else clear_harmony()
                    st.rerun()

edited_notes = piano_roll_editor(
    st.session_state[working_notes_key],
    key=f"melodyt5_seed_roll_{st.session_state.melodyt5_editor_revision}",
    bars=working_bar_count,
    theme="research_lab",
    bpm=bpm,
    playback_notes=(
        material_to_editor_notes(
            carried_harmony.material(bar_count=working_bar_count)
        )
        if carried_harmony
        else None
    ),
)
seed = editor_notes_to_material(edited_notes, bar_count=working_bar_count)
normalized_notes = material_to_editor_notes(seed)
if normalized_notes != st.session_state[working_notes_key]:
    st.session_state[working_notes_key] = normalized_notes
    if task == "Continue melody":
        clear_workflow()
    elif not harmony_selection_active:
        clear_harmony()
    st.rerun()

seed_signature = tuple(
    (note["id"], note["onset"], note["duration"], note["pitch"], note["velocity"])
    for note in st.session_state[working_notes_key]
)

if task == "Continue melody" and carried_harmony:
    st.markdown(
        '<div class="lane-label"><span>Harmony</span>'
        '<span>Carried forward · plays with the editor</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        chord_lane_svg(
            carried_harmony.chords,
            total_steps=working_bar_count * 16,
        ),
        unsafe_allow_html=True,
    )

if task == "Continue melody":
    controls = {
        "density": density,
        "variation": variation,
        "key": key,
        "closing": closing,
    }
    condition = WORKFLOW_CONDITIONS[workflow_label]
    signature = (
        seed_signature,
        working_bar_count,
        study_mode,
        condition,
        target_bars,
        key,
        MODEL_ID,
    )
    if st.session_state.get("melodyt5_signature") not in (None, signature):
        clear_workflow()
    st.session_state.melodyt5_signature = signature
    machine: StudyStateMachine | None = st.session_state.get("melodyt5_machine")

    if (
        machine is not None
        and condition == "phrase_interleaved"
        and machine.session.state is WorkflowState.READY
        and machine.session.controls != controls
    ):
        machine.update_controls(controls)

    current_phrase = machine.session.current_phrase_index if machine is not None else 0
    if study_mode and condition == "phrase_interleaved":
        phrase_count = STUDY_TARGET_BARS // 2
        completed = machine is not None and machine.session.state in {
            WorkflowState.REFINING,
            WorkflowState.COMPLETED,
        }
        status_label = "Complete" if completed else f"Round {current_phrase + 1} of {phrase_count}"
        bar_start = working_bar_count + 1 + current_phrase * 2
        total_bar_count = working_bar_count + STUDY_TARGET_BARS
        status_detail = (
            f"{total_bar_count}-bar melody"
            if completed
            else f"Bars {bar_start}–{bar_start + 1}"
        )
    elif study_mode:
        status_label = "One-shot"
        status_detail = f"Bars {working_bar_count + 1}–{working_bar_count + target_bars}"
    else:
        status_label = "Continuation"
        status_detail = f"Bars {working_bar_count + 1}–{working_bar_count + target_bars}"
    st.markdown(
        f'<div class="workflow-status"><strong>{status_label}</strong>'
        f'<span>{status_detail}</span></div>',
        unsafe_allow_html=True,
    )

    if not seed.notes:
        st.warning("Add at least one melody note before generating.")
    elif (
        machine is not None
        and machine.session.accepted_candidate_ids
        and machine.session.state is WorkflowState.READY
    ):
        current_bar_count = (
            machine.protocol.seed_bars
            + machine.session.current_phrase_index * machine.protocol.phrase_bars
        )
        if "melodyt5_selected_edit_notes" not in st.session_state:
            start_selected_editor(
                playback_materials(machine),
                source=f"continuation:round:{machine.session.current_phrase_index}",
            )
        show_selected_editor(
            bar_count=current_bar_count,
            bpm=bpm,
            harmony=carried_harmony,
            machine=machine,
        )
    elif (
        machine is not None
        and machine.session.accepted_candidate_ids
        and machine.session.state in {WorkflowState.GENERATING, WorkflowState.REVIEWING}
    ):
        show_preview(playback_materials(machine), bpm, harmony=carried_harmony)

    can_generate = machine is None or machine.session.state is WorkflowState.READY
    generate_clicked = False
    if can_generate:
        if study_mode and condition == "phrase_interleaved":
            button_start = working_bar_count + 1 + current_phrase * 2
            generate_label = f"Generate 3 options for bars {button_start}–{button_start + 1}"
        else:
            generate_label = (
                f"Generate 3 options for bars {working_bar_count + 1}–"
                f"{working_bar_count + target_bars}"
            )
        generate_clicked = primary_action.button(
            generate_label,
            type="primary",
            disabled=not seed.notes,
            width="stretch",
        )

    if generate_clicked:
        if machine is None:
            machine = create_machine(seed, target_bars, controls, condition)
            st.session_state.melodyt5_machine = machine
        try:
            with st.spinner("Generating six samples and ranking the best three…"):
                run_generation(machine)
            st.session_state.pop("melodyt5_error", None)
        except MelodyT5AdapterError as exc:
            st.session_state.melodyt5_error = str(exc)
        st.rerun()

    if machine is not None:
        state = machine.session.state
        if st.session_state.get("melodyt5_error"):
            st.error(st.session_state.melodyt5_error)
            if state is WorkflowState.GENERATING and st.button("Try again"):
                try:
                    with st.spinner("Generating six samples and ranking the best three…"):
                        run_generation(machine)
                    st.session_state.pop("melodyt5_error", None)
                except MelodyT5AdapterError as exc:
                    st.session_state.melodyt5_error = str(exc)
                st.rerun()

        if state is WorkflowState.REVIEWING:
            for index, candidate_id in enumerate(machine.session.active_candidates):
                show_candidate(
                    machine,
                    candidate_id,
                    index,
                    bpm,
                    show_ranking=not study_mode,
                    harmony=carried_harmony,
                )
            if regeneration_action.button("Generate another set", width="stretch"):
                machine.request_regeneration(controls=controls)
                try:
                    with st.spinner("Generating six new samples and ranking the best three…"):
                        run_generation(machine)
                    st.session_state.pop("melodyt5_error", None)
                except MelodyT5AdapterError as exc:
                    st.session_state.melodyt5_error = str(exc)
                st.rerun()
        elif state in {WorkflowState.REFINING, WorkflowState.COMPLETED}:
            st.markdown("## Selected continuation")
            final_materials = playback_materials(machine)
            if "melodyt5_selected_edit_notes" not in st.session_state:
                start_selected_editor(
                    final_materials,
                    source="continuation:restored-selection",
                )
            selected_snapshot = editor_notes_to_material(
                st.session_state.melodyt5_selected_edit_notes,
                material_id="editable-selected-composition",
                bar_count=working_bar_count + target_bars,
            )
            download_col, back_col, continue_col = st.columns((1.2, 1, 1.35))
            download_col.download_button(
                "Download complete MIDI",
                cached_midi(
                    (
                        selected_snapshot,
                        *(
                            (carried_harmony.material(
                                bar_count=selected_snapshot.bar_count
                            ),)
                            if carried_harmony
                            else ()
                        ),
                    ),
                    bpm,
                ),
                file_name="melodyt5-continuation.mid",
                mime="audio/midi",
                width="stretch",
            )
            if back_col.button("Back to alternatives", width="stretch"):
                reopen_last_review = getattr(machine, "reopen_last_review", None)
                if callable(reopen_last_review):
                    reopen_last_review()
                else:
                    clear_workflow()
                clear_selected_editor()
                st.rerun()
            if continue_col.button(
                "Add chords to this melody",
                type="primary",
                width="stretch",
            ):
                sync_selected_composition(machine, selected_snapshot)
                st.session_state.melodyt5_pending_chord_handoff = {
                    "notes": material_to_editor_notes(selected_snapshot),
                    "bar_count": selected_snapshot.bar_count,
                }
                st.rerun()
            show_selected_editor(
                bar_count=working_bar_count + target_bars,
                bpm=bpm,
                harmony=carried_harmony,
                machine=machine,
            )
else:
    if not seed.notes:
        st.warning("Add at least one melody note before generating.")
    harmony_signature = (
        seed_signature,
        working_bar_count,
        key,
        chords_per_bar,
        harmony_color,
        closing,
        harmony_engine,
    )
    previous_harmony_signature = st.session_state.get("melodyt5_harmony_signature")
    if previous_harmony_signature not in (None, harmony_signature):
        controls_changed = previous_harmony_signature[1:] != harmony_signature[1:]
        if not harmony_selection_active or controls_changed:
            clear_harmony()
    st.session_state.melodyt5_harmony_signature = harmony_signature
    harmony_candidates: tuple[HarmonyCandidate, ...] = st.session_state.get(
        "melodyt5_harmony_candidates", ()
    )
    preserved_prefix = compatible_harmony_prefix(
        bar_count=working_bar_count,
        key=key,
        chords_per_bar=chords_per_bar,
    )
    if carried_harmony and not harmony_selection_active:
        covered_bars = max(
            chord.start_step + chord.duration_steps
            for chord in carried_harmony.chords
        ) // 16
        st.markdown(
            '<div class="lane-label"><span>Current harmony</span>'
            f'<span>Preserved through bar {covered_bars}</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            chord_lane_svg(
                carried_harmony.chords,
                total_steps=working_bar_count * 16,
            ),
            unsafe_allow_html=True,
        )
        if preserved_prefix:
            st.caption(
                "Your existing chords are locked. New alternatives only fill the new bars."
            )
        elif len(carried_harmony.chords) < working_bar_count * chords_per_bar:
            st.caption(
                "The saved chords remain in your composition. The current key or harmonic "
                "rhythm differs, so generating now will create a fresh alternative."
            )
    generate_harmony_clicked = False
    harmony_error = st.session_state.get("melodyt5_harmony_error")
    if harmony_error:
        st.error(harmony_error)
    if not harmony_selection_active:
        generate_harmony_clicked = primary_action.button(
            (
                "Generate chords for the new bars"
                if preserved_prefix
                else (
                    "Generate 3 model progressions"
                    if harmony_engine == "MelodyT5 (experimental)"
                    else "Generate 3 chord progressions"
                )
            ),
            type="primary",
            disabled=not seed.notes,
            width="stretch",
        )
    if generate_harmony_clicked:
        st.session_state.pop("melodyt5_harmony_error", None)
        try:
            if harmony_engine == "MelodyT5 (experimental)":
                with st.spinner("MelodyT5 is harmonizing and comparing alternatives…"):
                    harmony_candidates = harmony_model_adapter().generate(
                        seed,
                        key=key,
                        chords_per_bar=chords_per_bar,
                        candidate_count=3,
                        harmony_color=harmony_color,
                        closing=closing,
                        locked_chords=preserved_prefix.chords if preserved_prefix else (),
                    )
            else:
                harmony_candidates = harmonize_melody(
                    seed,
                    key=key,
                    chords_per_bar=chords_per_bar,
                    candidate_count=3,
                    harmony_color=harmony_color,
                    closing=closing,
                    locked_chords=preserved_prefix.chords if preserved_prefix else (),
                )
        except MelodyT5HarmonizationError as exc:
            st.session_state.melodyt5_harmony_error = str(exc)
        else:
            st.session_state.melodyt5_harmony_candidates = harmony_candidates
            st.session_state.pop("melodyt5_selected_harmony", None)
            clear_selected_editor()
        st.rerun()

    selected_id = st.session_state.get("melodyt5_selected_harmony")
    if selected_id and harmony_candidates:
        selected = next(
            (candidate for candidate in harmony_candidates if candidate.candidate_id == selected_id),
            None,
        )
        if selected:
            st.markdown("## Selected progression")
            selected_melody = seed
            edited_harmony = show_selected_harmony_editor(
                selected_melody,
                selected,
                key=key,
                bpm=bpm,
            )
            previous_committed_harmony = committed_harmony()
            remember_harmony(
                edited_harmony,
                bar_count=seed.bar_count,
                key=key,
                chords_per_bar=chords_per_bar,
            )
            if previous_committed_harmony != edited_harmony:
                st.rerun()
            if learning_mode:
                show_harmony_learning(
                    selected_melody,
                    edited_harmony,
                    key=key,
                    section_key=f"selected-{selected.candidate_id}",
                    learner_level=learner_level,
                )
            download_col, back_col, continue_col = st.columns((1.05, 1, 1.25))
            download_col.download_button(
                "Download complete MIDI",
                cached_layered_midi(
                    (selected_melody,),
                    edited_harmony.material(bar_count=seed.bar_count),
                    bpm,
                ),
                file_name="melody-with-chords.mid",
                mime="audio/midi",
                width="stretch",
            )
            if back_col.button("Back to alternatives", width="stretch"):
                st.session_state.pop("melodyt5_selected_harmony", None)
                st.session_state.pop("melodyt5_selected_harmony_symbols", None)
                clear_selected_editor()
                st.rerun()
            if continue_col.button(
                "Continue this melody",
                type="primary",
                width="stretch",
            ):
                st.session_state.melodyt5_pending_continuation_handoff = {
                    "notes": material_to_editor_notes(selected_melody),
                    "bar_count": selected_melody.bar_count,
                    "harmony": edited_harmony,
                    "key": key,
                    "chords_per_bar": chords_per_bar,
                }
                st.rerun()
    elif harmony_candidates:
        for index, candidate in enumerate(harmony_candidates):
            show_harmony_candidate(
                seed,
                candidate,
                index,
                bpm,
                key=key,
                learning_mode=learning_mode,
                learner_level=learner_level,
            )
