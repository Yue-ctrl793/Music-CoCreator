"""An inline chord-timeline editor with local audio preview for Streamlit."""

from __future__ import annotations

from typing import Any

import streamlit as st


_HTML = """
<div class="chord-editor-root" tabindex="0">
  <div class="chord-toolbar">
    <span>Choose a chord in each slot · click a slot to hear it</span>
    <div class="chord-actions">
      <button type="button" class="play-progression">Play</button>
      <button type="button" class="return-start">Return</button>
      <span class="transport-position">1.1</span>
      <button type="button" class="undo-edit" disabled>Undo</button>
      <button type="button" class="redo-edit" disabled>Redo</button>
    </div>
  </div>
  <div class="chord-viewport">
    <div class="chord-strip" role="group" aria-label="Editable chord progression"></div>
    <div class="chord-playhead" aria-hidden="true"></div>
  </div>
</div>
"""

_CSS = """
.chord-editor-root {
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  box-sizing: border-box;
  color: #171b1e;
  font-family: var(--st-font, ui-sans-serif, system-ui, sans-serif);
  outline: none;
}
.chord-editor-root:focus-visible {
  outline: 2px solid #d85b3f;
  outline-offset: 3px;
}
.chord-toolbar {
  min-height: 38px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 0 2px 8px;
  color: #33433d;
  font-size: 13px;
}
.chord-actions { display: flex; align-items: center; gap: 8px; }
.transport-position {
  min-width: 3.4rem;
  color: #33433d;
  font-variant-numeric: tabular-nums;
  text-align: center;
}
.chord-toolbar button {
  border: 1px solid #527568;
  border-radius: 3px;
  background: #f2ebdd;
  color: #33433d;
  padding: 6px 10px;
  font: inherit;
  cursor: pointer;
}
.chord-toolbar button:hover { background: #e7ddca; }
.chord-toolbar button:disabled { cursor: default; opacity: .45; }
.chord-viewport {
  position: relative;
  flex: 1;
  min-height: 0;
  overflow-x: auto;
  overflow-y: hidden;
  border: 1px solid #527568;
  border-radius: 3px;
  background: #e7ddca;
  scrollbar-color: #9c9b8f #e7ddca;
}
.chord-strip {
  position: relative;
  display: flex;
  min-width: 100%;
  height: 98px;
}
.chord-slot {
  position: relative;
  flex: 0 0 auto;
  min-width: 0;
  padding: 28px 8px 10px;
  border-right: 1px solid #a99f8d;
  box-sizing: border-box;
}
.chord-slot.bar-start { border-left: 2px solid #527568; }
.slot-position {
  position: absolute;
  top: 6px;
  left: 9px;
  color: #52635d;
  font-size: 11px;
  font-variant-numeric: tabular-nums;
}
.chord-slot select {
  width: 100%;
  height: 54px;
  appearance: none;
  border: 1px solid #30483f;
  border-radius: 3px;
  background: #527568;
  color: #fff8ed;
  padding: 0 27px 0 10px;
  font: 700 17px/1 var(--st-font, ui-sans-serif, system-ui, sans-serif);
  text-align: center;
  cursor: pointer;
}
.chord-slot::after {
  content: "";
  position: absolute;
  right: 18px;
  top: 55px;
  width: 7px;
  height: 7px;
  border-right: 1.5px solid #fff8ed;
  border-bottom: 1.5px solid #fff8ed;
  transform: rotate(45deg);
  pointer-events: none;
}
.chord-slot select:focus-visible { outline: 2px solid #d85b3f; outline-offset: 2px; }
.chord-playhead {
  position: absolute;
  z-index: 4;
  top: 0;
  bottom: 0;
  left: 0;
  width: 2px;
  background: #d85b3f;
  pointer-events: none;
  box-shadow: 0 1px 3px rgba(141, 50, 31, .28);
}
@media (max-width: 620px) {
  .chord-toolbar { flex-wrap: wrap; }
  .chord-toolbar > span { flex: 1 0 100%; }
  .chord-actions { width: 100%; overflow-x: auto; padding-bottom: 2px; }
}
"""

_JS = r"""
const instances = new WeakMap();

function cloneSymbols(symbols) {
  return [...symbols];
}

function safeSymbols(raw, options, count) {
  const available = new Set(options.map(option => option.symbol));
  const fallback = options[0]?.symbol || "C";
  return Array.from({length: count}, (_, index) => {
    const symbol = Array.isArray(raw) ? String(raw[index] || fallback) : fallback;
    return available.has(symbol) ? symbol : fallback;
  });
}

export default function(component) {
  const {parentElement, data, setStateValue} = component;
  const root = parentElement.querySelector(".chord-editor-root");
  const viewport = parentElement.querySelector(".chord-viewport");
  const strip = parentElement.querySelector(".chord-strip");
  const playhead = parentElement.querySelector(".chord-playhead");
  const playButton = parentElement.querySelector(".play-progression");
  const returnButton = parentElement.querySelector(".return-start");
  const undoButton = parentElement.querySelector(".undo-edit");
  const redoButton = parentElement.querySelector(".redo-edit");
  const positionLabel = parentElement.querySelector(".transport-position");
  if (!root || !viewport || !strip || !playhead || !playButton || !returnButton
      || !undoButton || !redoButton || !positionLabel) return;

  const options = Array.isArray(data?.options) ? data.options : [];
  const fallbackSlotDuration = Math.max(1, Number(data?.slot_duration || 8));
  const bars = Math.max(1, Number(data?.bars || 2));
  const totalSteps = bars * 16;
  const providedSlots = Array.isArray(data?.slot_events) ? data.slot_events : [];
  const slots = providedSlots.length
    ? providedSlots.map(slot => ({
        start: Math.max(0, Number(slot.start || 0)),
        duration: Math.max(1, Number(slot.duration || fallbackSlotDuration)),
      })).filter(slot => slot.start < totalSteps)
    : Array.from(
        {length: Math.max(1, Math.floor(totalSteps / fallbackSlotDuration))},
        (_, index) => ({start: index * fallbackSlotDuration, duration: fallbackSlotDuration}),
      );
  const slotCount = slots.length;
  const bpm = Math.max(40, Number(data?.bpm || 112));
  const melodyNotes = Array.isArray(data?.melody_notes) ? data.melody_notes : [];
  const pixelsPerStep = 16.5;

  let state = instances.get(parentElement);
  if (!state) {
    state = {
      symbols: [],
      incomingSignature: "",
      history: [],
      future: [],
      audioContext: null,
      scheduledNodes: [],
      animationFrame: null,
      playing: false,
      playheadStep: 0,
      playbackStartStep: 0,
      playbackStartTime: 0,
    };
    instances.set(parentElement, state);
  }
  const incoming = safeSymbols(data?.symbols, options, slotCount);
  const incomingSignature = JSON.stringify(incoming);
  if (incomingSignature !== state.incomingSignature) {
    state.symbols = incoming;
    state.incomingSignature = incomingSignature;
  }

  function optionFor(symbol) {
    return options.find(option => option.symbol === symbol) || options[0];
  }

  function updateControls() {
    playButton.textContent = state.playing ? "Stop" : "Play";
    playButton.disabled = options.length === 0;
    undoButton.disabled = state.history.length === 0;
    redoButton.disabled = state.future.length === 0;
    const bounded = Math.max(0, Math.min(totalSteps - .001, state.playheadStep));
    const bar = Math.floor(bounded / 16) + 1;
    const beat = Math.floor((bounded % 16) / 4) + 1;
    positionLabel.textContent = `${bar}.${beat}`;
    playhead.style.left = `${bounded * pixelsPerStep}px`;
  }

  function pushHistory() {
    state.history.push(cloneSymbols(state.symbols));
    if (state.history.length > 80) state.history.shift();
    state.future = [];
  }

  function commit() {
    state.incomingSignature = JSON.stringify(state.symbols);
    setStateValue("symbols", state.symbols);
  }

  function render() {
    strip.replaceChildren();
    strip.style.width = `${Math.max(viewport.clientWidth, totalSteps * pixelsPerStep)}px`;
    state.symbols.forEach((symbol, index) => {
      const timing = slots[index];
      const slot = document.createElement("label");
      slot.className = `chord-slot ${timing.start % 16 === 0 ? "bar-start" : ""}`;
      slot.style.flexBasis = `${timing.duration * pixelsPerStep}px`;
      const position = document.createElement("span");
      position.className = "slot-position";
      const startStep = timing.start;
      position.textContent = `${Math.floor(startStep / 16) + 1}.${Math.floor((startStep % 16) / 4) + 1}`;
      const select = document.createElement("select");
      select.setAttribute("aria-label", `Chord at ${position.textContent}`);
      options.forEach(option => {
        const item = document.createElement("option");
        item.value = option.symbol;
        item.textContent = option.symbol;
        item.selected = option.symbol === symbol;
        select.appendChild(item);
      });
      select.onpointerdown = () => auditionChord(symbol);
      select.onchange = () => {
        pushHistory();
        state.symbols[index] = select.value;
        auditionChord(select.value);
        commit();
        updateControls();
      };
      slot.append(position, select);
      strip.appendChild(slot);
    });
    updateControls();
  }

  function stopPlayback({reset = false} = {}) {
    state.scheduledNodes.forEach(node => { try { node.stop(); } catch (_error) {} });
    state.scheduledNodes = [];
    if (state.animationFrame) cancelAnimationFrame(state.animationFrame);
    state.animationFrame = null;
    state.playing = false;
    if (reset) state.playheadStep = 0;
    updateControls();
  }

  function schedulePitch(pitch, start, duration, gainLevel) {
    const end = start + Math.max(.04, duration);
    const attackEnd = Math.min(end - .006, start + .01);
    const releaseStart = Math.max(attackEnd + .004, end - .06);
    const envelope = state.audioContext.createGain();
    envelope.gain.setValueAtTime(.0001, start);
    envelope.gain.exponentialRampToValueAtTime(gainLevel, attackEnd);
    const decay = Math.max(.006, gainLevel * Math.exp(-2 * (releaseStart - start) / Math.max(.04, duration)));
    envelope.gain.exponentialRampToValueAtTime(decay, releaseStart);
    envelope.gain.exponentialRampToValueAtTime(.0001, end);
    envelope.connect(state.audioContext.destination);
    const fundamental = 440 * Math.pow(2, (Number(pitch) - 69) / 12);
    [[1, 1], [2, .28], [3, .10]].forEach(([multiple, level]) => {
      const oscillator = state.audioContext.createOscillator();
      const partialGain = state.audioContext.createGain();
      oscillator.type = "sine";
      oscillator.frequency.value = fundamental * multiple;
      partialGain.gain.value = level;
      oscillator.connect(partialGain).connect(envelope);
      oscillator.start(start);
      oscillator.stop(end + .01);
      state.scheduledNodes.push(oscillator);
    });
  }

  async function ensureAudio() {
    const AudioContext = window.AudioContext || window.webkitAudioContext;
    if (!AudioContext) return false;
    state.audioContext = state.audioContext || new AudioContext();
    await state.audioContext.resume();
    return true;
  }

  async function auditionChord(symbol) {
    if (!await ensureAudio()) return;
    const option = optionFor(symbol);
    if (!option) return;
    const start = state.audioContext.currentTime + .008;
    (option.midi_pitches || []).forEach(pitch => schedulePitch(pitch, start, .38, .04));
  }

  function keepPlayheadVisible() {
    const x = state.playheadStep * pixelsPerStep;
    if (x > viewport.scrollLeft + viewport.clientWidth - 38) {
      viewport.scrollLeft = Math.max(0, x - viewport.clientWidth * .25);
    } else if (x < viewport.scrollLeft + 10) {
      viewport.scrollLeft = Math.max(0, x - 10);
    }
  }

  function animate() {
    if (!state.playing || !state.audioContext) return;
    const secondsPerStep = 60 / bpm / 4;
    state.playheadStep = state.playbackStartStep
      + (state.audioContext.currentTime - state.playbackStartTime) / secondsPerStep;
    if (state.playheadStep >= totalSteps) {
      state.playheadStep = totalSteps - .001;
      stopPlayback();
      return;
    }
    updateControls();
    keepPlayheadVisible();
    state.animationFrame = requestAnimationFrame(animate);
  }

  async function startPlayback() {
    if (state.playing) {
      stopPlayback();
      return;
    }
    if (!await ensureAudio()) return;
    if (state.playheadStep >= totalSteps - .01) state.playheadStep = 0;
    const secondsPerStep = 60 / bpm / 4;
    const startTime = state.audioContext.currentTime + .035;
    const startStep = state.playheadStep;
    state.scheduledNodes = [];
    state.symbols.forEach((symbol, index) => {
      const option = optionFor(symbol);
      const chordStart = slots[index].start;
      const chordEnd = chordStart + slots[index].duration;
      if (!option || chordEnd <= startStep) return;
      const soundingStart = Math.max(chordStart, startStep);
      const when = startTime + (soundingStart - startStep) * secondsPerStep;
      const duration = (chordEnd - soundingStart) * secondsPerStep;
      (option.midi_pitches || []).forEach(pitch => schedulePitch(pitch, when, duration, .027));
    });
    melodyNotes.forEach(note => {
      const noteEnd = Number(note.onset) + Number(note.duration);
      if (noteEnd <= startStep) return;
      const soundingStart = Math.max(Number(note.onset), startStep);
      const when = startTime + (soundingStart - startStep) * secondsPerStep;
      const duration = (noteEnd - soundingStart) * secondsPerStep;
      schedulePitch(Number(note.pitch), when, duration, .12);
    });
    state.playbackStartTime = startTime;
    state.playbackStartStep = startStep;
    state.playing = true;
    updateControls();
    state.animationFrame = requestAnimationFrame(animate);
  }

  function undo() {
    if (!state.history.length) return;
    stopPlayback();
    state.future.push(cloneSymbols(state.symbols));
    state.symbols = state.history.pop();
    render();
    commit();
  }

  function redo() {
    if (!state.future.length) return;
    stopPlayback();
    state.history.push(cloneSymbols(state.symbols));
    state.symbols = state.future.pop();
    render();
    commit();
  }

  viewport.onpointerdown = event => {
    if (event.target.closest("select")) return;
    const rect = strip.getBoundingClientRect();
    const x = event.clientX - rect.left;
    state.playheadStep = Math.max(0, Math.min(totalSteps - .001, x / pixelsPerStep));
    stopPlayback();
  };
  root.onkeydown = event => {
    if (event.code === "Space") {
      startPlayback();
      event.preventDefault();
    } else if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "z") {
      event.shiftKey ? redo() : undo();
      event.preventDefault();
    } else if (event.ctrlKey && event.key.toLowerCase() === "y") {
      redo();
      event.preventDefault();
    }
  };
  playButton.onclick = startPlayback;
  returnButton.onclick = () => stopPlayback({reset: true});
  undoButton.onclick = undo;
  redoButton.onclick = redo;
  render();
}
"""


_CHORD_EDITOR = st.components.v2.component(
    "melody_chord_progression_editor",
    html=_HTML,
    css=_CSS,
    js=_JS,
)


def chord_progression_editor(
    symbols: list[str],
    *,
    options: list[dict[str, Any]],
    melody_notes: list[dict[str, Any]],
    slot_duration: int,
    slot_events: list[dict[str, int]] | None = None,
    bars: int,
    bpm: int,
    key: str,
) -> list[str]:
    """Render an editable chord timeline and return the selected symbols."""

    result = _CHORD_EDITOR(
        data={
            "symbols": symbols,
            "options": options,
            "melody_notes": melody_notes,
            "slot_duration": slot_duration,
            "slot_events": slot_events or [],
            "bars": bars,
            "bpm": bpm,
        },
        default={"symbols": symbols},
        key=key,
        on_symbols_change=lambda: None,
        width="stretch",
        height=155,
    )
    value = getattr(result, "symbols", None)
    return [str(symbol) for symbol in value] if isinstance(value, list) else symbols
