"""A dependency-free graphical piano-roll editor for Streamlit."""

from __future__ import annotations

from typing import Any

import streamlit as st


_HTML = """
<div class="piano-roll-root" tabindex="0">
  <div class="roll-toolbar">
    <span>Click grid to add · drag notes or their edges to edit · Delete/Backspace removes the selected note · timeline sets playback start</span>
    <div class="transport-actions">
      <button type="button" class="play-toggle">Play</button>
      <button type="button" class="return-start">Return</button>
      <span class="transport-position">1.1</span>
    </div>
    <div class="toolbar-actions">
      <button type="button" class="undo-edit" disabled>Undo</button>
      <button type="button" class="redo-edit" disabled>Redo</button>
      <button type="button" class="clear-roll">Clear all notes</button>
    </div>
  </div>
  <div class="roll-viewport">
    <div class="roll-canvas">
      <div class="pitch-labels" aria-hidden="true"></div>
      <svg class="piano-roll" role="application" aria-label="Editable piano roll"></svg>
    </div>
  </div>
</div>
"""

_CSS = """
.piano-roll-root {
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  box-sizing: border-box;
  color: var(--st-text-color, #0f172a);
  font-family: var(--st-font, ui-sans-serif, system-ui, sans-serif);
  outline: none;
  --roll-paper: #f8fafc;
  --roll-alt: #eef2f7;
  --roll-rule: #e2e8f0;
  --roll-beat: #94a3b8;
  --roll-bar: #64748b;
  --roll-label: #475569;
  --roll-note: #f05a4f;
  --roll-note-selected: #e4493f;
  --roll-note-edge: #c2413b;
}
.piano-roll-root:focus-visible {
  outline: 2px solid #f05a4f;
  outline-offset: 3px;
  border-radius: 10px;
}
.roll-toolbar {
  min-height: 38px;
  display: grid;
  grid-template-columns: auto 1fr auto;
  align-items: center;
  gap: 8px 12px;
  color: var(--roll-label);
  font-size: 13px;
  padding: 0 2px 8px;
}
.roll-toolbar > span { grid-column: 1 / -1; line-height: 1.35; }
.transport-actions { grid-column: 1; }
.toolbar-actions { grid-column: 3; }
.toolbar-actions, .transport-actions { display: flex; align-items: center; gap: 8px; }
.transport-position {
  min-width: 3.4rem;
  color: var(--roll-label);
  font-variant-numeric: tabular-nums;
  text-align: center;
}
.roll-toolbar button {
  border: 1px solid var(--roll-bar);
  border-radius: 3px;
  background: var(--roll-paper);
  color: var(--roll-label);
  padding: 6px 10px;
  font: inherit;
  cursor: pointer;
  white-space: nowrap;
}
.roll-toolbar button:hover { background: var(--roll-alt); border-color: var(--roll-label); }
.roll-toolbar button:disabled {
  cursor: not-allowed;
  opacity: .48;
  background: var(--roll-paper);
}
.roll-viewport {
  width: 100%;
  flex: 1;
  min-height: 0;
  overflow: auto;
  border: 1px solid var(--roll-bar);
  border-radius: 3px;
  background: var(--roll-paper);
}
.roll-canvas {
  position: relative;
  isolation: isolate;
}
.piano-roll {
  position: absolute;
  inset: 0;
  display: block;
  min-width: 980px;
  user-select: none;
  touch-action: none;
}
.pitch-labels {
  position: sticky;
  left: 0;
  z-index: 4;
  width: 66px;
  background: var(--roll-paper);
  border-right: 2px solid var(--roll-bar);
  pointer-events: none;
  box-sizing: border-box;
}
.pitch-label-corner {
  position: absolute;
  inset: 0 0 auto 0;
  height: 38px;
  background: var(--roll-alt);
  border-bottom: 1px solid var(--roll-rule);
  box-sizing: border-box;
}
.pitch-label {
  position: absolute;
  left: 0;
  right: 0;
  height: 17px;
  padding: 2px 8px 0 0;
  color: var(--roll-label);
  font-size: 11px;
  font-weight: 500;
  text-align: right;
  background: var(--roll-paper);
  border-bottom: 1px solid var(--roll-rule);
  box-sizing: border-box;
}
.pitch-label.dark { background: var(--roll-alt); }
.pitch-label.tonic { font-weight: 700; }
.playhead {
  pointer-events: none;
  filter: drop-shadow(0 1px 2px rgba(216, 91, 63, .28));
}
.playhead-hit {
  cursor: ew-resize;
  pointer-events: stroke;
}
.timeline-ruler { cursor: crosshair; }
.note-body { cursor: grab; }
.note-body:active { cursor: grabbing; }
.note-handle { cursor: ew-resize; }
@media (max-width: 520px) {
  .roll-toolbar { grid-template-columns: minmax(0, 1fr); }
  .transport-actions, .toolbar-actions { grid-column: 1; }
  .transport-actions { justify-content: flex-start; }
  .toolbar-actions { max-width: 100%; overflow-x: auto; padding-bottom: 2px; }
}
"""

_JS = r"""
const instances = new WeakMap();
const SVG_NS = "http://www.w3.org/2000/svg";

function svgNode(name, attrs = {}) {
  const node = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attrs)) {
    node.setAttribute(key, String(value));
  }
  return node;
}

function safeNotes(raw, totalSteps, minPitch, maxPitch) {
  if (!Array.isArray(raw)) return [];
  return raw.map((note, index) => {
    const onset = Math.max(0, Math.min(totalSteps - 1, Math.round(Number(note.onset) || 0)));
    const duration = Math.max(1, Math.min(totalSteps - onset, Math.round(Number(note.duration) || 1)));
    const pitch = Math.max(minPitch, Math.min(maxPitch, Math.round(Number(note.pitch) || 60)));
    return {
      id: String(note.id || `note-${Date.now()}-${index}`),
      onset,
      duration,
      pitch,
      velocity: Math.max(1, Math.min(127, Math.round(Number(note.velocity) || 82))),
    };
  });
}

function noteName(pitch) {
  const names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
  return `${names[pitch % 12]}${Math.floor(pitch / 12) - 1}`;
}

function componentPoint(svg, event) {
  const point = svg.createSVGPoint();
  point.x = event.clientX;
  point.y = event.clientY;
  const matrix = svg.getScreenCTM();
  return matrix ? point.matrixTransform(matrix.inverse()) : point;
}

export default function(component) {
  const { parentElement, data, setStateValue } = component;
  const root = parentElement.querySelector(".piano-roll-root");
  const svg = parentElement.querySelector(".piano-roll");
  const canvas = parentElement.querySelector(".roll-canvas");
  const pitchLabels = parentElement.querySelector(".pitch-labels");
  const viewport = parentElement.querySelector(".roll-viewport");
  const clearButton = parentElement.querySelector(".clear-roll");
  const playButton = parentElement.querySelector(".play-toggle");
  const returnButton = parentElement.querySelector(".return-start");
  const positionLabel = parentElement.querySelector(".transport-position");
  const undoButton = parentElement.querySelector(".undo-edit");
  const redoButton = parentElement.querySelector(".redo-edit");
  if (
    !root || !svg || !canvas || !pitchLabels || !viewport
    || !clearButton || !playButton || !returnButton || !positionLabel
    || !undoButton || !redoButton
  ) return;

  const config = {
    bars: Number(data?.bars || 2),
    stepsPerBar: Number(data?.steps_per_bar || 16),
    minPitch: Number(data?.min_pitch || 48),
    maxPitch: Number(data?.max_pitch || 84),
    rowHeight: 17,
    stepWidth: 28,
    keyWidth: 66,
    rulerHeight: 38,
    bpm: Number(data?.bpm || 112),
  };
  const researchLab = data?.theme === "research_lab";
  const palette = researchLab ? {
    paper: "#F2EBDD",
    alternate: "#E9E0CF",
    rule: "#D4C9B6",
    beat: "#9C9B8F",
    bar: "#527568",
    label: "#33433D",
    note: "#D85B3F",
    noteSelected: "#B8442D",
    noteEdge: "#8D321F",
    handle: "#F6CFB8",
  } : {
    paper: "#f8fafc",
    alternate: "#eef2f7",
    rule: "#e2e8f0",
    beat: "#94a3b8",
    bar: "#64748b",
    label: "#475569",
    note: "#f05a4f",
    noteSelected: "#e4493f",
    noteEdge: "#c2413b",
    handle: "#fecaca",
  };
  root.style.setProperty("--roll-paper", palette.paper);
  root.style.setProperty("--roll-alt", palette.alternate);
  root.style.setProperty("--roll-rule", palette.rule);
  root.style.setProperty("--roll-beat", palette.beat);
  root.style.setProperty("--roll-bar", palette.bar);
  root.style.setProperty("--roll-label", palette.label);
  root.style.setProperty("--roll-note", palette.note);
  root.style.setProperty("--roll-note-selected", palette.noteSelected);
  root.style.setProperty("--roll-note-edge", palette.noteEdge);
  config.totalSteps = config.bars * config.stepsPerBar;
  config.pitchCount = config.maxPitch - config.minPitch + 1;
  config.width = config.keyWidth + config.totalSteps * config.stepWidth;
  config.height = config.rulerHeight + config.pitchCount * config.rowHeight;
  const scrollKey = `melody-piano-roll:${String(data?.view_id || "default")}`;

  let state = instances.get(parentElement);
  if (!state) {
    let savedScroll = {left: 0, top: 0};
    try {
      savedScroll = JSON.parse(sessionStorage.getItem(scrollKey) || "null") || savedScroll;
    } catch (_error) {}
    state = {
      notes: [],
      selectedId: null,
      drag: null,
      incomingSignature: "",
      suppressIncoming: false,
      scrollLeft: Number(savedScroll.left) || 0,
      scrollTop: Number(savedScroll.top) || 0,
      playheadStep: 0,
      playing: false,
      audioContext: null,
      scheduledNodes: [],
      animationFrame: null,
      playbackStartTime: 0,
      playbackStartStep: 0,
      playheadNode: null,
      playheadHitNode: null,
      playheadCapNode: null,
      seekingPointerId: null,
      history: [],
      future: [],
    };
    instances.set(parentElement, state);
  }
  const incoming = safeNotes(data?.notes, config.totalSteps, config.minPitch, config.maxPitch);
  const playbackNotes = safeNotes(
    data?.playback_notes,
    config.totalSteps,
    config.minPitch,
    config.maxPitch,
  );
  const incomingSignature = JSON.stringify(incoming);
  if (!state.drag && incomingSignature !== state.incomingSignature) {
    state.notes = incoming;
    state.incomingSignature = incomingSignature;
    if (!state.notes.some(note => note.id === state.selectedId)) state.selectedId = null;
  }

  svg.setAttribute("viewBox", `0 0 ${config.width} ${config.height}`);
  svg.setAttribute("width", String(config.width));
  svg.setAttribute("height", String(config.height));
  canvas.style.width = `${config.width}px`;
  canvas.style.height = `${config.height}px`;
  pitchLabels.style.height = `${config.height}px`;

  function cloneNotes(notes = state.notes) {
    return notes.map(note => ({...note}));
  }

  function pushHistory() {
    state.history.push(cloneNotes());
    if (state.history.length > 80) state.history.shift();
    state.future = [];
  }

  function commit() {
    state.notes = safeNotes(state.notes, config.totalSteps, config.minPitch, config.maxPitch);
    state.incomingSignature = JSON.stringify(state.notes);
    setStateValue("notes", state.notes);
  }

  function formatPosition(step) {
    const bounded = Math.max(0, Math.min(config.totalSteps - 1, Math.floor(step)));
    const bar = Math.floor(bounded / config.stepsPerBar) + 1;
    const beat = Math.floor((bounded % config.stepsPerBar) / 4) + 1;
    const subdivision = bounded % 4;
    return subdivision ? `${bar}.${beat}.${subdivision + 1}` : `${bar}.${beat}`;
  }

  function updateTransportUI() {
    playButton.textContent = state.playing ? "Stop" : "Play";
    playButton.disabled = state.notes.length === 0 && playbackNotes.length === 0;
    undoButton.disabled = state.history.length === 0;
    redoButton.disabled = state.future.length === 0;
    clearButton.disabled = state.notes.length === 0;
    positionLabel.textContent = formatPosition(state.playheadStep);
    if (state.playheadNode) {
      const x = config.keyWidth + state.playheadStep * config.stepWidth;
      state.playheadNode.setAttribute("x1", String(x));
      state.playheadNode.setAttribute("x2", String(x));
      if (state.playheadHitNode) {
        state.playheadHitNode.setAttribute("x1", String(x));
        state.playheadHitNode.setAttribute("x2", String(x));
      }
      if (state.playheadCapNode) {
        state.playheadCapNode.setAttribute(
          "points",
          `${x - 6},2 ${x + 6},2 ${x},11`,
        );
      }
    }
  }

  function stopPlayback({keepPosition = true} = {}) {
    for (const node of state.scheduledNodes) {
      try { node.stop(); } catch (_error) {}
    }
    state.scheduledNodes = [];
    if (state.animationFrame) cancelAnimationFrame(state.animationFrame);
    state.animationFrame = null;
    state.playing = false;
    if (!keepPosition) state.playheadStep = 0;
    updateTransportUI();
  }

  function keepPlayheadVisible() {
    const x = config.keyWidth + state.playheadStep * config.stepWidth;
    const left = viewport.scrollLeft;
    const right = left + viewport.clientWidth;
    if (x > right - 42) viewport.scrollLeft = Math.max(0, x - viewport.clientWidth * .28);
    if (x < left + config.keyWidth) viewport.scrollLeft = Math.max(0, x - config.keyWidth);
  }

  function animatePlayhead() {
    if (!state.playing || !state.audioContext) return;
    const secondsPerStep = 60 / config.bpm / 4;
    const elapsed = Math.max(0, state.audioContext.currentTime - state.playbackStartTime);
    state.playheadStep = state.playbackStartStep + elapsed / secondsPerStep;
    if (state.playheadStep >= config.totalSteps) {
      state.playheadStep = config.totalSteps - .001;
      stopPlayback();
      return;
    }
    updateTransportUI();
    keepPlayheadVisible();
    state.animationFrame = requestAnimationFrame(animatePlayhead);
  }

  function schedulePianoPitch(pitch, when, duration, velocity = 82) {
    const end = when + Math.max(.04, duration);
    const attackEnd = Math.min(end - .006, when + .01);
    const releaseStart = Math.max(attackEnd + .004, end - .06);
    const amplitude = Math.max(.025, Math.min(.19, Number(velocity) / 127 * .19));
    const envelope = state.audioContext.createGain();
    envelope.gain.setValueAtTime(.0001, when);
    envelope.gain.exponentialRampToValueAtTime(amplitude, attackEnd);
    const decay = Math.max(.012, amplitude * Math.exp(-2 * (releaseStart - when) / Math.max(.04, duration)));
    envelope.gain.exponentialRampToValueAtTime(decay, releaseStart);
    envelope.gain.exponentialRampToValueAtTime(.0001, end);
    envelope.connect(state.audioContext.destination);

    const fundamental = 440 * Math.pow(2, (pitch - 69) / 12);
    [[1, 1], [2, .28], [3, .10]].forEach(([multiple, level]) => {
      const oscillator = state.audioContext.createOscillator();
      const partialGain = state.audioContext.createGain();
      oscillator.type = "sine";
      oscillator.frequency.value = fundamental * multiple;
      partialGain.gain.value = level;
      oscillator.connect(partialGain).connect(envelope);
      oscillator.start(when);
      oscillator.stop(end + .01);
      state.scheduledNodes.push(oscillator);
    });
  }

  async function startPlayback() {
    if (!state.notes.length && !playbackNotes.length) return;
    if (state.playing) {
      stopPlayback();
      return;
    }
    const AudioContext = window.AudioContext || window.webkitAudioContext;
    if (!AudioContext) return;
    state.audioContext = state.audioContext || new AudioContext();
    await state.audioContext.resume();
    if (state.playheadStep >= config.totalSteps - .01) state.playheadStep = 0;
    const secondsPerStep = 60 / config.bpm / 4;
    const startTime = state.audioContext.currentTime + .035;
    const startStep = state.playheadStep;
    state.scheduledNodes = [];
    for (const note of state.notes) {
      const noteEnd = note.onset + note.duration;
      if (noteEnd <= startStep) continue;
      const soundingStart = Math.max(note.onset, startStep);
      const when = startTime + (soundingStart - startStep) * secondsPerStep;
      const duration = (noteEnd - soundingStart) * secondsPerStep;
      schedulePianoPitch(note.pitch, when, duration, note.velocity);
    }
    for (const note of playbackNotes) {
      const noteEnd = note.onset + note.duration;
      if (noteEnd <= startStep) continue;
      const soundingStart = Math.max(note.onset, startStep);
      const when = startTime + (soundingStart - startStep) * secondsPerStep;
      const duration = (noteEnd - soundingStart) * secondsPerStep;
      schedulePianoPitch(note.pitch, when, duration, Math.min(note.velocity, 46));
    }
    state.playbackStartTime = startTime;
    state.playbackStartStep = startStep;
    state.playing = true;
    updateTransportUI();
    state.animationFrame = requestAnimationFrame(animatePlayhead);
  }

  async function auditionPitch(pitch) {
    const AudioContext = window.AudioContext || window.webkitAudioContext;
    if (!AudioContext) return;
    state.audioContext = state.audioContext || new AudioContext();
    await state.audioContext.resume();
    const start = state.audioContext.currentTime + .008;
    schedulePianoPitch(pitch, start, .32, 82);
  }

  function renderPitchLabels() {
    pitchLabels.replaceChildren();
    const corner = document.createElement("div");
    corner.className = "pitch-label-corner";
    pitchLabels.appendChild(corner);
    for (let pitch = config.maxPitch; pitch >= config.minPitch; pitch -= 1) {
      const label = document.createElement("div");
      const pitchClass = pitch % 12;
      label.className = [
        "pitch-label",
        [1, 3, 6, 8, 10].includes(pitchClass) ? "dark" : "",
        pitchClass === 0 ? "tonic" : "",
      ].filter(Boolean).join(" ");
      label.style.top = `${config.rulerHeight + (config.maxPitch - pitch) * config.rowHeight}px`;
      label.textContent = noteName(pitch);
      pitchLabels.appendChild(label);
    }
  }

  function render() {
    svg.replaceChildren();
    svg.appendChild(svgNode("rect", {
      x: 0, y: 0, width: config.width, height: config.height, fill: palette.paper,
    }));

    for (let pitch = config.maxPitch; pitch >= config.minPitch; pitch -= 1) {
      const row = config.maxPitch - pitch;
      const y = config.rulerHeight + row * config.rowHeight;
      const pitchClass = pitch % 12;
      const darkKey = [1, 3, 6, 8, 10].includes(pitchClass);
      svg.appendChild(svgNode("rect", {
        x: 0,
        y,
        width: config.width,
        height: config.rowHeight,
        fill: darkKey ? palette.alternate : palette.paper,
      }));
      svg.appendChild(svgNode("line", {
        x1: 0, y1: y + config.rowHeight, x2: config.width, y2: y + config.rowHeight,
        stroke: palette.rule, "stroke-width": 1,
      }));
    }

    svg.appendChild(svgNode("rect", {
      x: 0, y: 0, width: config.keyWidth, height: config.rulerHeight,
      fill: palette.alternate,
    }));
    svg.appendChild(svgNode("rect", {
      x: config.keyWidth,
      y: 0,
      width: config.totalSteps * config.stepWidth,
      height: config.rulerHeight,
      fill: palette.alternate,
      class: "timeline-ruler",
      "data-seek": "true",
    }));
    svg.appendChild(svgNode("line", {
      x1: config.keyWidth,
      y1: config.rulerHeight,
      x2: config.width,
      y2: config.rulerHeight,
      stroke: palette.bar,
      "stroke-width": 1.5,
      "pointer-events": "none",
    }));
    for (let step = 0; step <= config.totalSteps; step += 1) {
      const x = config.keyWidth + step * config.stepWidth;
      const isBar = step % config.stepsPerBar === 0;
      const isBeat = step % 4 === 0;
      svg.appendChild(svgNode("line", {
        x1: x,
        y1: 0,
        x2: x,
        y2: config.height,
        stroke: isBar ? palette.bar : (isBeat ? palette.beat : palette.rule),
        "stroke-width": isBar ? 2 : 1,
      }));
      if (step < config.totalSteps && isBeat) {
        const bar = Math.floor(step / config.stepsPerBar) + 1;
        const beat = Math.floor((step % config.stepsPerBar) / 4) + 1;
        const label = svgNode("text", {
          x: x + 5, y: 18, fill: palette.label, "font-size": 11, "font-weight": 600,
        });
        label.textContent = `${bar}.${beat}`;
        svg.appendChild(label);
      }
    }
    svg.appendChild(svgNode("line", {
      x1: config.keyWidth, y1: 0, x2: config.keyWidth, y2: config.height,
      stroke: palette.bar, "stroke-width": 2,
    }));

    for (const note of state.notes) {
      const x = config.keyWidth + note.onset * config.stepWidth + 1;
      const y = config.rulerHeight + (config.maxPitch - note.pitch) * config.rowHeight + 2;
      const width = Math.max(8, note.duration * config.stepWidth - 2);
      const selected = note.id === state.selectedId;
      const group = svgNode("g", {"data-note-id": note.id});
      const body = svgNode("rect", {
        x, y, width, height: config.rowHeight - 4, rx: 4,
        fill: selected ? palette.noteSelected : palette.note,
        stroke: selected ? palette.noteEdge : palette.noteEdge,
        "stroke-width": selected ? 2 : 1,
        class: "note-body",
        "data-note-id": note.id,
      });
      const title = svgNode("title");
      title.textContent = `${noteName(note.pitch)} · step ${note.onset + 1} · length ${note.duration}`;
      body.appendChild(title);
      group.appendChild(body);
      group.appendChild(svgNode("rect", {
        x,
        y: y + 2,
        width: 7,
        height: config.rowHeight - 8,
        rx: 2,
        fill: selected ? palette.paper : palette.handle,
        opacity: .95,
        class: "note-handle note-handle-left",
        "data-note-id": note.id,
        "data-resize": "left",
      }));
      group.appendChild(svgNode("rect", {
        x: x + width - 7,
        y: y + 2,
        width: 7,
        height: config.rowHeight - 8,
        rx: 2,
        fill: selected ? palette.paper : palette.handle,
        opacity: .95,
        class: "note-handle note-handle-right",
        "data-note-id": note.id,
        "data-resize": "right",
      }));
      svg.appendChild(group);
    }
    state.playheadHitNode = svgNode("line", {
      x1: config.keyWidth,
      y1: 0,
      x2: config.keyWidth,
      y2: config.height,
      stroke: "transparent",
      "stroke-width": 16,
      class: "playhead-hit",
      "data-seek": "true",
    });
    svg.appendChild(state.playheadHitNode);
    state.playheadNode = svgNode("line", {
      x1: config.keyWidth,
      y1: 0,
      x2: config.keyWidth,
      y2: config.height,
      stroke: palette.note,
      "stroke-width": 2.5,
      class: "playhead",
    });
    svg.appendChild(state.playheadNode);
    state.playheadCapNode = svgNode("polygon", {
      points: `${config.keyWidth - 6},2 ${config.keyWidth + 6},2 ${config.keyWidth},11`,
      fill: palette.note,
      "pointer-events": "none",
    });
    svg.appendChild(state.playheadCapNode);
    updateTransportUI();
  }

  function deleteSelected() {
    if (!state.selectedId) return;
    pushHistory();
    state.notes = state.notes.filter(note => note.id !== state.selectedId);
    state.selectedId = null;
    render();
    commit();
  }

  function undo() {
    if (!state.history.length) return;
    stopPlayback();
    state.future.push(cloneNotes());
    state.notes = state.history.pop();
    state.selectedId = null;
    render();
    commit();
  }

  function redo() {
    if (!state.future.length) return;
    stopPlayback();
    state.history.push(cloneNotes());
    state.notes = state.future.pop();
    state.selectedId = null;
    render();
    commit();
  }

  function seekFromPoint(point) {
    stopPlayback();
    state.playheadStep = Math.max(
      0,
      Math.min(config.totalSteps - .001, (point.x - config.keyWidth) / config.stepWidth),
    );
    updateTransportUI();
  }

  svg.onpointerdown = event => {
    root.focus();
    const target = event.target.closest?.("[data-note-id]");
    const seekTarget = event.target.closest?.("[data-seek='true']");
    const point = componentPoint(svg, event);
    if (point.x >= config.keyWidth && (point.y < config.rulerHeight || seekTarget)) {
      state.seekingPointerId = event.pointerId;
      seekFromPoint(point);
      svg.setPointerCapture(event.pointerId);
      event.preventDefault();
      return;
    }
    stopPlayback();
    if (target) {
      const note = state.notes.find(item => item.id === target.dataset.noteId);
      if (!note) return;
      state.selectedId = note.id;
      state.drag = {
        pointerId: event.pointerId,
        mode: target.dataset.resize ? `resize-${target.dataset.resize}` : "move",
        point,
        original: {...note},
        historyCaptured: false,
      };
      auditionPitch(note.pitch);
      svg.setPointerCapture(event.pointerId);
      render();
      event.preventDefault();
      return;
    }
    if (point.x < config.keyWidth || point.y < config.rulerHeight) return;
    const onset = Math.max(
      0,
      Math.min(config.totalSteps - 1, Math.floor((point.x - config.keyWidth) / config.stepWidth)),
    );
    const row = Math.max(
      0,
      Math.min(config.pitchCount - 1, Math.floor((point.y - config.rulerHeight) / config.rowHeight)),
    );
    const pitch = config.maxPitch - row;
    const duration = Math.min(4, config.totalSteps - onset);
    const id = `note-${Date.now()}-${Math.random().toString(16).slice(2)}`;
    pushHistory();
    state.notes.push({id, onset, duration, pitch, velocity: 82});
    state.selectedId = id;
    auditionPitch(pitch);
    render();
    commit();
    event.preventDefault();
  };

  svg.onpointermove = event => {
    if (state.seekingPointerId === event.pointerId) {
      seekFromPoint(componentPoint(svg, event));
      event.preventDefault();
      return;
    }
    if (!state.drag || state.drag.pointerId !== event.pointerId) return;
    const point = componentPoint(svg, event);
    const note = state.notes.find(item => item.id === state.selectedId);
    if (!note) return;
    if (!state.drag.historyCaptured) {
      pushHistory();
      state.drag.historyCaptured = true;
    }
    if (state.drag.mode === "move") {
      const deltaSteps = Math.round((point.x - state.drag.point.x) / config.stepWidth);
      const deltaRows = Math.round((point.y - state.drag.point.y) / config.rowHeight);
      note.onset = Math.max(
        0,
        Math.min(config.totalSteps - note.duration, state.drag.original.onset + deltaSteps),
      );
      note.pitch = Math.max(
        config.minPitch,
        Math.min(config.maxPitch, state.drag.original.pitch - deltaRows),
      );
    } else if (state.drag.mode === "resize-left") {
      const originalEnd = state.drag.original.onset + state.drag.original.duration;
      const leftStep = Math.round((point.x - config.keyWidth) / config.stepWidth);
      note.onset = Math.max(0, Math.min(originalEnd - 1, leftStep));
      note.duration = originalEnd - note.onset;
    } else {
      const rightStep = Math.round((point.x - config.keyWidth) / config.stepWidth);
      note.duration = Math.max(1, Math.min(config.totalSteps - note.onset, rightStep - note.onset));
    }
    render();
    event.preventDefault();
  };

  svg.onpointerup = event => {
    if (state.seekingPointerId === event.pointerId) {
      state.seekingPointerId = null;
      if (svg.hasPointerCapture(event.pointerId)) svg.releasePointerCapture(event.pointerId);
      event.preventDefault();
      return;
    }
    if (!state.drag || state.drag.pointerId !== event.pointerId) return;
    state.drag = null;
    if (svg.hasPointerCapture(event.pointerId)) svg.releasePointerCapture(event.pointerId);
    render();
    commit();
    event.preventDefault();
  };
  svg.onpointercancel = event => {
    if (state.seekingPointerId === event.pointerId) state.seekingPointerId = null;
    if (state.drag?.pointerId === event.pointerId) state.drag = null;
  };
  svg.oncontextmenu = event => {
    const target = event.target.closest?.("[data-note-id]");
    if (!target) return;
    state.selectedId = target.dataset.noteId;
    deleteSelected();
    event.preventDefault();
  };
  root.onkeydown = event => {
    if (event.key === "Delete" || event.key === "Backspace") {
      deleteSelected();
      event.preventDefault();
    } else if (event.code === "Space") {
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
  undoButton.onclick = undo;
  redoButton.onclick = redo;
  clearButton.onclick = () => {
    if (!state.notes.length) return;
    stopPlayback({keepPosition: false});
    pushHistory();
    state.notes = [];
    state.selectedId = null;
    render();
    commit();
  };
  playButton.onclick = startPlayback;
  returnButton.onclick = () => {
    stopPlayback({keepPosition: false});
    keepPlayheadVisible();
  };
  viewport.onscroll = () => {
    state.scrollLeft = viewport.scrollLeft;
    state.scrollTop = viewport.scrollTop;
    try {
      sessionStorage.setItem(
        scrollKey,
        JSON.stringify({left: state.scrollLeft, top: state.scrollTop}),
      );
    } catch (_error) {}
  };

  renderPitchLabels();
  render();
  requestAnimationFrame(() => {
    viewport.scrollLeft = state.scrollLeft;
    viewport.scrollTop = state.scrollTop;
  });
}
"""


_PIANO_ROLL = st.components.v2.component(
    "melody_piano_roll_editor",
    html=_HTML,
    css=_CSS,
    js=_JS,
)


def sanitize_piano_roll_notes(
    records: list[dict[str, Any]],
    *,
    bars: int,
    steps_per_bar: int,
    min_pitch: int,
    max_pitch: int,
) -> list[dict[str, int | str]]:
    """Normalize browser payloads and discard notes outside the active roll."""

    total_steps = max(1, int(bars) * int(steps_per_bar))
    sanitized: list[dict[str, int | str]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        try:
            onset = int(record.get("onset", 0))
            duration = int(record.get("duration", 1))
            pitch = int(record.get("pitch", 60))
            velocity = int(record.get("velocity", 82))
        except (TypeError, ValueError):
            continue
        # Streamlit can briefly return the previous component value after the
        # roll becomes shorter. Those stale notes should be cropped, not moved
        # onto the final sixteenth-note slot.
        if onset >= total_steps or duration <= 0:
            continue
        onset = max(0, onset)
        duration = min(duration, total_steps - onset)
        if duration <= 0:
            continue
        sanitized.append(
            {
                "id": str(record.get("id") or f"note-{index}"),
                "onset": onset,
                "duration": duration,
                "pitch": max(min_pitch, min(max_pitch, pitch)),
                "velocity": max(1, min(127, velocity)),
            }
        )
    return sanitized


def piano_roll_editor(
    notes: list[dict[str, Any]],
    *,
    key: str,
    bars: int = 2,
    steps_per_bar: int = 16,
    min_pitch: int = 48,
    max_pitch: int = 84,
    bpm: int = 112,
    theme: str = "default",
    playback_notes: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Render the editor and return its current note records."""
    safe_input = sanitize_piano_roll_notes(
        notes,
        bars=bars,
        steps_per_bar=steps_per_bar,
        min_pitch=min_pitch,
        max_pitch=max_pitch,
    )
    safe_playback = sanitize_piano_roll_notes(
        playback_notes or [],
        bars=bars,
        steps_per_bar=steps_per_bar,
        min_pitch=min_pitch,
        max_pitch=max_pitch,
    )
    result = _PIANO_ROLL(
        data={
            "notes": safe_input,
            "playback_notes": safe_playback,
            "bars": bars,
            "steps_per_bar": steps_per_bar,
            "min_pitch": min_pitch,
            "max_pitch": max_pitch,
            "theme": theme,
            "view_id": key,
            "bpm": bpm,
        },
        default={"notes": safe_input},
        key=key,
        on_notes_change=lambda: None,
        width="stretch",
        height=700,
    )
    value = getattr(result, "notes", None)
    returned = list(value) if isinstance(value, list) else safe_input
    return sanitize_piano_roll_notes(
        returned,
        bars=bars,
        steps_per_bar=steps_per_bar,
        min_pitch=min_pitch,
        max_pitch=max_pitch,
    )
