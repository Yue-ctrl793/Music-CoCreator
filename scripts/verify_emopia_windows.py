"""Verify exported EMOPIA windows with an independent ABC parser; no model load."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from music21 import chord, converter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report_path = args.directory / "verification.json"
    if report_path.exists():
        parser.error("verification.json already exists; preserve the prior audit")
    failures, checked, songs, contents = [], 0, defaultdict(set), defaultdict(set)
    for split in ("train", "val", "test"):
        with (args.directory / f"{split}.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                checked += 1
                songs[row["song_id"]].add(split)
                contents[row["content_sha256"]].add(split)
                try:
                    if row["split"] != split:
                        raise ValueError("Split field disagrees with filename")
                    abc = "X:1\n" + row["seed_abc"] + row["target_abc"]
                    score = converter.parseData(abc, format="abc")
                    part = score.parts[0]
                    measures = list(part.getElementsByClass("Measure"))
                    if len(measures) != row["seed_bars"] + row["target_bars"]:
                        raise ValueError("Incorrect bar count")
                    if any(abs(float(m.highestTime) - 4) > 1e-6 for m in measures):
                        raise ValueError("Incorrect bar duration")
                    # music21 keeps tied bar fragments separate until stripTies.
                    # Compare sounding events, not the number of written fragments.
                    flattened = score.stripTies().flatten()
                    if any(isinstance(n, chord.Chord) for n in flattened.notes):
                        raise ValueError("Unexpected polyphony")
                    actual = [(round(n.offset * 4), round(n.duration.quarterLength * 4), int(n.pitch.midi))
                              for n in flattened.notes]
                    expected = [(n["onset_step"], n["duration_steps"], n["pitch"]) for n in row["notes"]]
                    if actual != expected:
                        raise ValueError(f"ABC/NoteEvent mismatch: expected {expected}, actual {actual}")
                    if any(a[0] + a[1] > b[0] for a, b in zip(expected, expected[1:])):
                        raise ValueError("Overlapping output NoteEvents")
                except Exception as exc:
                    failures.append({"id": row["id"], "error": str(exc)})
                if checked % 500 == 0:
                    print(f"Verified {checked} windows; failures {len(failures)}", flush=True)
    song_leaks = [s for s, splits in songs.items() if len(splits) > 1]
    content_leaks = [s for s, splits in contents.items() if len(splits) > 1]
    report = {"checked": checked, "failures": failures, "song_leaks": song_leaks,
              "content_leaks": content_leaks,
              "status": "passed" if checked and not (failures or song_leaks or content_leaks) else "failed"}
    report_path.write_text(json.dumps(report, indent=2))
    print(f"{report['status']}: {report_path}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
