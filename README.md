# Music-CoCreator

Music-CoCreator is a prototype for controllable symbolic-music co-creation. A user can write or import a melody seed, audition several continuations, edit the result in a piano roll, add harmony, and move back and forth between melody and chord development.
<p align="center">
  <img src="docs/music-cocreator-interface-1.jpeg"
       alt="Music-CoCreator interface showing the harmony editor and generation controls"
       width="720">
</p>

<p align="center"><em>Prototype interface for developing and revising musical ideas with AI assistance.</em></p>

![Music-CoCreator interface showing the melody editor and generation controls](docs/music-cocreator-interface-2.jpeg)

The project combines interaction design with model adaptation and evaluation. It integrates the pretrained MelodyT5 model through a MIDI-to-ABC adapter, uses transparent music-aware measurements to filter and compare candidates, and includes an experimental post-training pipeline for supervised fine-tuning (SFT), rejection-sampling fine-tuning (RSFT), and direct preference optimization (DPO).

## What this repository contains

- An editable Streamlit interface for melody continuation and melody-to-chord harmonization.
- Conversion between piano-roll `NoteEvent` objects, MIDI, and the ABC representation expected by MelodyT5.
- Multi-candidate sampling, structural validation, key filtering, continuity analysis, and variation-aware reranking.
- Rule-based harmonization with passing- and neighboring-tone handling, borrowed chords, secondary dominants, cadence logic, and chord-function explanations.
- POP909 data preparation with song-level train/validation/test splits, monophony checks, quantization audits, key normalization, and leakage checks.
- Partial-parameter continuation SFT and held-out generation evaluation.
- A preference-data pipeline that builds candidate pools and uses an auditable, music-theory-grounded LLM judge for planned RSFT and DPO experiments.

## Research direction

The current comparison uses four model variants:

| Model | Description |
| --- | --- |
| M0 | Original pretrained MelodyT5 baseline |
| M1 | Continuation SFT on seed-continuation pairs |
| M2 | M1 followed by RSFT on judge-selected continuations |
| M3 | M1 followed by DPO on chosen-rejected continuation pairs |

M1 and the supporting evaluation pipeline are implemented. The preference-pool and judge-calibration code for M2 and M3 is included; the final RSFT/DPO experiments are ongoing. An early blind M0-M1 pilot did not show a clear advantage, which motivated the preference-based stage rather than treating lower training loss as sufficient evidence of better music.

## Architecture

```text
editable notes / MIDI
        |
        v
NoteEvent model <-> ABC codec <-> MelodyT5
        |                         |
        |                         v
        |                  candidate samples
        |                         |
        +---- validation, filtering, and reranking
                                  |
                                  v
                       editable piano-roll result
                                  |
                                  +---- rule-based harmony
                                  +---- MIDI export
```

The LLM judge does not receive an existing overall score. It receives symbolic note events, ABC, and independent measurements such as motif continuity, rhythm, pitch-class use, boundary motion, register, repetition, key adherence, rests, and sounding coverage. Pairwise decisions are repeated with the A/B order reversed so that inconsistent or low-confidence comparisons can be excluded from preference training.

## Repository map

```text
pocs/melodyt5/     MelodyT5 runtime, adapters, interface, harmony, and training utilities
src/study/         symbolic-music data model, continuity analysis, editors, and workflow state
scripts/           data preparation, SFT, evaluation, preference-pool, and judge scripts
tests/             focused unit and regression tests
configs/           interface and study configuration
docs/              notes on data preparation and preference-judge calibration
```

Datasets, checkpoints, generated outputs, participant data, and API credentials are intentionally excluded.

## Local setup

Python 3.12 is recommended. The setup script creates an isolated environment, downloads the official MelodyT5 source, and retrieves its pretrained checkpoint (approximately 1.36 GB):

```bash
git clone https://github.com/Yue-ctrl793/Music-CoCreator.git
cd Music-CoCreator
./scripts/setup_melodyt5_poc.sh
```

Run the prototype:

```bash
./scripts/run_melodyt5_poc.sh
```

Run the lightweight tests after setup:

```bash
./.venv-melodyt5/bin/python -m unittest discover -s tests -v
```

Training and evaluation scripts expect locally prepared data and write their outputs under ignored `data/` and `runs/` directories. See `docs/pop909_m1_preparation.md` and `docs/melodyt5_preference_judge.md` for the relevant workflows.

## External components and data

This repository contains original integration, interface, evaluation, and training code developed for the Music-CoCreator project. It does not redistribute MelodyT5 source code, pretrained weights, POP909, or EMOPIA+. The setup script obtains MelodyT5 from its original repository, where its own license applies. Dataset users are responsible for following the source datasets' terms.

## Project status

This is an ongoing capstone project and a portfolio snapshot rather than a packaged production application. Interfaces and experiment scripts may change as the post-training comparison and human evaluation are completed.

