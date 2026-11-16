"""Thin runtime wrapper around the official MelodyT5 implementation."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import re
import sys
from typing import Iterator

from . import sampling_compat


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class MelodyT5PocError(RuntimeError):
    """A setup, loading, or generation failure in the isolated POC."""


def check_next_bar(prefix: str, accepted: str, proposed: str, expected_bars: int):
    """Validate before committing a patch; do not alter its musical content."""
    from .training_validation import validate_abc
    validate_abc("X:1\n" + prefix.strip() + "\n" + accepted + proposed, expected_bars)


def check_continuation_activity(prefix, accepted, proposed, seed_bars, final=False):
    """Light activity guard: allow rests without accepting mostly empty music."""
    from music21 import converter
    score = converter.parseData("X:1\n" + prefix.strip() + "\n" + accepted + proposed, format="abc")
    part = list(score.parts)[0] if list(score.parts) else score
    measures = list(part.getElementsByClass("Measure"))[seed_bars:]
    sounding = [sum(float(n.quarterLength) for n in m.recurse().notes) for m in measures]
    if len(sounding) >= 2 and sounding[-2:] == [0, 0]:
        raise ValueError("Two consecutive fully silent continuation bars")
    if final:
        coverage = sum(sounding) / (4 * len(measures)) if measures else 0
        count = sum(len(list(m.recurse().notes)) for m in measures)
        if coverage < .25 and count <= len(measures):
            raise ValueError("Extremely sparse continuation: coverage below 25% and at most one note per bar")
        if sum(t == 0 for t in sounding) > len(measures) / 2:
            raise ValueError("More than half of continuation bars are fully silent")


@dataclass(frozen=True)
class MelodyT5Settings:
    vendor_dir: Path = PROJECT_ROOT / "pocs/melodyt5/vendor/melodyt5"
    weights_path: Path = PROJECT_ROOT / "pocs/melodyt5/weights/weights.pth"
    device: str = "auto"


class MelodyT5Engine:
    def __init__(self, settings: MelodyT5Settings | None = None) -> None:
        self.settings = settings or MelodyT5Settings()
        self._model = None
        self._patchilizer = None
        self._torch = None
        self._device = None

    @property
    def device_name(self) -> str:
        self._ensure_loaded()
        return str(self._device)

    def generate(
        self,
        prompt_text: str,
        *,
        target_bars: int,
        seed: int = 7,
        top_p: float = 0.8,
        top_k: int = 8,
        temperature: float = 2.0,
        task: str = "generation",
        trace: list | None = None,
        enforce_bar_duration: bool = False,
        max_bar_attempts: int = 5,
    ) -> str:
        if target_bars <= 0 or target_bars > 16:
            raise ValueError("target_bars must be between 1 and 16")
        if task == "generation" and target_bars not in {2, 4, 6, 8, 16}:
            raise ValueError("generation target_bars must be 2, 4, 6, 8, or 16")
        self._ensure_loaded()
        input_abc, output_prefix = split_prompt(prompt_text, expected_task=task)
        constrained = enforce_bar_duration and task == "generation"
        if max_bar_attempts < 1:
            raise ValueError("max_bar_attempts must be positive")
        seed_bars = 0
        if constrained:
            from music21 import converter
            score = converter.parseData("X:1\n" + output_prefix.strip(), format="abc")
            part = list(score.parts)[0] if list(score.parts) else score
            seed_bars = len(list(part.getElementsByClass("Measure")))
            check_next_bar(output_prefix, "", "", seed_bars)
        patchilizer = self._patchilizer
        torch = self._torch
        patches = torch.tensor(
            [patchilizer.encode(input_abc, add_special_patches=True)],
            device=self._device,
        )
        decoder_patches = torch.tensor(
            [patchilizer.encode(output_prefix, add_special_patches=True)[:-1]],
            device=self._device,
        )
        prompt_task = input_abc.split("\n", 1)[0][2:]
        generated = ""
        generated_bars = 0
        tokens = None
        bar_attempt = 0

        with torch.inference_mode():
            while generated_bars < target_bars and decoder_patches.shape[1] < 256:
                bar_attempt += 1
                predicted_patch, seed = self._model.generate(
                    patches,
                    decoder_patches,
                    tokens,
                    task=prompt_task,
                    top_p=top_p,
                    top_k=top_k,
                    temperature=temperature,
                    seed=seed,
                )
                tokens = None
                next_patch = patchilizer.decode([predicted_patch])
                rejection = None
                if constrained:
                    try:
                        if predicted_patch[0] == patchilizer.eos_token_id or not next_patch:
                            raise ValueError("Stopped before the requested bar")
                        if not any(d in next_patch for d in patchilizer.delimiters):
                            raise ValueError("Missing barline")
                        check_next_bar(output_prefix, generated, next_patch,
                                       seed_bars + generated_bars + 1)
                        check_continuation_activity(output_prefix, generated, next_patch,
                                                    seed_bars, generated_bars + 1 == target_bars)
                    except Exception as exc:
                        rejection = f"{type(exc).__name__}: {exc}"
                if trace is not None:
                    trace.append({"patch_index": len(trace),
                                  "token_ids": [int(t) for t in predicted_patch],
                                  "text": patchilizer.decode([predicted_patch]),
                                  "counted_bars_before": generated_bars,
                                  "bar_attempt": bar_attempt,
                                  "accepted": rejection is None,
                                  "rejection": rejection,
                                  "starts_with_eos": bool(predicted_patch[0] == patchilizer.eos_token_id)})
                if rejection is not None:
                    if bar_attempt >= max_bar_attempts:
                        raise MelodyT5PocError(
                            f"Continuation bar {generated_bars + 1} failed structure/activity validation "
                            f"after {bar_attempt} attempts. Last error: {rejection}")
                    # Rejected text never enters the decoder context. Change RNG
                    # even if the vendor returned EOS immediately.
                    seed = (int(seed or 0) + 104729 + bar_attempt) % 2147483647
                    continue
                bar_attempt = 0
                if predicted_patch[0] == patchilizer.eos_token_id:
                    break
                next_patch = patchilizer.decode([predicted_patch])
                if not next_patch:
                    break
                generated += next_patch
                if any(delimiter in next_patch for delimiter in patchilizer.delimiters):
                    generated_bars += 1
                patch_tensor = torch.tensor(
                    patchilizer.bar2patch(next_patch),
                    device=self._device,
                ).unsqueeze(0)
                decoder_patches = torch.cat(
                    [decoder_patches, patch_tensor.unsqueeze(0)],
                    dim=1,
                )

        if generated_bars == 0:
            raise MelodyT5PocError("MelodyT5 stopped before producing a complete bar")
        if constrained and generated_bars != target_bars:
            raise MelodyT5PocError("Context limit reached before all requested bars were generated")
        prefix = output_prefix.strip()
        return "X:1\n" + (prefix + "\n" if prefix else "") + generated

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not (self.settings.vendor_dir / "utils.py").exists():
            raise MelodyT5PocError(
                "MelodyT5 source is missing. Run scripts/setup_melodyt5_poc.sh first."
            )
        if (
            not self.settings.weights_path.exists()
            or self.settings.weights_path.stat().st_size < 1_000_000_000
        ):
            raise MelodyT5PocError(
                "MelodyT5 weights are missing or incomplete. Run "
                "scripts/setup_melodyt5_poc.sh first."
            )
        try:
            import torch
            from transformers import GPT2Config
        except ImportError as exc:
            raise MelodyT5PocError(
                "MelodyT5 POC dependencies are missing. Run the setup script first."
            ) from exc

        with _vendor_import_path(self.settings.vendor_dir):
            try:
                # The official repository imports a three-function third-party
                # package.  Keep that dependency inside this POC so it does not
                # need to be installed into the user's main environment.
                sys.modules.setdefault("samplings", sampling_compat)
                config = importlib.import_module("config")
                official = importlib.import_module("utils")
                patch_config = GPT2Config(
                    num_hidden_layers=config.PATCH_NUM_LAYERS,
                    max_length=config.PATCH_LENGTH,
                    max_position_embeddings=config.PATCH_LENGTH,
                    vocab_size=1,
                )
                char_config = GPT2Config(
                    num_hidden_layers=config.CHAR_NUM_LAYERS,
                    max_length=config.PATCH_SIZE,
                    max_position_embeddings=config.PATCH_SIZE,
                    vocab_size=128,
                )
                model = official.MelodyT5(patch_config, char_config)
            except Exception as exc:
                raise MelodyT5PocError(
                    "Could not construct the official MelodyT5 model. Re-run setup; "
                    f"the original error was {type(exc).__name__}: {exc}"
                ) from exc

        device = _choose_device(torch, self.settings.device)
        try:
            checkpoint = torch.load(
                self.settings.weights_path,
                map_location="cpu",
                weights_only=True,
            )
            incompatible = model.load_state_dict(checkpoint["model"], strict=False)
            unexpected_parameters = [
                key
                for key in incompatible.unexpected_keys
                if not _is_legacy_attention_buffer(key)
            ]
            if incompatible.missing_keys or unexpected_parameters:
                raise RuntimeError(
                    "Checkpoint is not compatible with the constructed model. "
                    f"Missing keys: {incompatible.missing_keys}; "
                    f"unexpected parameter keys: {unexpected_parameters}"
                )
            model.to(device)
            model.eval()
        except Exception as exc:
            raise MelodyT5PocError(
                f"Could not load MelodyT5 weights: {type(exc).__name__}: {exc}"
            ) from exc
        self._torch = torch
        self._device = device
        self._patchilizer = official.Patchilizer()
        self._model = model


def split_prompt(
    prompt_text: str,
    *,
    expected_task: str = "generation",
) -> tuple[str, str]:
    marker = "%%output\n"
    if not prompt_text.startswith("%%input\n"):
        raise ValueError("Prompt must contain a %%input section")
    without_input = prompt_text.removeprefix("%%input\n")
    if marker in without_input:
        input_abc, output_prefix = without_input.split(marker, 1)
    else:
        input_abc, output_prefix = without_input, ""
    input_abc = input_abc.strip() + "\n"
    output_prefix = output_prefix.strip()
    task = input_abc.split("\n", 1)[0].removeprefix("%%")
    if task != expected_task:
        raise ValueError(
            f"Expected MelodyT5 task {expected_task!r}, but prompt uses {task!r}"
        )
    if task == "generation" and not output_prefix:
        raise ValueError("Generation-prefix continuation requires a %%output section")
    if task == "generation" and not re.search(r"\|[^\n]*\|\s*$", output_prefix):
        raise ValueError("The output prefix must end with a complete ABC bar")
    return input_abc, output_prefix + ("\n" if output_prefix else "")


def _choose_device(torch, requested: str):
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _is_legacy_attention_buffer(key: str) -> bool:
    """Transformers 4.18 serialized causal-mask buffers that newer versions rebuild."""
    return key.endswith((".attn.bias", ".attn.masked_bias", ".crossattention.bias", ".crossattention.masked_bias"))


@contextmanager
def _vendor_import_path(vendor_dir: Path) -> Iterator[None]:
    previous_cwd = Path.cwd()
    path = str(vendor_dir)
    sys.path.insert(0, path)
    os.chdir(vendor_dir)
    try:
        yield
    finally:
        os.chdir(previous_cwd)
        if sys.path and sys.path[0] == path:
            sys.path.pop(0)
