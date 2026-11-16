"""Training-spike utilities. No changes to production inference or vendor code."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Example:
    name: str
    key: str
    seed_bars: tuple[str, ...]
    continuation_bars: tuple[str, ...]

    @property
    def prefix(self):
        return f"L:1/16\nM:4/4\nK:{self.key}\n" + "".join(self.seed_bars)

    @property
    def abc(self):
        return "X:1\n" + self.prefix + "\n" + "".join(self.continuation_bars)

    def to_dict(self):
        return asdict(self)


# Hand-written mechanics fixtures, NOT genre data, preference labels or an
# independent research test set. All bars are 4/4 in L:1/16.
TRAIN_EXAMPLES = (
    Example("quarter_motif", "C", ("C4 E4 G4 E4|", "D4 F4 A4 F4|"),
            ("E4 G4 c4 G4|", "D4 E4 C8|")),
    Example("rests", "C", ("G4 z4 E4 G4|", "A8 G4 z4|"),
            ("G4 z4 E4 C4|", "D4 E4 C4 z4|")),
    Example("minor_long_notes", "Am", ("A,8 C4 E4|", "D8 C8|"),
            ("E4 D4 C4 B,4|", "A,12 z4|")),
    Example("flat_key", "Ab", ("A4 c4 e4 c4|", "B4 d4 f4 d4|"),
            ("c4 e4 a4 e4|", "B4 c4 A8|")),
    Example("longer_seed", "G", ("G4 B4 d4 B4|", "A4 c4 e4 c4|",
                                  "B8 A4 G4|", "D8 z4 D4|"),
            ("G4 A4 B4 d4|", "B4 A4 G8|")),
    Example("longer_target", "C", ("C2 D2 E4 G4 E4|", "D2 E2 F4 A4 F4|"),
            ("E2 F2 G4 c4 G4|", "A8 G4 z4|", "F4 E4 D4 E4|", "C12 z4|")),
)
HELDOUT_EXAMPLES = (
    Example("heldout_rhythm", "C", ("E8 G4 z4|", "F4 A4 G8|"),
            ("G8 E4 D4|", "C8 z8|")),
    Example("heldout_minor", "Dm", ("D4 F4 A8|", "G4 F4 E8|"),
            ("F4 E4 D4 C4|", "D12 z4|")),
)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_abc(abc, expected_bars):
    """Check raw output BEFORE the product parser can truncate/quantize it."""
    from music21 import chord, converter, note

    score = converter.parseData(abc, format="abc")
    parts = list(score.parts)
    part = parts[0] if parts else score
    measures = list(part.getElementsByClass("Measure"))
    if len(measures) != expected_bars:
        raise ValueError(f"Expected {expected_bars} measures, received {len(measures)}")
    note_count = 0
    for index, measure in enumerate(measures):
        if abs(float(measure.highestTime) - 4.0) > 1e-6:
            raise ValueError(f"Bar {index + 1} does not last four beats")
        end = 0.0
        for element in sorted(measure.recurse().notesAndRests,
                              key=lambda n: float(n.getOffsetInHierarchy(measure))):
            if isinstance(element, chord.Chord):
                raise ValueError("Polyphonic chord found in melody")
            onset = float(element.getOffsetInHierarchy(measure))
            duration = float(element.duration.quarterLength)
            if duration <= 0 or onset < end - 1e-6:
                raise ValueError("Overlapping or zero-duration events")
            end = onset + duration
            note_count += int(isinstance(element, note.Note))
    if note_count == 0:
        raise ValueError("No melody notes")
    return {"bars": len(measures), "notes": note_count}


def encode_example(patchilizer, example):
    # Match engine.generate's decoder prefix exactly; do not re-encode the whole
    # piece because the vendor may insert a newline at the prefix boundary.
    encoder = patchilizer.encode("%%generation\n", add_special_patches=True)
    prefix = patchilizer.encode(example.prefix, add_special_patches=True)[:-1]
    target = patchilizer.encode("".join(example.continuation_bars))
    if len(prefix) != 4 + len(example.seed_bars) or len(target) != len(example.continuation_bars):
        raise ValueError("Unexpected patch count (possible silent truncation)")
    all_patches = encoder + prefix + target
    if any(len(p) != 64 or 2 not in p for p in all_patches):
        raise ValueError("Patch exceeds the official 64-character representation")
    if len(prefix) + len(target) > 256:
        raise ValueError("Sequence exceeds the model context window")
    # Fixtures must round-trip, including spaces, without vendor truncation.
    decoded = patchilizer.decode(target)
    if decoded != "".join(example.continuation_bars):
        raise ValueError("Target ABC was changed or truncated during tokenization")
    return {"encoder": encoder, "decoder": prefix + target, "boundary": len(prefix)}


def collate(encoded, device, extra_padding=0):
    if not encoded or extra_padding < 0:
        raise ValueError("Nonempty batch and nonnegative padding required")
    max_enc = max(len(e["encoder"]) for e in encoded) + extra_padding
    max_dec = max(len(e["decoder"]) for e in encoded) + extra_padding
    if max(max_enc, max_dec) > 256:
        raise ValueError("Padded batch exceeds model context")
    enc = torch.zeros(len(encoded), max_enc, 64, dtype=torch.long, device=device)
    dec = torch.zeros(len(encoded), max_dec, 64, dtype=torch.long, device=device)
    enc_mask = torch.zeros(len(encoded), max_enc, dtype=torch.long, device=device)
    dec_mask = torch.zeros(len(encoded), max_dec, dtype=torch.long, device=device)
    target_mask = torch.zeros_like(dec_mask, dtype=torch.bool)
    for i, item in enumerate(encoded):
        en, de, boundary = item["encoder"], item["decoder"], item["boundary"]
        if not 1 <= boundary < len(de):
            raise ValueError("Invalid seed/continuation boundary")
        enc[i, :len(en)] = torch.tensor(en, device=device)
        dec[i, :len(de)] = torch.tensor(de, device=device)
        enc_mask[i, :len(en)] = 1
        dec_mask[i, :len(de)] = 1
        target_mask[i, boundary:len(de)] = True
    return {"encoder": enc, "decoder": dec, "encoder_mask": enc_mask,
            "decoder_mask": dec_mask, "target_mask": target_mask}


def sequence_logps(model, batch, details=False):
    """Raw continuation log P per sequence; gradients retained for SFT/DPO.

    BOS, headers, seed, padding and an artificial end-of-piece patch are excluded.
    Each real bar's EOS is included. No temperature/top-k/top-p is applied.
    """
    decoder = batch["decoder"]
    hidden = model.patch_level_decoder(
        batch["encoder"], batch["encoder_mask"], decoder[:, :-1],
        batch["decoder_mask"][:, :-1],
    )
    selected = batch["target_mask"][:, 1:]
    sequence_ids, _ = selected.nonzero(as_tuple=True)
    targets = decoder[:, 1:][selected]
    conditioning = hidden[selected]
    base = model.char_level_decoder.base
    embeds = F.embedding(targets, base.transformer.wte.weight)
    inputs = torch.cat((conditioning.unsqueeze(1), embeds[:, 1:]), dim=1)
    logits = base(inputs_embeds=inputs, attention_mask=targets.ne(0)).logits
    labels = targets[:, 1:]
    token_logps = F.log_softmax(logits[:, :-1].float(), -1).gather(
        -1, labels.unsqueeze(-1)
    ).squeeze(-1)
    mask = labels.ne(0)
    patch_logps = token_logps.masked_fill(~mask, 0).sum(1)
    sums = torch.zeros(len(decoder), device=decoder.device).index_add(0, sequence_ids, patch_logps)
    counts = torch.zeros(len(decoder), dtype=torch.long, device=decoder.device).index_add(
        0, sequence_ids, mask.sum(1))
    if not bool((counts > 0).all()):
        raise ValueError("Sequence without continuation labels")
    if details:
        return sums, counts, patch_logps
    return sums, counts


@torch.no_grad()
def autoregressive_logp(model, encoded, device):
    """Independent, slow oracle: one next-char prediction at a time, no padding."""
    encoder = torch.tensor([encoded["encoder"]], device=device)
    decoder = encoded["decoder"]
    result = 0.0
    count = 0
    for i in range(encoded["boundary"], len(decoder)):
        context = torch.tensor([decoder[:i]], device=device)
        hidden = model.patch_level_decoder(encoder, None, context, None)[0, -1:]
        target = decoder[i]
        for j in range(1, len(target)):
            if target[j] == 0:
                break
            chars = torch.tensor([target[:j]], device=device)
            base = model.char_level_decoder.base
            embeds = F.embedding(chars, base.transformer.wte.weight)
            inputs = torch.cat((hidden.unsqueeze(1), embeds[:, 1:]), dim=1)
            logits = base(inputs_embeds=inputs).logits[0, -1].float()
            result += float(F.log_softmax(logits, -1)[target[j]])
            count += 1
    return result, count


def parameter_groups(model):
    groups = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        groups.setdefault(id(parameter), []).append(name)
    return list(groups.values())


def configure_scope(model, scope):
    for parameter in model.parameters():
        parameter.requires_grad_(scope == "full")
    if scope in {"char-last", "context-last"}:
        for parameter in model.char_level_decoder.base.transformer.h[-1].parameters():
            parameter.requires_grad_(True)
    if scope == "context-last":
        # The self-attention/MLP here are tied to the encoder's last block.
        # Enabling them intentionally trains both roles; cross-attention is
        # decoder-specific. Never assume name-based freezing separates aliases.
        for parameter in model.patch_level_decoder.base.decoder.transformer.h[-1].parameters():
            parameter.requires_grad_(True)
    if scope not in {"char-last", "context-last", "full"}:
        raise ValueError(f"Unknown scope: {scope}")
    return {name: parameter for name, parameter in model.named_parameters()
            if parameter.requires_grad}


@torch.no_grad()
def evaluate(model, encoded, device):
    rows = []
    for item in encoded:
        logp, count = sequence_logps(model, collate([item], device))
        rows.append({"logp": float(logp[0]), "tokens": int(count[0]),
                     "nll": float(-logp[0] / count[0])})
    return {"examples": rows,
            "token_mean_nll": -sum(row["logp"] for row in rows) / sum(row["tokens"] for row in rows)}


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=0.1):
    return -F.logsigmoid(beta * ((chosen - rejected) - (ref_chosen - ref_rejected)))
