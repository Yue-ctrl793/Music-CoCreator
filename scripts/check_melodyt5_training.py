"""Isolated continuation-training spike; never overwrites the product checkpoint.

Run --help first. Default: one synthetic example, 5 updates, last character block.
These examples test mechanics only, not musical quality or generalization.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pocs.melodyt5.engine import MelodyT5Engine, MelodyT5Settings

PREFIX = "L:1/16\nM:4/4\nK:C\nC4 E4 G4 E4|D4 F4 A4 F4|"
CONTINUATION = "E4 G4 c4 G4|D4 E4 C8|"


def build_example(patchilizer):
    """Use exactly the deployed generation-task encoder and decoder prefix."""
    encoder = patchilizer.encode("%%generation\n", add_special_patches=True)
    prefix = patchilizer.encode(PREFIX, add_special_patches=True)[:-1]
    target = patchilizer.encode(CONTINUATION)
    # Only complete continuation bars are scored. No artificial end-of-piece
    # target: production inference terminates on requested bar count.
    assert len(target) == 2
    return encoder, prefix + target, len(prefix)


def continuation_log_probs(model, encoder, decoder, first_target):
    """Sum raw conditional char log probabilities, excluding prefix and padding.

    Patch hidden state i predicts patch i+1. Inside each target patch, the
    conditioning vector replaces BOS and predicts character 1, then 2, etc.
    This bypasses the vendor's all-patches scalar loss and random patch sampling.
    Currently deliberately supports batch size 1 only.
    """
    import torch
    import torch.nn.functional as F

    if encoder.shape[0] != 1 or decoder.shape[0] != 1:
        raise ValueError("This spike supports batch size 1 only")
    if not 1 <= first_target < decoder.shape[1]:
        raise ValueError("Invalid continuation boundary")
    hidden = model.patch_level_decoder(
        encoder, torch.ones(encoder.shape[:2], device=encoder.device),
        decoder[:, :-1], torch.ones(decoder[:, :-1].shape[:2], device=decoder.device),
    )
    conditioning = hidden[0, first_target - 1:]
    target = decoder[0, first_target:]
    base = model.char_level_decoder.base
    embeds = F.embedding(target, base.transformer.wte.weight)
    embeds = torch.cat((conditioning.unsqueeze(1), embeds[:, 1:]), dim=1)
    logits = base(inputs_embeds=embeds, attention_mask=target.ne(0)).logits
    labels = target[:, 1:]
    token_logps = F.log_softmax(logits[:, :-1].float(), dim=-1).gather(
        -1, labels.unsqueeze(-1)
    ).squeeze(-1)
    mask = labels.ne(0)
    return token_logps.masked_select(mask).sum(), mask.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--scope", choices=["char-last", "full"], default="char-last")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, help="New directory; existing paths are refused")
    parser.add_argument("--generate", action="store_true", help="Also sample two bars after reload (slow)")
    args = parser.parse_args()
    if args.steps < 1 or args.lr <= 0:
        parser.error("steps and lr must be positive")
    output = args.output or ROOT / "runs" / ("melodyt5_spike_" + time.strftime("%Y%m%d_%H%M%S"))
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "started", "scope": args.scope, "steps": args.steps,
              "lr": args.lr, "synthetic_data": True, "seed": args.seed}
    started = time.perf_counter()
    try:
        import torch
        torch.manual_seed(args.seed)
        engine = MelodyT5Engine(MelodyT5Settings(device=args.device))
        engine._ensure_loaded()
        model = engine._model
        report.update(device=engine.device_name, torch_version=torch.__version__)
        shared = {}
        for name, param in model.named_parameters(remove_duplicate=False):
            shared.setdefault(id(param), []).append(name)
        report["shared_parameter_groups"] = [names for names in shared.values() if len(names) > 1]
        for param in model.parameters():
            param.requires_grad_(args.scope == "full")
        if args.scope == "char-last":
            for param in model.char_level_decoder.base.transformer.h[-1].parameters():
                param.requires_grad_(True)
        trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
        report["trainable_parameters"] = sum(p.numel() for p in trainable.values())
        report["total_parameters"] = sum(p.numel() for p in model.parameters())
        report["trainable_names"] = list(trainable)
        print(f"Device: {engine.device_name}; trainable: {report['trainable_parameters']:,}", flush=True)
        enc, dec, boundary = build_example(engine._patchilizer)
        enc = torch.tensor([enc], device=engine._device)
        dec = torch.tensor([dec], device=engine._device)
        optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr, weight_decay=0)
        # Eval disables dropout, NOT gradients. This is a deterministic tiny-set
        # mechanics test, not a production training recipe.
        model.eval()
        def measure():
            with torch.no_grad():
                lp, count = continuation_log_probs(model, enc, dec, boundary)
                return {"nll": float(-lp / count), "log_probability": float(lp), "tokens": int(count)}
        report["before"] = measure()
        probe_name = next(n for n in trainable if n.endswith("attn.c_attn.weight"))
        probe_before = trainable[probe_name].detach().cpu().clone()
        report["updates"] = []
        for step in range(args.steps):
            tick = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            lp, count = continuation_log_probs(model, enc, dec, boundary)
            loss = -lp / count
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
            if float(norm) == 0:
                raise RuntimeError("Zero gradient")
            optimizer.step()
            row = {"step": step + 1, "nll": float(loss.detach()), "gradient_norm": float(norm),
                   "seconds": time.perf_counter() - tick}
            report["updates"].append(row)
            print(json.dumps(row), flush=True)
        report["after"] = measure()
        report["probe_max_change"] = float((trainable[probe_name].detach().cpu() - probe_before).abs().max())
        if report["probe_max_change"] == 0:
            raise RuntimeError("Probe parameter did not change")
        # Partial checkpoint saves only trained tensors. Apply onto the same
        # official base, not directly via the product's full-checkpoint loader.
        checkpoint = output / "trained_parameters.pt"
        torch.save({"parameters": {n: p.detach().cpu() for n, p in trainable.items()},
                    "base_weights": str(engine.settings.weights_path), "scope": args.scope}, checkpoint)
        # Destroy one updated tensor, then restore every trained tensor from disk.
        # This proves serialization/restore, without allocating a second 1.36GB model.
        with torch.no_grad():
            trainable[probe_name].zero_()
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            for name, tensor in saved["parameters"].items():
                trainable[name].copy_(tensor)
        report["reloaded"] = measure()
        if abs(report["reloaded"]["nll"] - report["after"]["nll"]) > 1e-5:
            raise RuntimeError("Reload changed the measured loss")
        report["tiny_set_loss_decreased"] = report["after"]["nll"] < report["before"]["nll"]
        if args.generate:
            from pocs.melodyt5.abc_codec import abc_to_material
            abc = engine.generate("%%input\n%%generation\n%%output\n" + PREFIX,
                                  target_bars=2, seed=args.seed)
            (output / "generated.abc").write_text(abc, encoding="utf-8")
            report["generated_abc"] = abc
            # Parsing failure should be visible rather than treated as success.
            report["generation_parse"] = "pending"
            material = abc_to_material(abc, material_id="training-spike", bar_count=4)
            report["generation_parse"] = "passed"
            report["generated_note_count"] = len(material.notes)
        report["status"] = "passed" if report["tiny_set_loss_decreased"] else "mechanics_passed_loss_not_decreased"
        if engine.device_name == "cuda":
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        elif engine.device_name == "mps":
            report["current_allocated_bytes"] = torch.mps.current_allocated_memory()
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["total_seconds"] = time.perf_counter() - started
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Report: {output / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
