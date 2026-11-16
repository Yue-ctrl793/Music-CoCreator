"""Staged MelodyT5 training validation. Execute explicitly; no production writes.

Default stage 'all' runs independent subprocesses sequentially so only one model
is resident at a time. This script is a mechanics test, not research training.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def synchronize(torch, device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def load_engine(args):
    import torch
    from pocs.melodyt5.engine import MelodyT5Engine, MelodyT5Settings
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    engine = MelodyT5Engine(MelodyT5Settings(device=args.device))
    engine._ensure_loaded()
    engine._model.eval()  # Dropout off for deterministic mechanics tests.
    if engine._device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(engine._device)
    return engine


def source_hashes():
    from pocs.melodyt5.training_validation import file_hash
    paths = [Path(__file__), ROOT / "pocs/melodyt5/training_validation.py",
             ROOT / "pocs/melodyt5/engine.py",
             ROOT / "pocs/melodyt5/vendor/melodyt5/utils.py",
             ROOT / "pocs/melodyt5/vendor/melodyt5/config.py"]
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def prepare(engine):
    from pocs.melodyt5.training_validation import (
        TRAIN_EXAMPLES, HELDOUT_EXAMPLES, encode_example, validate_abc,
    )
    for example in (*TRAIN_EXAMPLES, *HELDOUT_EXAMPLES):
        validate_abc(example.abc, len(example.seed_bars) + len(example.continuation_bars))
    return ([encode_example(engine._patchilizer, x) for x in TRAIN_EXAMPLES],
            [encode_example(engine._patchilizer, x) for x in HELDOUT_EXAMPLES])


def frozen_hash(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def checks(engine, train, report, args):
    import torch
    from pocs.melodyt5.training_validation import (
        TRAIN_EXAMPLES, autoregressive_logp, collate, configure_scope,
        encode_example, parameter_groups, sequence_logps,
    )
    model, device = engine._model, engine._device
    configure_scope(model, "char-last")
    report["shared_parameters"] = [x for x in parameter_groups(model) if len(x) > 1]
    findings = report["checks"] = {}

    def require(name, passed, **evidence):
        findings[name] = {"passed": bool(passed), **evidence}

    with torch.no_grad():
        batch = collate([train[0], train[4], train[5]], device)
        lp, counts = sequence_logps(model, batch)
        singles = [sequence_logps(model, collate([train[i]], device)) for i in (0, 4, 5)]
        expected = torch.cat([x[0] for x in singles])
        count_expected = torch.cat([x[1] for x in singles])
        gap = float(((lp - expected) / counts).abs().max())
        require("batch_equals_single", gap < args.tolerance and torch.equal(counts, count_expected),
                max_per_token_difference=gap, tokens=counts.tolist())
        padded, padded_counts = sequence_logps(model, collate([train[0], train[4], train[5]], device, 3))
        gap = float(((lp - padded) / counts).abs().max())
        require("padding_invariance", gap < args.tolerance and torch.equal(counts, padded_counts),
                max_per_token_difference=gap)
        expected_tokens = [sum(sum(c != 0 for c in p[1:])
                               for p in train[i]["decoder"][train[i]["boundary"]:]) for i in (0, 4, 5)]
        require("seed_bos_padding_excluded", counts.tolist() == expected_tokens,
                actual=counts.tolist(), expected=expected_tokens)
        oracle, oracle_count = autoregressive_logp(model, train[0], device)
        gap = abs(float(expected[0]) - oracle) / oracle_count
        require("teacher_forcing_equals_autoregressive", gap < args.tolerance and oracle_count == int(counts[0]),
                max_per_token_difference=gap, autoregressive_logp=oracle)
        first = collate([train[0]], device)
        _, _, original_patches = sequence_logps(model, first, details=True)
        future_changed = replace(TRAIN_EXAMPLES[0], continuation_bars=(
            TRAIN_EXAMPLES[0].continuation_bars[0], "G4 F4 E4 D4|"))
        _, _, changed_patches = sequence_logps(model, collate([
            encode_example(engine._patchilizer, future_changed)], device), details=True)
        gap = abs(float(original_patches[0] - changed_patches[0]))
        require("no_future_bar_leakage", gap < args.tolerance, first_bar_logp_difference=gap)
        # Same key, headers and target; change only melody inside the seed.
        alternate = replace(TRAIN_EXAMPLES[0], seed_bars=("c4 B4 A4 G4|", "F4 E4 D4 C4|"))
        other = collate([encode_example(engine._patchilizer, alternate)], device)
        def first_distribution(b):
            boundary = int(b["target_mask"][0].nonzero()[0])
            h = model.patch_level_decoder(b["encoder"], b["encoder_mask"],
                                         b["decoder"][:, :boundary], b["decoder_mask"][:, :boundary])
            logits = model.char_level_decoder.base(inputs_embeds=h[:, -1:]).logits[0, -1]
            return logits.float().softmax(-1)
        distance = float((first_distribution(first) - first_distribution(other)).abs().sum())
        require("seed_changes_next_character_distribution", distance > 1e-6,
                distribution_l1_distance=distance,
                interpretation="Numerical context use only; not proof of musical coherence")

    # Gradient accumulation should match the same token-weighted batched loss.
    probe = model.char_level_decoder.base.transformer.h[-1].attn.c_attn.weight
    model.zero_grad(set_to_none=True)
    pair = collate([train[0], train[1]], device)
    pair_lp, pair_counts = sequence_logps(model, pair)
    (-pair_lp.sum() / pair_counts.sum()).backward()
    batched_grad = probe.grad.detach().clone()
    total = int(pair_counts.sum())
    model.zero_grad(set_to_none=True)
    for item in train[:2]:
        single_lp, _ = sequence_logps(model, collate([item], device))
        (-single_lp.sum() / total).backward()
    max_gap = float((probe.grad - batched_grad).abs().max())
    scale = max(float(batched_grad.abs().max()), 1e-8)
    require("accumulated_equals_batched_gradient", max_gap / scale < max(args.tolerance * 10, 1e-3),
            relative_max_difference=max_gap / scale)
    model.zero_grad(set_to_none=True)
    report["status"] = "passed" if all(x["passed"] for x in findings.values()) else "failed"


def train_stage(engine, train, heldout, report, output, args):
    import torch
    from pocs.melodyt5.training_validation import (
        TRAIN_EXAMPLES, HELDOUT_EXAMPLES, collate, configure_scope, evaluate,
        file_hash, parameter_groups, sequence_logps,
    )
    model, device = engine._model, engine._device
    parameters = configure_scope(model, args.scope)
    report["scope"] = args.scope
    report["trainable_parameters"] = sum(p.numel() for p in parameters.values())
    trainable_ids = {id(p) for p in parameters.values()}
    by_name = dict(model.named_parameters())
    report["trainable_aliases"] = [names for names in parameter_groups(model)
                                   if id(by_name[names[0]]) in trainable_ids]
    original = {n: p.detach().cpu().clone() for n, p in parameters.items()}
    frozen_before = frozen_hash(model)
    report["before"] = evaluate(model, train, device)
    report["heldout_before"] = evaluate(model, heldout, device)
    optimizer = torch.optim.AdamW(parameters.values(), lr=args.lr, weight_decay=0)
    report["epochs"] = []
    print(f"Training {args.scope}: {report['trainable_parameters']:,} parameters", flush=True)
    with (output / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(args.epochs):
            order = list(range(len(train)))
            random.Random(args.seed + epoch).shuffle(order)
            synchronize(torch, device)
            tick = time.perf_counter()
            norms = []
            for start in range(0, len(order), args.batch_size):
                batch = collate([train[i] for i in order[start:start + args.batch_size]], device)
                optimizer.zero_grad(set_to_none=True)
                lp, count = sequence_logps(model, batch)
                loss = -lp.sum() / count.sum()
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss")
                loss.backward()
                if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                    raise RuntimeError("Frozen parameter unexpectedly has a gradient")
                norm = torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0, error_if_nonfinite=True)
                if float(norm) == 0:
                    raise RuntimeError("Zero gradient")
                norms.append(float(norm))
                optimizer.step()
            synchronize(torch, device)
            elapsed = time.perf_counter() - tick
            current = evaluate(model, train, device)
            row = {"epoch": epoch + 1, "train_nll": current["token_mean_nll"],
                   "example_nlls": [r["nll"] for r in current["examples"]],
                   "max_gradient_norm_before_clipping": max(norms), "train_seconds": elapsed}
            report["epochs"].append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
            if current["token_mean_nll"] <= args.overfit_nll:
                break
    report["after"] = evaluate(model, train, device)
    report["heldout_after"] = evaluate(model, heldout, device)
    deltas = {n: float((p.detach().cpu() - original[n]).abs().max()) for n, p in parameters.items()}
    report["parameter_max_changes"] = deltas
    report["frozen_parameters_unchanged"] = frozen_hash(model) == frozen_before
    report["overfit_target_nll"] = args.overfit_nll
    report["overfit_target_reached"] = report["after"]["token_mean_nll"] <= args.overfit_nll
    report["loss_decreased"] = report["after"]["token_mean_nll"] < report["before"]["token_mean_nll"]
    # Verify updates in each intended component, using canonical parameter names.
    groups = {"character_block": [n for n in deltas if n.startswith("char_level_decoder.")]}
    if args.scope in {"context-last", "full"}:
        groups["shared_patch_self_attention"] = [n for n in deltas if
            n.startswith("patch_level_decoder.base.encoder.") and ".attn.c_attn.weight" in n]
        groups["patch_cross_attention"] = [n for n in deltas if ".crossattention." in n]
    report["component_updates"] = {g: any(deltas[n] > 0 for n in names) for g, names in groups.items()}
    payload = {"format_version": 1, "base_weights": str(engine.settings.weights_path),
               "base_sha256": file_hash(engine.settings.weights_path),
               "source_sha256": source_hashes(), "scope": args.scope,
               "parameters": {n: p.detach().cpu().clone() for n, p in parameters.items()},
               "train_examples": [e.to_dict() for e in TRAIN_EXAMPLES],
               "heldout_examples": [e.to_dict() for e in HELDOUT_EXAMPLES],
               "expected_evaluation": report["after"], "device": str(device),
               "seed": args.seed}
    torch.save(payload, output / "trained_parameters.pt")
    mechanics = report["frozen_parameters_unchanged"] and all(report["component_updates"].values())
    report["status"] = ("failed" if not mechanics or not report["loss_decreased"] else
                        "passed" if report["overfit_target_reached"] else "needs_longer_fit")


def reload_stage(engine, report, output, args):
    import torch
    from pocs.melodyt5.abc_codec import abc_to_material
    from pocs.melodyt5.training_validation import (
        Example, configure_scope, encode_example, evaluate, file_hash, validate_abc,
    )
    if args.checkpoint is None:
        raise ValueError("reload requires --checkpoint")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved["base_sha256"] != file_hash(engine.settings.weights_path):
        raise ValueError("Base checkpoint differs from training run")
    if saved["source_sha256"] != source_hashes():
        raise ValueError("Validation/model code changed since training; re-run to compare consistently")
    parameters = configure_scope(engine._model, saved["scope"])
    if set(parameters) != set(saved["parameters"]):
        raise ValueError("Trainable parameter names changed")
    with torch.no_grad():
        for name, value in saved["parameters"].items():
            parameters[name].copy_(value)
    examples = [Example(**row) for row in saved["train_examples"]]
    encoded = [encode_example(engine._patchilizer, e) for e in examples]
    actual = evaluate(engine._model, encoded, engine._device)
    report["reloaded_evaluation"] = actual
    report["parent_device"] = saved["device"]
    gaps = [abs(a["nll"] - b["nll"]) for a, b in
            zip(actual["examples"], saved["expected_evaluation"]["examples"])]
    report["max_reload_nll_difference"] = max(gaps)
    if max(gaps) > args.tolerance:
        raise RuntimeError("Fresh-process likelihood differs from saved evaluation")
    report["samples"] = []
    for example in examples[:args.generate_count]:
        row = {"example": example.name}
        report["samples"].append(row)
        try:
            abc = engine.generate("%%input\n%%generation\n%%output\n" + example.prefix,
                                  target_bars=len(example.continuation_bars), seed=saved["seed"])
            (output / f"{example.name}.abc").write_text(abc, encoding="utf-8")
            bars = len(example.seed_bars) + len(example.continuation_bars)
            row["raw_structure"] = validate_abc(abc, bars)
            material = abc_to_material(abc, material_id=example.name, bar_count=bars)
            row.update(status="passed", note_events=len(material.notes))
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    report["status"] = "passed" if all(r["status"] == "passed" for r in report["samples"]) else "failed"
    report["generation_checked"] = bool(report["samples"])


def dpo_stage(engine, train, report, args):
    """One synthetic preference update: verifies math, NOT musical preference."""
    import torch
    from pocs.melodyt5.training_validation import (
        TRAIN_EXAMPLES, collate, configure_scope, dpo_loss, encode_example, sequence_logps,
    )
    model, device = engine._model, engine._device
    parameters = configure_scope(model, "char-last")
    reject = replace(TRAIN_EXAMPLES[0], continuation_bars=("G4 G4 G4 G4|", "G4 G4 G8|"))
    batch = collate([train[0], encode_example(engine._patchilizer, reject)], device)
    with torch.no_grad():
        reference, _ = sequence_logps(model, batch)
        reference = reference.detach().clone()
    policy, _ = sequence_logps(model, batch)
    loss = dpo_loss(policy[0], policy[1], reference[0], reference[1])
    report["initial_loss"] = float(loss.detach())
    report["beta"] = 0.1
    report["reference_logps"] = reference.tolist()
    if abs(report["initial_loss"] - math.log(2)) > 1e-5:
        raise RuntimeError("Initial DPO loss is not log(2)")
    # Small SGD step makes the directional-gradient check easy to interpret.
    optimizer = torch.optim.SGD(parameters.values(), lr=1e-5)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0, error_if_nonfinite=True)
    report["gradient_norm"] = float(norm)
    optimizer.step()
    with torch.no_grad():
        after, _ = sequence_logps(model, batch)
        margin = (after[0] - after[1]) - (reference[0] - reference[1])
        report["relative_preference_margin_after"] = float(margin)
        report["loss_after"] = float(dpo_loss(after[0], after[1], reference[0], reference[1]))
    report["status"] = "passed" if float(norm) > 0 and float(margin) > 0 else "failed"
    report["note"] = "Synthetic labels; cached frozen reference logps; no preference checkpoint saved"


def run_all(args, output):
    """Sequential child processes provide true fresh-model reload and release RAM."""
    stages = [("checks", "checks", "char-last", None),
              ("train_char", "train", "char-last", None),
              ("reload_char", "reload", "char-last", output / "train_char/trained_parameters.pt"),
              ("train_context", "train", "context-last", None),
              ("reload_context", "reload", "context-last", output / "train_context/trained_parameters.pt"),
              ("dpo_smoke", "dpo", "char-last", None)]
    result = {"status": "running", "stages": []}
    for name, stage, scope, checkpoint in stages:
        child_output = output / name
        if checkpoint is not None and not checkpoint.exists():
            result["stages"].append({"stage": name, "status": "skipped_missing_checkpoint"})
            continue
        command = [sys.executable, str(Path(__file__).resolve()), "--stage", stage,
                   "--scope", scope, "--device", args.device, "--output", str(child_output),
                   "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
                   "--lr", str(args.lr), "--overfit-nll", str(args.overfit_nll),
                   "--tolerance", str(args.tolerance), "--seed", str(args.seed),
                   "--generate-count", str(args.generate_count)]
        if checkpoint is not None:
            command += ["--checkpoint", str(checkpoint)]
        print(f"\nStage: {name}", flush=True)
        try:
            process = subprocess.run(command, cwd=ROOT, timeout=args.stage_timeout, check=False)
            path = child_output / "report.json"
            data = json.loads(path.read_text()) if path.exists() else {"status": "failed_no_report"}
            row = {"stage": name, "status": data["status"], "returncode": process.returncode,
                   "report": str(path)}
        except subprocess.TimeoutExpired:
            row = {"stage": name, "status": "timeout"}
        result["stages"].append(row)
        write_json(output / "summary.json", result)
        # Stop scaling up when a prerequisite fails. An unmet overfit target is
        # reported as incomplete, but saved-model restoration is still tested.
        if row["status"] not in {"passed", "needs_longer_fit"}:
            break
    statuses = [r["status"] for r in result["stages"]]
    result["status"] = ("passed" if len(statuses) == len(stages) and all(s == "passed" for s in statuses)
                        else "incomplete" if len(statuses) == len(stages) and
                        all(s in {"passed", "needs_longer_fit"} for s in statuses) else "failed")
    write_json(output / "summary.json", result)
    print(f"Summary: {output / 'summary.json'}", flush=True)
    return 0 if result["status"] == "passed" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "checks", "train", "reload", "dpo"], default="all")
    parser.add_argument("--scope", choices=["char-last", "context-last", "full"], default="char-last",
                        help="Used by --stage train; 'all' runs char-last and context-last")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=60, help="Maximum tiny-set passes, with early stop")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--overfit-nll", type=float, default=0.5, help="Diagnostic target, not quality score")
    parser.add_argument("--tolerance", type=float, default=2e-4, help="Per-token numeric tolerance")
    parser.add_argument("--generate-count", type=int, default=2, help="0..6 reload generation samples")
    parser.add_argument("--stage-timeout", type=int, default=1800, help="Seconds per child process in all")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, help="Must be a new directory")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.lr, args.overfit_nll, args.tolerance, args.stage_timeout) <= 0:
        parser.error("Numeric limits must be positive")
    if args.generate_count not in range(7):
        parser.error("generate-count must be in 0..6")
    if args.stage == "reload" and args.checkpoint is None:
        parser.error("reload requires --checkpoint")
    output = (args.output or ROOT / "runs" / ("melodyt5_validation_" + time.strftime("%Y%m%d_%H%M%S"))).resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.stage == "all":
        return run_all(args, output)
    report = {"status": "started", "stage": args.stage,
              "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "synthetic_data": True, "dropout_disabled": True}
    started = time.perf_counter()
    engine = None
    try:
        import torch
        import transformers
        engine = load_engine(args)
        report.update(device=str(engine._device), torch_version=torch.__version__,
                      transformers_version=transformers.__version__)
        train, heldout = prepare(engine)
        if args.stage == "checks":
            checks(engine, train, report, args)
        elif args.stage == "train":
            train_stage(engine, train, heldout, report, output, args)
        elif args.stage == "reload":
            reload_stage(engine, report, output, args)
        else:
            dpo_stage(engine, train, report, args)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        (output / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print(report["error"], file=sys.stderr, flush=True)
    finally:
        report["total_seconds"] = time.perf_counter() - started
        if engine is not None:
            try:
                if engine._device.type == "cuda":
                    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(engine._device)
                elif engine._device.type == "mps":
                    report["current_allocated_bytes"] = torch.mps.current_allocated_memory()
                    report["driver_allocated_bytes"] = torch.mps.driver_allocated_memory()
                    report["memory_note"] = "MPS values are end-of-stage readings, not peak memory"
            except Exception as exc:
                report["memory_reading_error"] = str(exc)
        write_json(output / "report.json", report)
        print(f"{report['status']}: {output / 'report.json'}", flush=True)
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
