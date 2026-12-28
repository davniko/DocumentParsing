"""Cross each Stage C topology arm with both geometry arms at fixed per-attempt noise."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from document_ocr.synthesis.flow_v8 import packets
from document_ocr.synthesis.flow_v8.compiler import load_compiled_v8_split
from document_ocr.synthesis.flow_v8.flow_model import SubtreeGuillotineFlowDiT
from document_ocr.synthesis.flow_v8.physical_form import PhysicalFormPrior, fit_physical_form_prior
from scripts.flow_v8_count_sample import generate, requests
from scripts.flow_v8_joint_trial import SEEDS, DualModeTransformer
from scripts.flow_v8_stage_c_placement import place


@dataclass(frozen=True, slots=True)
class Placement:
    flow_model: SubtreeGuillotineFlowDiT
    physical_prior: PhysicalFormPrior

    @property
    def device(self):
        return next(self.flow_model.parameters()).device


def evaluate(rows, nets, prior):
    usable = [r for r in rows if not r["errors"]]
    for arm, net in nets.items():
        gen = Placement(net.flow, prior)
        for start in range(0, len(usable), 64):
            group = usable[start : start + 64]
            for r, (result, _) in zip(group, place(gen, group), strict=True):
                if (r["id"], r["attempt"]) != (result["id"], result["attempt"]):
                    raise ValueError("Placement reordered requests")
                r["matched"] = result["match"]
                r[arm] = {k: result[k] for k in ("raw", "hard", "soft")}


def run(directory: Path, root: Path, seed: int, traces: list[Path], *, balanced: bool):
    torch.set_num_threads(1)
    gate = Path(packets.__file__)
    gate_hash = hashlib.sha256(gate.read_bytes()).hexdigest()
    saved = json.loads((root / "stats.json").read_text())
    for split, value in saved["sha256"].items():
        with (directory / f"{split}_pages.jsonl").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != value:
                raise ValueError(f"{split} split changed during experiment")
    train = load_compiled_v8_split(directory, "train")
    val = load_compiled_v8_split(directory, "val")
    panel = [r for r in requests(train, val, traces) if r["panel"] != "oracle"]
    if len(panel) != 2 * (255 + 144):
        raise ValueError("Expected replay and stress panels with two attempts each")
    prior = fit_physical_form_prior([r for r in train if r.staged_role == "F"])
    nets = {}
    digests = set()
    for arm in ("balanced",) if balanced else ("separate", "joint"):
        name = root / f"{arm}-{seed}"
        info = json.loads(name.with_suffix(".json").read_text())
        if info["seed"] != seed or info["shared"] != (arm != "separate"):
            raise ValueError(f"Trial identity mismatch for {name}")
        if balanced and info["trunk_update"] != "equal_angle":
            raise ValueError(f"Missing balanced update for {name}")
        digests.add(info["draw_hash"])
        net = DualModeTransformer(shared=info["shared"])
        net.load_state_dict(
            torch.load(name.with_suffix(".pt"), map_location="cpu", weights_only=True)
        )
        nets[arm] = net.eval()
    if len(digests) != 1:
        raise ValueError("Paired draws do not match")
    output = {}
    for arm, net in nets.items():
        rows = []
        for i in range(0, len(panel), 128):
            rows.extend(generate(net.topology, panel[i : i + 128]))
        evaluate(rows, nets, prior)
        print(
            seed,
            arm,
            len(rows),
            sum(not r["errors"] for r in rows),
            sum(not r["errors"] and not r[arm]["hard"] and r["matched"] for r in rows),
            flush=True,
        )
        output[arm] = rows
    if hashlib.sha256(gate.read_bytes()).hexdigest() != gate_hash:
        raise ValueError("Cover gate changed during evaluation")
    with (root / f"cross-{seed}.json").open("x") as f:
        json.dump(output, f, allow_nan=False)
    with (root / f"gate-{seed}.sha256").open("x") as f:
        f.write(gate_hash + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--balanced", action="store_true", help="Evaluate just the equal-angle arm")
    args = parser.parse_args()
    run(args.dataset, args.root, args.seed, args.traces, balanced=args.balanced)
