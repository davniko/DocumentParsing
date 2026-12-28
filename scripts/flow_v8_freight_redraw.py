"""One additional topology draw on each sparse-grid failure with a missing owner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from document_ocr.synthesis.flow_v8 import grammar as g
from scripts.flow_v8_count_sample import generate, load_model
from scripts.flow_v8_freight_owner import describe, read_ledger, summarize


def challenge(ledger):
    """Hold K, style, grid and density fixed. Pair by saved second-attempt seed."""
    second = {(r["panel"], r["id"]): r for r in ledger if r["attempt"] == 2}
    for r in ledger:
        if r["attempt"] != 1 or "missing_freight_charges_owner_when_grid_true" not in r["errors"]:
            continue
        alternate = second[r["panel"], r["id"]]
        prompt = {k: v for k, v in r.items() if k not in ("tokens", "errors", "root_masks")}
        prompt.update(seed=alternate["seed"], attempt=2)
        seq = r["tokens"]
        token = g.TOKEN_TO_ID["LEAF:cargo_canvas"]
        if token not in seq:
            yield prompt, None, alternate
        else:
            yield prompt, seq[: seq.index(token) + 1], alternate


def run(net, ledger, reverse):
    cases = list(challenge(ledger))
    kept = [r for r in cases if r[1] is not None]
    if not kept:
        raise ValueError("No failures with cargo canvas")
    prompts, prefixes, second = zip(*kept, strict=True)
    records = {"ledger": list(second)}
    elapsed = {}
    names = [
        ("whole", None),
        ("header", [s[: g.HEADER_LEN] for s in prefixes]),
        ("middle", [s[: g.HEADER_LEN + (len(s) - g.HEADER_LEN) // 2] for s in prefixes]),
        ("suffix", list(prefixes)),
    ]
    for tag, saved in reversed(names) if reverse else names:
        start = perf_counter()
        records[tag] = list(generate(net, prompts, legal_mask=True, continuations=saved))
        elapsed[tag] = perf_counter() - start
    output = []
    for i, (prompt, saved, _) in enumerate(kept):
        if records["suffix"][i]["tokens"][: len(saved)] != saved:
            raise ValueError("Lost a conditioned token")
        d = {name: describe(batch[i]["tokens"]) for name, batch in records.items()}
        d.update(
            panel=prompt["panel"],
            prefix=len(saved),
            full=len(records["suffix"][i]["tokens"]),
            remaining=prompt["k"] - sum(i in g.LEAF_ALL_IDS for i in saved),
        )
        output.append(d)
    return dict(data=output, times=elapsed, no_cargo=[r[0]["panel"] for r in cases if r[1] is None])


def report(runs):
    result = {
        name: sum(r["times"][name] for r in runs)
        for name in ["whole", "header", "middle", "suffix"]
    }
    for panel in ["replay", "stress"]:
        data = [d for r in runs for d in r["data"] if d["panel"] == panel]

        def joint(r):
            return r["valid"] and r["bucket"]

        result[panel] = dict(
            ineligible=sum(r["no_cargo"].count(panel) for r in runs),
            exhausted=sum(d["remaining"] <= 0 for d in data),
            at_least_three=sum(d["remaining"] >= 3 for d in data),
            prefix=sum(d["prefix"] for d in data),
            length=sum(d["full"] for d in data),
            added=sum(joint(d["suffix"]) and not joint(d["whole"]) for d in data),
            lost=sum(joint(d["whole"]) and not joint(d["suffix"]) for d in data),
            **{
                name: summarize([d[name] for d in data])
                for name in ["ledger", "whole", "header", "middle", "suffix"]
            },
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = {}
    for arm in args.arms:
        runs = []
        for seed in range(41, 44):
            name = arm.format(seed)
            draws, _ = read_ledger(args.top, None, [name])
            runs.append(run(load_model(args.top / f"{name}.pt", "cpu"), draws, seed % 2 == 0))
        results[arm] = report(runs)
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
