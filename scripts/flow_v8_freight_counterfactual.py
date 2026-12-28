"""Replay sparse-grid control changes with identical token quantiles on CPU."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from scripts.flow_v8_count_sample import generate, load_model
from scripts.flow_v8_freight_owner import describe, read_ledger, summarize


def run(net, ledger):
    """3 = modal observed sparse count, 6 = common decoded count, K=22 = sparse upper edge."""
    prompts = [
        {k: v for k, v in r.items() if k not in ("errors", "tokens", "root_masks")} for r in ledger
    ]
    streams = {}
    for arm, headers, cols in [
        ("replicate", prompts, None),
        ("grid_off", [dict(p, grid=False) for p in prompts], None),
        ("three", prompts, 3),
        ("six", prompts, 6),
        ("k22", [dict(p, k=22) for p in prompts], None),
    ]:
        rows = list(generate(net, headers, legal_mask=True, freight_cols=cols))
        if cols and any(
            a["tokens"][:6] != b["tokens"][:6]
            for a, b in zip(rows, streams["replicate"], strict=True)
        ):
            raise ValueError("Column assignment changed an earlier token")
        streams[arm] = rows
    return streams


def stats(ledger, streams):
    base = streams["replicate"]
    results = {
        "compared": len(base),
        "replayed": sum(r["tokens"] == s["tokens"] for r, s in zip(base, ledger, strict=True)),
    }
    desc = {name: [describe(r["tokens"]) for r in rows] for name, rows in streams.items()}
    for panel in ["replay", "stress"]:
        ids = [i for i, r in enumerate(ledger) if r["panel"] == panel]
        results[panel] = {}
        for name, rows in desc.items():
            shifts = Counter(
                ("present" if desc["replicate"][i]["owner"] else "missing")
                + "->"
                + ("present" if rows[i]["owner"] else "missing")
                for i in ids
            )
            results[panel][name] = dict(summarize([rows[i] for i in ids]), shifts=shifts)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = {}
    for arm in args.arms:
        ledger = []
        paired = {}
        for seed in range(41, 44):
            name = arm.format(seed)
            draws, _ = read_ledger(args.top, None, [name])
            first = [r for r in draws if r["attempt"] == 1]
            ledger.extend(first)
            streams = run(load_model(args.top / f"{name}.pt", "cpu"), first)
            for tag, rows in streams.items():
                paired.setdefault(tag, []).extend(rows)
            print(name, stats(first, streams)["replayed"], flush=True)
        report[arm] = stats(ledger, paired)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
