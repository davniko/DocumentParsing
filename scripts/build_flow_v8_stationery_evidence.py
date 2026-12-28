"""Reproduce the train-only V8.3 caption neighborhood index. Private artifact."""

from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from pydantic_core import from_json

from document_ocr.synthesis.flow_v8.stationery_style import (
    CAPTION_ROLES,
    layout_features,
    style_code,
)

_TRAIN = "c35852c8eef93834de25d44a38bc62115fc7246b3d568cad808b708e884abd4f"
_PROPOSALS = "9c65698800bcb2abc51d6a091dfe82ac3aeecc18b27b53f5b74a76ddd0c1046f"
_PAGES = "be126ac41b88a365f9bd4cc1651d12eff1bd76f05fac9375a648ac7db210c2de"


def _rows(path: Path, expected: str) -> Iterator[dict[str, Any]]:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for line in f:
            digest.update(line)
            yield from_json(line)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unverified evidence input: {path.name}")


def _key(ref: dict[str, Any]) -> str:
    return hashlib.sha256(f"{ref['sha256']}:{ref['page_index']}".encode()).hexdigest()[:16]


def _outcomes(page: dict[str, Any], proposal: dict[str, Any], native: dict[str, Any]) -> list[int]:
    """The V2 role must agree. Discard contested roles and mixed-line evidence."""
    lines = {r["native_idx"]: r for r in native["ocr_lines"]}
    regions = {r["id"]: r for r in proposal["regions"]}
    counts = Counter(r["proposal_role"] for r in page["leaves"])
    codes = {}
    for leaf in page["leaves"]:
        role = leaf["proposal_role"]
        if (
            role not in CAPTION_ROLES
            or counts[role] != 1
            or leaf["semantic_role"] != role
            or leaf["reader_explicit_role_conflict"]
        ):
            continue
        region = regions[leaf["region_id"]]
        if region["semantic_role"] != role:
            raise ValueError("Mismatched region roles")
        ids = region["static_line_ids"]
        if not ids:
            continue
        i = ids[0]
        if (
            i in region["mixed_line_ids"]
            or i in region["clerk_line_ids"]
            or i in region["unresolved_line_ids"]
        ):
            raise ValueError("Conflicting line ownership")
        line = lines[i]
        t = line["text"]
        # Retain exactly the confidence and length range used in the diagnostic.
        if line["conf"] >= 0.95 and 3 <= len(t) <= 100 and re.search("[a-z]", t.lower()):
            codes[role] = style_code(t)
    return [codes.get(r, -1) for r in CAPTION_ROLES]


def build(train: Path, root: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(out)
    covers = {}
    counts: Counter[str] = Counter()
    for page in _rows(train, _TRAIN):
        if page["assigned_split"] != "train":
            raise ValueError("Nontraining record")
        if page["staged_role"] == "F":
            covers[page["page_key"]] = page
            counts.update(leaf["proposal_role"] for leaf in page["leaves"] if leaf["proposal_role"])
    # Match the inventory in the train-only ablation. Rare proposals have
    # too little support to be an independent family signal.
    roles = sorted(k for k, n in counts.items() if n >= 100)
    idx = {role: j for j, role in enumerate(roles)}
    ext = root / "extraction-12823"
    pages = {_key(p): p for p in _rows(ext / "pages.jsonl", _PAGES) if _key(p) in covers}
    if set(covers) != set(pages):
        raise ValueError("Incomplete cover join")
    groups: dict[str, int] = {}
    features = []
    codes = []
    swb = []
    shipment = []
    with ExitStack() as stack:
        opened: dict[Path, BinaryIO] = {}
        for prop in _rows(ext / "proposals.jsonl", _PROPOSALS):
            ref = prop["native_ref"]
            key = _key(ref)
            if key not in pages:
                continue
            row = pages.pop(key)
            if (
                ref != row["native_ref"]
                or row["split"] not in ("train", "expansion")
                or row["disposition"] not in ("development", "boundary_review")
                or row["proposal_sha256"] != prop["proposal_sha256"]
            ):
                raise ValueError("Unverified page binding")
            if prop["doc_type"] not in ("MBL", "HBL", "SWB"):
                continue
            page = covers[key]
            if page["split_group_id"] != row["split_group_id"]:
                raise ValueError("Changed source group")
            path = root / "native" / ref["file"]
            if path not in opened:
                opened[path] = stack.enter_context(path.open("rb"))
            f = opened[path]
            f.seek(ref["offset"])
            block = f.read(ref["length"])
            if hashlib.sha256(block).hexdigest() != ref["record_sha256"]:
                raise ValueError("Unverified native observation")
            native = from_json(block)
            if (
                native["source_sha256"] != ref["sha256"]
                or native["raster_sha256"] != ref["raster_sha256"]
                or native["source_page_index"] != ref["page_index"]
                or native["page_index"] != ref["logical_index"]
            ):
                raise ValueError("Mismatched native page")
            labels = _outcomes(page, prop, native)
            if max(labels) < 0:
                continue
            features.append(
                layout_features(
                    ((leaf["proposal_role"], tuple(leaf["box"])) for leaf in page["leaves"]), idx
                )
            )
            codes.append(labels)
            swb.append(prop["doc_type"] == "SWB")
            shipment.append(groups.setdefault(page["split_group_id"], len(groups)))
    if pages:
        raise ValueError("Missing proposals")
    out.parent.mkdir(parents=True, exist_ok=True)
    # No observation text, issuer, source ID or free-form metadata leaves the join.
    with out.open("xb") as output:
        np.savez_compressed(
            output,
            roles=np.asarray(roles),
            layout=np.stack(features),
            labels=np.asarray(codes, dtype=np.int16),
            swb=np.asarray(swb),
            groups=np.asarray(shipment, dtype=np.int32),
        )
    print(
        "Covers",
        len(covers),
        "reference rows",
        len(features),
        "shipment groups",
        len(groups),
        "sha256",
        hashlib.sha256(out.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train", type=Path, default=Path("artifacts/flow_v8/dataset_r38_v8_3/train_pages.jsonl")
    )
    parser.add_argument("--root", type=Path, default=Path("data/corpora/r38-flow-v7-20261223"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.train, args.root, args.out)
