"""Private post-read lookup for literal B/L, unit and seal citations.

Decode only the selected lines for paid, single-start train bills. R34 inputs
anonymized the identifiers, so look up their pinned R27 predecessors. Keep
unresolved paths in the collision index, never as positive supervision.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

from scripts.r38_supervision import controls, history, history_evidence, store
from scripts.r38_supervision.store import check, encode, sha


class Claim(NamedTuple):
    owner: tuple[str, int]
    kind: str
    unit: int | None
    path: str
    version: str
    supported: bool


def _paths(target):
    if "billOfLadingNumber" in target:
        yield "bill", None, "billOfLadingNumber", target["billOfLadingNumber"]
    for i, unit in enumerate(target.get("containerInformation", [])):
        base = f"containerInformation[{i}]"
        if "equipmentIdentifier" in unit:
            yield "equipment", i, base + ".equipmentIdentifier", unit["equipmentIdentifier"]
        for j, seal in enumerate(unit.get("sealNumbers", [])):
            yield "seal", i, f"{base}.sealNumbers[{j}]", seal


def _targets(sources):
    grouped = defaultdict(dict)
    pins = {}
    for s, row in sources.items():
        if row["version"] == "r34_anonymized":
            file, n = history.BEFORE, row["proof"]["r27_line"]
            pin = history.PINS[file]
        else:
            ref = row["target_ref"]
            file, n, pin = Path(ref["file"]), ref["line"], ref["file_sha256"]
        check(pins.setdefault(file, pin) == pin and n not in grouped[file], "Ambiguous target row")
        grouped[file][n] = s
    for file, lines in grouped.items():
        h = hashlib.sha256()
        with (history.ROOT / file).open("rb") as stream:
            for n, line in enumerate(stream, 1):
                h.update(line)
                if n not in lines:
                    continue
                s = lines.pop(n)
                row = sources[s]
                record = json.loads(line)
                if file == history.BEFORE:
                    check(record["documentId"] == row["source_document_id"], "Wrong R27 document")
                else:
                    base = dict(row, label_source=row["legacy_grade"])
                    check(
                        sha(line) == row["target_ref"]["line_sha256"]
                        and history.target_version(base, record) == row["version"],
                        "Changed silver target",
                    )
                yield s, record["target"]
        check(not lines and h.hexdigest() == pins[file], "Changed or truncated history payload")


def load(faces):
    """Map private literal strings to all paths, including competing paths.

    faces maps eligible train cover addresses to the physical selection group.
    No cross-version reassignment, normalization or historical OCR offsets.
    """
    meta = store.manifest(history.OUT, [history, history_evidence])
    check(
        sha(encode(meta)) == controls.HISTORY_PIN and meta["use"] == "review_after_blind_read_only",
        "Changed packet history",
    )
    sources = {}
    for r in store.table(history.OUT, "sources.jsonl", meta["files"]):
        s = r["sha256"]
        if len(r["starts"]) != 1 or (s, r["starts"][0]) not in faces or r["version"] == "none":
            continue
        check(
            r["split"] == "train"
            and r["group_id"] == faces[s, r["starts"][0]]
            and r["loss_mask"] is r["training_approved"] is False
            and s not in sources,
            "History outside selected training scope",
        )
        sources[s] = r
    supported = set()
    for r in store.table(history.OUT, "identifiers.jsonl", meta["files"]):
        s = r["sha256"]
        if s not in sources:
            continue
        if r["status"] != "proposal" or r["reasons"]:
            continue
        check(
            r["version"] == sources[s]["version"]
            and r["split"] == "train"
            and r["group_id"] == sources[s]["group_id"]
            and r["loss_mask"] is r["training_approved"] is False
            and [r["proposed_start"]] == sources[s]["starts"]
            and (r["version"] != "r34_anonymized" or r["corroborated_control"] is True),
            "Detached historical path",
        )
        supported.add((s, r["kind"], r["path"]))
    claims = defaultdict(list)
    for s, target in _targets(sources):
        row = sources[s]
        version = "r27" if row["version"] == "r34_anonymized" else row["version"]
        for kind, unit, path, value in _paths(target):
            check(isinstance(value, str) and value, "Invalid historical identifier")
            claims[value].append(
                Claim(
                    (s, row["starts"][0]), kind, unit, path, version, (s, kind, path) in supported
                )
            )
    return dict(claims)
