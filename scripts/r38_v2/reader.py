"""Small training-side reader. Requires neither source PDFs nor OCR tooling."""

import hashlib
import json
from pathlib import Path

from scripts.r38_supervision.store import address, check, read_checked, sha

from . import contract as c


def _validate(row, index):
    check(
        row["protocol"] == c.PROTOCOL
        and all(row[k] is False for k in c.DENIED)
        and row["field_supervision_approved"] is True
        and type(row["loss_weight"]) is int
        and row["loss_weight"] == 1
        and row["missing_state"] == "[UNLABELED]"
        and row["scope_sha256"] == index["trace"]["sha256"]
        and row["split"] in ("train", "expansion")
        and row["annotation_lane"] in ("development", "known_form")
        and all(row[k] == index[k] for k in c.INDEX_FIELDS),
        "Invalid training identity or permission",
    )
    t = row["targets"]
    c.validate(t, row["scope"])
    ctx = row["component_context"]
    if ctx is not None:
        check(
            row["scope"] == "conditional"
            and ctx["source_role"] == "cover_bl"
            # Retain the original regional context even when a separate
            # whole-page review now confirms that same cover designation.
            and t["conditioning"]["values"]["page_role"] in (None, ctx["source_role"])
            and ctx["region_ids"]
            and set(ctx["region_ids"]) <= set(t["region_order"]),
            "Invalid regional context",
        )


def records(directory: Path, summary_sha256: str, *, lanes: frozenset[str]):
    """Stream masked records from a pinned export after an explicit lane choice.

    Identity fields are for grouping and exclusions. Only values with true masks
    may be targets. The caller must keep related bills together in any split.
    """
    check(
        isinstance(lanes, frozenset) and lanes and lanes <= {"development", "known_form"},
        "Select explicit training lanes",
    )
    root = Path(directory)
    receipt = json.loads(read_checked(root / "summary.json", summary_sha256))
    check(
        receipt["protocol"] == c.PROTOCOL
        and receipt["use"] == "observed_fields_only"
        and receipt["field_supervision_approved"] is True
        and all(receipt[k] is False for k in c.DENIED),
        "Wrong release scope",
    )
    files = receipt["files"]
    index = read_checked(root / "index.jsonl", files["index.jsonl"])
    selected = set()
    with (root / "fields.jsonl").open("rb", buffering=1 << 20) as stream:
        check(
            hashlib.file_digest(stream, "sha256").hexdigest() == files["fields.jsonl"],
            "Changed training fields",
        )
        stream.seek(0)
        for raw in index.splitlines():
            item = json.loads(raw)
            ref = item["target"]
            if ref is None:
                continue
            check(
                address(item) not in selected
                and stream.tell() == ref["offset"]
                and item["training_approved"] is False,
                "Detached training index",
            )
            selected.add(address(item))
            data = stream.read(ref["length"])
            check(sha(data) == ref["sha256"], "Detached training record")
            if item["annotation_lane"] in lanes:
                row = json.loads(data)
                _validate(row, item)
                yield row
        check(
            not stream.read(1) and len(selected) == receipt["counts"]["pages"],
            "Unindexed training data",
        )


def placement_pairs(row):
    """Yield (role, kind, rectangle) for typed, fully positioned regions only.

    The output is an observed subset. It must not be used as a complete list
    or a source of negatives. Keep the surrounding page and group for splits.
    """
    if row["scope"] == "types_only":
        return
    for slot in row["targets"]["regions"]:
        keys = ("semantic_role", "region_kind", "x1", "y1", "x2", "y2")
        if all(slot["mask"][k] for k in keys):
            role, kind, *box = (slot["values"][k] for k in keys)
            yield role, kind, tuple(box)
