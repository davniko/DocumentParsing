"""Content-checked files and repeatable publication for the R38 evidence stages."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from document_ocr.atomic import atomic_publish_bytes, read_regular_file_bytes

ROOT = Path("data/corpora/r38-flow-v7-20261223")
SOURCE = Path("data/corpora/r37-generator-rebuild-20261222")
SELECTION = SOURCE / "selection"
PARENT = "31f77439c70f51a4bb64358d4e05dead0031840626369ecf9e5b15b5398dd710"
CONTRACT = Path("docs/r38-flow-v7-supervision-contract-and-gap-proofs-2026-12-23.md")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def encode(obj) -> bytes:
    return (
        json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode()


def address(row):
    return row["sha256"], row["page_index"]


def read_checked(path, expected):
    raw = read_regular_file_bytes(Path(path))
    check(sha(raw) == expected, f"Changed input {path}")
    return raw


def table(base, name, pins):
    return [json.loads(line) for line in read_checked(base / name, pins[name]).splitlines()]


def selected(name):
    metadata = json.loads(read_checked(SELECTION / "summary.json", PARENT))
    return table(SELECTION, name + ".jsonl", metadata["files"])


def primary():
    pages = [p for sp in ("train", "val", "expansion") for p in selected(sp + "_pages")]
    check(len(pages) == len({address(p) for p in pages}) == 4508, "Unexpected primary set")
    check(
        all(
            p["training_approved"] is False
            and p["artwork"] == "primary"
            and p["use"] in ("bill", "local", "fixed")
            for p in pages
        ),
        "Bad page permission",
    )
    return pages


def code(*modules):
    files = [Path(__file__), CONTRACT, *(Path(m.__file__) for m in modules)]
    return {
        str(f.relative_to(Path.cwd()) if f.is_absolute() else f): sha(f.read_bytes()) for f in files
    }


def save(mode, path, raw):
    if mode == "verify":
        check(read_regular_file_bytes(path) == raw, f"Changed release file {path}")
    elif mode == "build":
        atomic_publish_bytes(path, raw)
    else:
        raise ValueError("Invalid mode")
    return sha(raw)


def publish(mode, root, data, **metadata):
    files = {
        f"{name}.jsonl": save(mode, root / f"{name}.jsonl", b"".join(map(encode, rows)))
        for name, rows in data.items()
    }
    manifest = dict(selection_sha256=PARENT, files=files, training_approved=False, **metadata)
    return save(mode, root / "summary.json", encode(manifest))


def manifest(root, modules):
    meta = json.loads(read_regular_file_bytes(root / "summary.json"))
    check(
        meta["selection_sha256"] == PARENT
        and meta["training_approved"] is False
        and meta["code"] == code(*modules),
        f"Invalid or stale {root} receipt",
    )
    return meta
