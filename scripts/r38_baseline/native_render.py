"""Recompile the selected historical native children. No image or language model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from document_ocr.synthesis.paddle_templates import PaddleTemplateCatalog, verified_path


def rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(stream, item):
    stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")


def index_inputs(dataset: Path, register: Path, expected_digest: str, dest: Path):
    """Only store facts and pointers. The source pages must be reconstructed independently."""
    if digest(register) != expected_digest:
        raise ValueError("donor register digest mismatch")
    keys = [x["documentId"] for x in rows(register)]
    allowed = set(keys)
    if not keys or len(keys) != len(allowed) or any(not k or Path(k).name != k for k in keys):
        raise ValueError("invalid donor register")
    dest.mkdir(mode=0o700)
    seen = set()
    with (dataset / "synthetic-train.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            child = json.loads(line)
            parent = child["sourceDocumentId"]
            if parent not in allowed:
                continue
            if child["documentId"] in seen:
                raise ValueError("repeated historical native identity")
            seen.add(child["documentId"])
            if (
                hashlib.sha256(child["joinedRawText"].encode()).hexdigest()
                != child["joinedRawTextSha256"]
            ):
                raise ValueError("released child raw text digest mismatch")
            with (dest / f"{parent}.jsonl").open("a", encoding="utf-8") as out:
                write(
                    out,
                    {
                        field: child[field]
                        for field in (
                            "documentId",
                            "sourceDocumentId",
                            "target",
                            "evidence",
                            "joinedRawTextSha256",
                        )
                    },
                )
    if not seen:
        raise ValueError("register has no historic native children")


@lru_cache(maxsize=1)
def _catalog(root: Path, dataset: Path):
    pin = json.loads((dataset / "manifest.json").read_bytes())["templateCatalog"]
    return PaddleTemplateCatalog(root, pin)


@lru_cache(maxsize=32)
def _verified(root: Path, relative: str, expected: str):
    return verified_path(root, dict(path=relative, sha256=expected))


def recompile(root: Path, dataset: Path, child: dict):
    """Verify all original pins and let the production catalog enforce source and privacy checks."""
    pins = child["evidence"]
    verified = {}
    for name in ("candidate", "rendered", "catalog", "wording"):
        if name == "wording" and not pins.get(name):
            continue
        pin = pins[name]
        verified[name] = _verified(root, pin["path"], pin["sha256"])
    receipt = json.loads(verified["wording"].read_bytes()) if "wording" in verified else None
    rendered = _catalog(root, dataset).render(verified["candidate"], wording_receipt=receipt)
    if any(rendered[field] != child[field] for field in ("documentId", "sourceDocumentId")):
        raise ValueError("rendered child identity changed")
    rendered.update(historicId=child["documentId"], releasedTarget=child["target"], evidence=pins)
    return rendered


def _family(args):
    root, dataset, path, output = args
    count = 0
    with (
        (output / "replays" / path.name).open("x", encoding="utf-8") as out,
        (output / "failures" / path.name).open("x", encoding="utf-8") as failed,
    ):
        for child in rows(path):
            if child["sourceDocumentId"] != path.stem:
                raise ValueError("owner mismatch in family archive")
            try:
                result = recompile(root, dataset, child)
            except ValueError as exc:
                write(failed, dict(documentId=child["documentId"], issue=str(exc)))
                continue
            if count == 0:
                with (output / "panel" / (path.stem + ".json")).open(
                    "x", encoding="utf-8"
                ) as first:
                    json.dump(result, first, ensure_ascii=False, allow_nan=False)
            write(out, result)
            count += 1
    return path.stem, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--register", type=Path, required=True)
    parser.add_argument("--register-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    ns = parser.parse_args()
    ns.output.mkdir(mode=0o700)
    index_inputs(ns.dataset, ns.register, ns.register_sha256, ns.output / "hist")
    for part in ("replays", "failures", "panel"):
        (ns.output / part).mkdir(mode=0o700)
    with ProcessPoolExecutor(max_workers=ns.workers) as proc:
        counts = dict(
            proc.map(
                _family,
                (
                    (Path.cwd(), ns.dataset, path, ns.output)
                    for path in sorted((ns.output / "hist").glob("*.jsonl"))
                ),
            )
        )
    summary = dict(
        families=counts,
        files={
            path.relative_to(ns.output).as_posix(): digest(path)
            for sub in ("hist", "panel", "replays", "failures")
            for path in sorted((ns.output / sub).glob("*"))
        },
        accepted=sum(counts.values()),
        datasetSha256=digest(ns.dataset / "synthetic-train.jsonl"),
        catalog=json.loads((ns.dataset / "manifest.json").read_bytes())["templateCatalog"],
        registerSha256=ns.register_sha256,
    )
    (ns.output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary["accepted"], "current catalog renders", len(counts), "parents")


if __name__ == "__main__":
    main()
