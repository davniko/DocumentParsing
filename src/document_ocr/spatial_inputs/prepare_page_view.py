"""Plan or materialize a reviewed page-budgeted input view from pinned native Paddle shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from contextlib import nullcontext
from dataclasses import asdict
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

from document_ocr.hashing import canonical_json_bytes, canonical_json_sha256, sha256_bytes
from document_ocr.spatial_inputs.paddle import pages_from_record, serialize_pages
from document_ocr.spatial_inputs.page_budget import PageBudget
from document_ocr.training.config import TrainingConfig, load_training_config, resolve_config_path


def _report_bytes(report: dict) -> bytes:
    return (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def _scan(config: TrainingConfig, root: Path, budget: PageBudget, staging: Path | None):
    dataset = config.dataset
    fields = dataset.fields
    if dataset.splits is None or fields.input_text != "positionedText":
        raise ValueError("expected pre-split shards and the full native positionedText field")
    prep = dataset.preprocessing
    if (
        not prep.source_add_special_tokens
        or prep.source_overflow != "error"
        or config.prompt.schema_placeholder is not None
    ):
        raise ValueError("expected the input-only prompt, BOS, and strict document overflow")
    prompt = resolve_config_path(root, config.prompt.path).read_text(encoding="utf-8")
    if prompt.strip() != config.prompt.placeholder:
        raise ValueError("configured prompt adds text to the serialized document")
    field = f"positionedText{budget.limit}"
    report = {
        "format": "paddle-centroid-whole-region-tail-v1",
        "page_limit": budget.limit,
        "document_limit": prep.max_source_length,
        "input_text": field,
        "input_sha256": field + "Sha256",
        "tokenizer": config.model.tokenizer_name_or_path,
        "tokenizer_revision": config.model.tokenizer_revision,
        "tokenizer_backend_sha256": sha256_bytes(budget.tokenizer.to_str().encode()),
        "shards": [],
    }
    output_pins = {name: [] for name in ("train", "validation", "test")}
    names, ids = set(), set()
    for split in output_pins:
        for spec in getattr(dataset.splits, split):
            path = resolve_config_path(root, spec.path)
            if path.name in names or path.suffix != ".jsonl":
                raise ValueError("expected unique JSONL shard basenames")
            names.add(path.name)
            incoming, outgoing = hashlib.sha256(), hashlib.sha256()
            shard = {
                "split": split,
                "source": spec.path,
                "sha256": spec.sha256,
                "records": 0,
                "pages": 0,
                "removed_document_tokens": 0,
                "affected": [],
            }
            with (
                path.open("rb") as src,
                nullcontext() if staging is None else (staging / path.name).open("xb") as out,
            ):
                for batch in batched(src, 16):
                    docs, pages = [], []
                    for raw in batch:
                        incoming.update(raw)
                        row = json.loads(raw)
                        identity = row[fields.document_id]
                        if not isinstance(identity, str) or not identity or identity in ids:
                            raise ValueError(f"invalid or duplicate document ID: {identity!r}")
                        ids.add(identity)
                        if field in row or field + "Sha256" in row:
                            raise ValueError(f"{identity}: destination view already exists")
                        framed = serialize_pages(pages_from_record(row))
                        full = row[fields.input_text]
                        if "\n\n".join(framed) != full:
                            raise ValueError(
                                f"{identity}: positionedText differs from native frames"
                            )
                        for key in {fields.input_sha256, "positionedTextSha256"} - {None}:
                            if (key == fields.input_sha256 or key in row) and row.get(
                                key
                            ) != sha256_bytes(full.encode()):
                                raise ValueError(f"{identity}: incorrect {key}")
                        if not isinstance(row[fields.target], dict):
                            raise ValueError(f"{identity}: expected a structured target")
                        docs.append(row)
                        pages.append(framed)
                    for row, framed, view in zip(docs, pages, budget.apply(pages), strict=True):
                        identity = row[fields.document_id]
                        if view.tokens > prep.max_source_length:
                            raise ValueError(
                                f"{identity}: {view.tokens} tokens after page clipping "
                                f"exceeds document limit {prep.max_source_length}"
                            )
                        shard["records"] += 1
                        shard["pages"] += len(framed)
                        view_sha = sha256_bytes(view.text.encode())
                        if view.cuts:
                            shard["removed_document_tokens"] += view.original_tokens - view.tokens
                            shard["affected"].append(
                                {
                                    "id": identity,
                                    "target_sha256": canonical_json_sha256(row[fields.target]),
                                    "view_sha256": view_sha,
                                    "original_tokens": view.original_tokens,
                                    "tokens": view.tokens,
                                    "cuts": [asdict(c) for c in view.cuts],
                                }
                            )
                        if out is not None:
                            row[field], row[field + "Sha256"] = view.text, view_sha
                            encoded = canonical_json_bytes(row) + b"\n"
                            outgoing.update(encoded)
                            out.write(encoded)
            if incoming.hexdigest() != spec.sha256 or shard["records"] != spec.records:
                raise ValueError(f"{spec.path}: source SHA-256 or record count differs from pin")
            report["shards"].append(shard)
            if staging is not None:
                output_pins[split].append(
                    {"path": path.name, "sha256": outgoing.hexdigest(), "records": shard["records"]}
                )
    return report, output_pins


def prepare(
    config: TrainingConfig,
    root: Path,
    budget: PageBudget,
    output: Path,
    *,
    approved_plan_sha256: str | None = None,
) -> str:
    """No approval: write a review plan. With approval: publish a new directory atomically."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if approved_plan_sha256 is not None and not re.fullmatch("[a-f0-9]{64}", approved_plan_sha256):
        raise ValueError("approved plan must be a lowercase 64-character SHA-256 digest")
    output.parent.mkdir(exist_ok=True, parents=True)
    if approved_plan_sha256 is None:
        report, _ = _scan(config, root, budget, None)
        payload = _report_bytes(report)
        with output.open("xb") as dest:
            dest.write(payload)
        return sha256_bytes(payload)
    with TemporaryDirectory(dir=output.parent, prefix=".paddle-view-") as tmp:
        staged = Path(tmp) / "dataset"
        staged.mkdir()
        report, pins = _scan(config, root, budget, staged)
        payload = _report_bytes(report)
        digest = sha256_bytes(payload)
        if digest != approved_plan_sha256:
            raise ValueError("current review plan differs from approved SHA-256; not publishing")
        (staged / "review-plan.json").write_bytes(payload)
        for specs in pins.values():
            for spec in specs:
                path = (output / spec["path"]).resolve()
                spec["path"] = str(path.relative_to(root) if path.is_relative_to(root) else path)
        fields = config.dataset.fields.model_dump()
        fields.update(input_text=report["input_text"], input_sha256=report["input_sha256"])
        (staged / "dataset-view.json").write_bytes(
            _report_bytes(
                {
                    "approved_review_sha256": digest,
                    "fields": fields,
                    "splits": pins,
                }
            )
        )
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for action in ("plan", "build"):
        sub = modes.add_parser(action)
        sub.add_argument("--config", required=True, type=Path, help="Full-input training config")
        sub.add_argument("--project-root", type=Path, default=Path.cwd())
        sub.add_argument("--page-limit", type=int, default=6144)
        sub.add_argument(
            "--output",
            required=True,
            type=Path,
            help="New review JSON (plan) or new dataset directory (build)",
        )
        if action == "build":
            sub.add_argument(
                "--approved-plan-sha256",
                required=True,
                help="SHA-256 of the reviewed and approved plan file",
            )
    args = parser.parse_args()
    from document_ocr.training.runtime import load_tokenizer

    root = args.project_root.resolve()
    cfg = load_training_config(root / args.config)
    tokenizer = load_tokenizer(cfg)
    if not tokenizer.is_fast:
        parser.error("a fast tokenizer is required")
    digest = prepare(
        cfg,
        root,
        PageBudget(tokenizer.backend_tokenizer, args.page_limit),
        args.output,
        approved_plan_sha256=getattr(args, "approved_plan_sha256", None),
    )
    print(json.dumps({"mode": args.mode, "review_plan_sha256": digest, "output": str(args.output)}))


if __name__ == "__main__":
    main()
