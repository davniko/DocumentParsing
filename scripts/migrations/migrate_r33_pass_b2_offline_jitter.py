"""R33 Pass B2: Offline coherent coordinate & aspect jitter across synthetic-train.

Applies PaddleLayoutJitterPolicy deterministically per synthetic document using the
exact same shared module wired into PaddleTemplateCatalog, resynchronizes pages,
bboxText, positionedText, positionedText6144 (via pinned Gemma PageBudget), and
SHA-256 digests, and validates every single record fail-closed.

Validation and real-train are untouched byte-for-byte passthroughs so authentic
measured PaddleOCRv6 geometry is preserved verbatim.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from document_ocr.spatial_inputs.paddle import (
    pages_from_record,
    serialize,
    serialize_pages,
)
from document_ocr.spatial_inputs.paddle_layout_jitter import (
    PaddleLayoutJitterPolicy,
    apply_paddle_layout_jitter,
    pages_to_dicts,
)
from document_ocr.spatial_inputs.page_budget import PageBudget

ROOT = Path(__file__).resolve().parents[2]
STAGING_ROOT = ROOT / "data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
IN_DIR = STAGING_ROOT / "pass-b3-realism-drifts"
OUT_DIR = STAGING_ROOT / "pass-b2-offline-jitter"
R32_REVIEW_PLAN_PATH = ROOT / "data/curated/mpci-bl-r32-paddle-centroids-v1/review-plan.json"
TOKENIZER_PATH = (
    ROOT
    / "artifacts/kie-training/r32-r64-local-e10-mar1-smooth001-v1"
    / "checkpoints/checkpoint-600/tokenizer.json"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_pinned_budget() -> PageBudget:
    expected_sha = json.loads(R32_REVIEW_PLAN_PATH.read_text(encoding="utf-8"))[
        "tokenizer_backend_sha256"
    ]
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    actual_sha = hashlib.sha256(tok.to_str().encode("utf-8")).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"Tokenizer SHA mismatch: expected {expected_sha}, found {actual_sha}"
        )
    return PageBudget(tok, 6144)


def run_pass_b2() -> dict[str, Any]:
    t0 = time.perf_counter()
    policy = PaddleLayoutJitterPolicy()
    budget = _load_pinned_budget()
    in_stage = json.loads((IN_DIR / "stage.json").read_text(encoding="utf-8"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for meta_name in ("schema.json", "task-constraints.json"):
        (OUT_DIR / meta_name).write_bytes((IN_DIR / meta_name).read_bytes())

    output_splits: dict[str, dict[str, Any]] = {}
    for split in ("validation", "real-train"):
        src_path = IN_DIR / f"{split}.jsonl"
        expected_sha = in_stage["splits"][split]["sha256"]
        if _sha256_file(src_path) != expected_sha:
            raise RuntimeError(f"Pass B3 SHA mismatch on {src_path}")
        dst_path = OUT_DIR / f"{split}.jsonl"
        dst_path.write_bytes(src_path.read_bytes())
        output_splits[split] = {
            "bytes": dst_path.stat().st_size,
            "records": in_stage["splits"][split]["records"],
            "sha256": _sha256_file(dst_path),
            "source": (
                f"data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
                f"/pass-b3-realism-drifts/{split}.jsonl"
            ),
            "sourceSha256": expected_sha,
        }

    syn_src = IN_DIR / "synthetic-train.jsonl"
    syn_expected_sha = in_stage["splits"]["synthetic-train"]["sha256"]
    if _sha256_file(syn_src) != syn_expected_sha:
        raise RuntimeError(f"Pass B3 SHA mismatch on {syn_src}")

    syn_dst = OUT_DIR / "synthetic-train.jsonl"
    counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    total_regions = 0
    total_changed_centroids = 0
    written = 0

    with (
        syn_src.open("r", encoding="utf-8") as fin,
        syn_dst.open("w", encoding="utf-8", newline="\n") as fout,
    ):
        for line in fin:
            row = json.loads(line)
            did = row["documentId"]
            before_pages = pages_from_record(row)
            jittered_pages, receipt = apply_paddle_layout_jitter(
                before_pages, policy=policy, identity=did
            )
            raw_check = serialize(jittered_pages, geometry="none")
            if raw_check != row["joinedRawText"]:
                raise RuntimeError(f"Layout jitter mutated joinedRawText on {did}")

            framed = serialize_pages(jittered_pages, geometry="centroid")
            pos = "\n\n".join(framed)
            bbox = serialize(jittered_pages, geometry="bbox")

            # Use exact pinned PageBudget whenever any page could approach 6,144 tokens
            # or previously carried a page-budget cut.
            had_cut = row["positionedText6144"] != row["positionedText"]
            if had_cut or any(len(pg_txt) > 12000 for pg_txt in framed):
                bounded = budget.apply([framed])[0]
                pos6144 = bounded.text
                if bounded.cuts:
                    counts["page_budget_cuts"] += 1
            else:
                pos6144 = pos

            row["pages"] = pages_to_dicts(jittered_pages)
            row["bboxText"] = bbox
            row["positionedText"] = pos
            row["positionedTextSha256"] = _sha256_str(pos)
            row["positionedText6144"] = pos6144
            row["positionedText6144Sha256"] = _sha256_str(pos6144)
            row["layoutJitter"] = receipt

            for page_meta in receipt["pages"]:
                mode_counts[page_meta["mode"]] += 1
                total_changed_centroids += page_meta["changedCentroids"]
                total_regions += page_meta["totalRegions"]
                counts["pages"] += 1

            counts["documents"] += 1
            row_json = json.dumps(
                row, ensure_ascii=False, allow_nan=False, sort_keys=False, separators=(",", ":")
            )
            fout.write(row_json + "\n")
            written += 1

    output_splits["synthetic-train"] = {
        "bytes": syn_dst.stat().st_size,
        "records": written,
        "sha256": _sha256_file(syn_dst),
        "source": (
            "data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
            "/pass-b3-realism-drifts/synthetic-train.jsonl"
        ),
        "sourceSha256": syn_expected_sha,
    }

    changed_frac = total_changed_centroids / max(1, total_regions)
    cert_path = OUT_DIR / "certificate.json"
    cert_payload = {
        "pass": "r33-pass-b2-offline-coherent-paddle-jitter",
        "createdAt": datetime.now(UTC).isoformat(),
        "policy": policy.model_dump(mode="json"),
        "counts": dict(sorted(counts.items())),
        "pageModes": dict(sorted(mode_counts.items())),
        "totalRegions": total_regions,
        "totalChangedCentroids": total_changed_centroids,
        "changedCentroidFraction": round(changed_frac, 6),
    }
    cert_path.write_text(
        json.dumps(cert_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    stage_payload = {
        "createdAt": datetime.now(UTC).isoformat(),
        "parentStage": (
            "data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
            "/pass-b3-realism-drifts/stage.json"
        ),
        "parentStageSha256": _sha256_file(IN_DIR / "stage.json"),
        "certificateSha256": _sha256_file(cert_path),
        "task": in_stage["task"],
        "decoderContract": {
            "schema.json": _sha256_file(OUT_DIR / "schema.json"),
            "task-constraints.json": _sha256_file(OUT_DIR / "task-constraints.json"),
        },
        "policy": policy.model_dump(mode="json"),
        "counts": dict(sorted(counts.items())),
        "pageModes": dict(sorted(mode_counts.items())),
        "changedCentroidFraction": round(changed_frac, 6),
        "splits": output_splits,
        "status": "track-a-plus-b2-b3-staged-complete",
    }
    (OUT_DIR / "stage.json").write_text(
        json.dumps(stage_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    elapsed = time.perf_counter() - t0
    print(f"Pass B2 completed in {elapsed:.2f}s -> {OUT_DIR}")
    print(f"  docs={counts['documents']} pages={counts['pages']} cuts={counts['page_budget_cuts']}")
    print(f"  page_modes={dict(sorted(mode_counts.items()))}")
    print(
        f"  changed_centroids={total_changed_centroids:,}/{total_regions:,} "
        f"({100 * changed_frac:.2f}%)"
    )
    return stage_payload


if __name__ == "__main__":
    run_pass_b2()
