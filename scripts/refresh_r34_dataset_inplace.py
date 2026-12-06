"""In-place R34 dataset refresh adding `bookingNumber`, `numberOfOriginals`, and `serviceMode`.

Applies the 707 audited Gemini 4 Hydrogen parent labels across:
  - `real-train.jsonl` (600 records)
  - `validation.jsonl` (60 records)
  - `synthetic-train.jsonl` (11,052 records), projecting each descendant's freshly synthesized
    `bookingNumber` via exact native-source -> `rendered.json` `proof` spans (with strict
    spatial box-anchor resolution for the 7 `syn_r32_rider_*` records whose `rendered.json` has
    empty `proof`) and inheriting verified unedited `numberOfOriginals` & `serviceMode`.

Fail-closed guarantees:
  - 100.0% of populated `bookingNumber` values MUST appear verbatim in `joinedRawText`.
  - 100.0% of all 11,712 targets MUST validate strictly and canonicalize under
    `bill_of_lading_extraction_r34_reduced_direct`.
  - Atomic writes for JSONL splits, `task-constraints.json`, `schema.json`, and `manifest.json`.
  - Historical R33 curated datasets are NEVER touched.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from document_ocr.hashing import canonical_json_bytes, sha256_bytes  # noqa: E402
from document_ocr.training.tasks import (  # noqa: E402
    RelationExplicitTaskConstraints,
    get_training_task,
)


def _atomic_replace_bytes(path: Path, payload: bytes) -> None:
    """Atomically replace an existing file via sibling temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

R34_DIR = _PROJECT_ROOT / "data/curated/mpci-bl-r34-paddle-spatial-v1"
LABELS_PATH = _PROJECT_ROOT / "artifacts/r34-field-labeling/parent-707-labels.jsonl"
CATALOG_JSON = _PROJECT_ROOT / "artifacts/synthesis-campaigns/r32-20261128/catalog.json"
R34_TASK_NAME = "bill_of_lading_extraction_r34_reduced_direct"

_BAD_BOOKING_RE = re.compile(
    r"^(?:n/?a|none|nil|null|tba|tbd|x+|-+|\.+|\*+|or|\(or\))$|"
    r"\b(?:booking|shipper|consignee|notify|vessel|voyage|export\s+ref|port\s+of)\b",
    re.I,
)
_COUNT_TOKEN_MAP: dict[int, tuple[str, ...]] = {
    0: ("0", "zero", "nil", "none"),
    1: ("1", "one"),
    2: ("2", "two"),
    3: ("3", "three"),
    4: ("4", "four"),
    5: ("5", "five"),
    6: ("6", "six"),
    7: ("7", "seven"),
    8: ("8", "eight"),
    9: ("9", "nine"),
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _serialize_jsonl_bytes(records: list[dict[str, Any]]) -> bytes:
    return (
        "\n".join(json.dumps(rec, ensure_ascii=False, allow_nan=False) for rec in records) + "\n"
    ).encode("utf-8")


def _find_parent_booking_anchor(
    p_doc: dict[str, Any],
    p_bk: str,
) -> tuple[int, int, int, int, str]:
    """Locate (page_idx, region_idx, char_start, char_end, region_text) of `p_bk` in `p_doc`."""
    pages = p_doc.get("pages") or []
    hits: list[tuple[int, int, int, int, str, float, float]] = []
    bk_captions: list[tuple[int, float, float]] = []

    for p_idx, page in enumerate(pages):
        pw = max(float(page.get("width") or 1.0), 1.0)
        ph = max(float(page.get("height") or 1.0), 1.0)
        for r_idx, reg in enumerate(page.get("regions") or []):
            txt = str(reg.get("text") or "")
            box = reg.get("box") or [0.0, 0.0, 0.0, 0.0]
            cx = 0.5 * (float(box[0]) + float(box[2])) / pw
            cy = 0.5 * (float(box[1]) + float(box[3])) / ph
            if re.search(r"(?i)\b(?:booking|bkg|b/n)\b", txt):
                bk_captions.append((p_idx, cx, cy))
            pos = txt.find(p_bk)
            if pos < 0:
                pos = txt.lower().find(p_bk.lower())
            if pos >= 0:
                hits.append((p_idx, r_idx, pos, pos + len(p_bk), txt, cx, cy))

    if not hits:
        raise ValueError(
            f"Booking anchor {p_bk!r} not found in pages of {p_doc.get('documentId')}"
        )
    if len(hits) == 1:
        h = hits[0]
        return (h[0], h[1], h[2], h[3], h[4])

    def _score(h: tuple[int, int, int, int, str, float, float]) -> tuple[int, float]:
        p_idx, _, _, _, txt, cx, cy = h
        if re.search(r"(?i)\b(?:booking|bkg|b/n)\b", txt):
            return (0, 0.0)
        if bk_captions:
            dists = [
                abs(cx - ccx) * 1.5
                + abs(cy - ccy) * 2.0
                + (0.0 if cy >= ccy - 0.015 else 0.5)
                for cp, ccx, ccy in bk_captions
                if cp == p_idx
            ]
            if dists:
                return (1, min(dists))
        return (2, cy)

    hits.sort(key=_score)
    best = hits[0]
    return (best[0], best[1], best[2], best[3], best[4])


def _find_native_booking_span(
    real_doc: dict[str, Any] | None,
    native_doc: dict[str, Any],
    p_bk: str,
) -> tuple[int, int, int, int, str, float, float]:
    """Map parent booking span onto pre-render `native_doc` (page, reg, start, end, txt, x, y)."""
    if real_doc is None:
        p_idx, r_idx, c_start, c_end, txt = _find_parent_booking_anchor(native_doc, p_bk)
        n_page = native_doc["pages"][p_idx]
        nb = n_page["regions"][r_idx]["box"]
        ncx = 0.5 * (float(nb[0]) + float(nb[2])) / max(float(n_page["width"]), 1.0)
        ncy = 0.5 * (float(nb[1]) + float(nb[3])) / max(float(n_page["height"]), 1.0)
        return (p_idx, r_idx, c_start, c_end, txt, ncx, ncy)

    rp_idx, rr_idx, rc_start, rc_end, r_txt = _find_parent_booking_anchor(real_doc, p_bk)
    r_page = real_doc["pages"][rp_idx]
    rb = r_page["regions"][rr_idx]["box"]
    rcx = 0.5 * (float(rb[0]) + float(rb[2])) / max(float(r_page["width"]), 1.0)
    rcy = 0.5 * (float(rb[1]) + float(rb[3])) / max(float(r_page["height"]), 1.0)
    prefix = r_txt[:rc_start]
    suffix = r_txt[rc_end:]

    n_page = native_doc["pages"][rp_idx]
    nw = max(float(n_page["width"]), 1.0)
    nh = max(float(n_page["height"]), 1.0)
    best_dist = 999.0
    best_idx = -1
    best_txt = ""
    best_cx, best_cy = rcx, rcy
    for idx, rg in enumerate(n_page["regions"]):
        nb = rg["box"]
        ncx = 0.5 * (float(nb[0]) + float(nb[2])) / nw
        ncy = 0.5 * (float(nb[1]) + float(nb[3])) / nh
        dist = abs(ncx - rcx) + abs(ncy - rcy)
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
            best_txt = str(rg.get("text") or "")
            best_cx, best_cy = ncx, ncy

    if best_dist > 0.025 or best_idx < 0:
        raise ValueError(
            f"Could not match real-doc booking box ({rcx:.3f},{rcy:.3f}) to native_doc "
            f"(min_dist={best_dist:.4f})"
        )

    if rc_start == 0 and rc_end == len(r_txt):
        return (rp_idx, best_idx, 0, len(best_txt), best_txt, best_cx, best_cy)
    if prefix and best_txt.startswith(prefix):
        has_suf = bool(suffix and best_txt.endswith(suffix))
        end_pos = len(best_txt) - len(suffix) if has_suf else len(best_txt)
        return (rp_idx, best_idx, len(prefix), end_pos, best_txt, best_cx, best_cy)
    if prefix and best_txt.lower().startswith(prefix.lower()):
        return (rp_idx, best_idx, len(prefix), len(best_txt), best_txt, best_cx, best_cy)
    return (rp_idx, best_idx, 0, len(best_txt), best_txt, best_cx, best_cy)


def _reconstruct_booking_from_rendered(
    *,
    rendered: dict[str, Any],
    anchor: tuple[int, int, int, int, str, float, float],
    raw_text: str,
) -> tuple[str, str]:
    """Project native booking span via `rendered.json` proof (or box-anchor if proof is empty)."""
    page_idx, region_idx, c_start, c_end, native_reg_text, ncx, ncy = anchor
    proof_entries = rendered.get("proof") or []

    if proof_entries:
        spans_on_reg: list[tuple[int, int, str]] = []
        for entry in proof_entries:
            after = str(entry.get("after") or "")
            for sp in entry.get("spans") or []:
                if sp.get("page") == page_idx and sp.get("region") == region_idx:
                    spans_on_reg.append((int(sp["start"]), int(sp["end"]), after))
        overlapping = sorted(
            (s for s in spans_on_reg if s[1] > c_start and s[0] < c_end),
            key=lambda x: x[0],
        )
        if not overlapping:
            val = native_reg_text[c_start:c_end].strip()
            method = "proof_unmodified_native"
        elif len(overlapping) == 1 and overlapping[0][0] == c_start and overlapping[0][1] == c_end:
            val = overlapping[0][2].strip()
            method = "proof_exact_single"
        else:
            pieces: list[str] = []
            cursor = c_start
            for s, e, aft in overlapping:
                if s < cursor:
                    raise ValueError(f"Overlapping proof edits on ({page_idx},{region_idx})")
                if s > cursor:
                    pieces.append(native_reg_text[cursor:s])
                pieces.append(aft)
                cursor = min(e, c_end)
            if cursor < c_end:
                pieces.append(native_reg_text[cursor:c_end])
            val = "".join(pieces).strip()
            method = f"proof_composed_{len(overlapping)}"
    else:
        # Only the 7 `syn_r32_rider_*` records have empty `proof`; resolve by exact (cx, cy) box
        # right below the Booking caption on `rendered["pages"][page_idx]`.
        r_page = rendered["pages"][page_idx]
        rw = max(float(r_page["width"]), 1.0)
        rh = max(float(r_page["height"]), 1.0)
        best_dist = 999.0
        best_txt = ""
        for rg in r_page["regions"]:
            b = rg["box"]
            rcx = 0.5 * (float(b[0]) + float(b[2])) / rw
            rcy = 0.5 * (float(b[1]) + float(b[3])) / rh
            dist = abs(rcx - ncx) + abs(rcy - ncy)
            if dist < best_dist:
                best_dist = dist
                best_txt = str(rg.get("text") or "")
        if best_dist > 0.03:
            raise ValueError(
                f"Empty-proof rendered box too far from ({ncx:.3f},{ncy:.3f}): {best_dist:.4f}"
            )
        val = best_txt.strip()
        method = "empty_proof_spatial_box"

    if not val or _BAD_BOOKING_RE.search(val):
        raise ValueError(f"Invalid projected bookingNumber {val!r} via {method}")
    if val not in raw_text:
        raise ValueError(f"Projected booking {val!r} ({method}) not verbatim in joinedRawText")
    return val, method


def _verify_originals_grounded(count: int, raw_text: str) -> None:
    low = raw_text.lower()
    tokens = _COUNT_TOKEN_MAP.get(count, (str(count),))
    if not any(re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", low) for tok in tokens):
        raise ValueError(f"numberOfOriginals={count} has no matching token {tokens} in raw OCR")


def _extract_package_and_container_tokens(
    records: list[dict[str, Any]],
) -> tuple[set[str], set[str]]:
    pkg_tokens: set[str] = set()
    ctr_tokens: set[str] = set()
    for rec in records:
        target = rec["target"]
        for goods in target.get("goodsItemDetails") or []:
            for pkg in goods.get("numberAndTypeOfPackages") or []:
                tok = pkg.get("typeCategory")
                if tok is not None:
                    pkg_tokens.add(str(tok))
        for ctr in target.get("containerInformation") or []:
            tok = ctr.get("typeCategory")
            if tok is not None:
                ctr_tokens.add(str(tok))
    return pkg_tokens, ctr_tokens


def _apply_r34_fields(
    target: dict[str, Any],
    *,
    booking_number: str | None,
    number_of_originals: int | None,
    service_mode: dict[str, str] | None,
    r34_task: Any,
) -> dict[str, Any]:
    updated = dict(target)
    if booking_number is not None:
        updated["bookingNumber"] = booking_number
    else:
        updated.pop("bookingNumber", None)
    if number_of_originals is not None:
        updated["numberOfOriginals"] = number_of_originals
    else:
        updated.pop("numberOfOriginals", None)
    if service_mode is not None:
        updated["serviceMode"] = dict(service_mode)
    else:
        updated.pop("serviceMode", None)
    return r34_task.canonicalize(updated)


def _split_r34_coverage(records: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "bookingNumber": sum(1 for r in records if r["target"].get("bookingNumber") is not None),
        "numberOfOriginals": sum(
            1 for r in records if r["target"].get("numberOfOriginals") is not None
        ),
        "serviceMode": sum(1 for r in records if r["target"].get("serviceMode") is not None),
        "serviceModeLoadMode": sum(
            1
            for r in records
            if isinstance(r["target"].get("serviceMode"), dict)
            and r["target"]["serviceMode"].get("loadMode") is not None
        ),
        "serviceModeHandover": sum(
            1
            for r in records
            if isinstance(r["target"].get("serviceMode"), dict)
            and r["target"]["serviceMode"].get("originHandover") is not None
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refresh R34 curated dataset in-place.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report stats without modifying any files on disk.",
    )
    args = parser.parse_args(argv)

    r34_task = get_training_task(R34_TASK_NAME)
    label_rows = _load_jsonl(LABELS_PATH)
    if len(label_rows) != 707 or not all(r.get("status") == "ok" for r in label_rows):
        raise RuntimeError(
            f"Expected 707 ok rows in {LABELS_PATH}, got {len(label_rows)}"
        )
    parent_labels = {str(r["documentId"]): r for r in label_rows}
    if len(parent_labels) != 707:
        raise RuntimeError("Duplicate documentId entries in parent-707-labels.jsonl")

    real_train = _load_jsonl(R34_DIR / "real-train.jsonl")
    validation = _load_jsonl(R34_DIR / "validation.jsonl")
    synth_train = _load_jsonl(R34_DIR / "synthetic-train.jsonl")

    real_by_id = {str(r["documentId"]): r for r in real_train + validation}

    # Load native Paddle sources for synthetic parents from R32 catalog.
    cat = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))
    templates = cat["templates"]
    synth_pids = {str(r["sourceDocumentId"]) for r in synth_train}
    native_anchors: dict[str, tuple[int, int, int, int, str, float, float]] = {}
    for pid in sorted(synth_pids):
        pl = parent_labels[pid]
        if pl["bookingNumber"] is None:
            continue
        tpl_meta = json.loads(
            (_PROJECT_ROOT / templates[pid]["template"]["path"]).read_text(encoding="utf-8")
        )
        native_doc = json.loads(
            (_PROJECT_ROOT / tpl_meta["source"]["path"]).read_text(encoding="utf-8")
        )
        native_anchors[pid] = _find_native_booking_span(
            real_by_id.get(pid),
            native_doc,
            str(pl["bookingNumber"]),
        )

    # 1. Refresh real-train & validation
    for split_name, rows in (("real-train", real_train), ("validation", validation)):
        for rec in rows:
            did = str(rec["documentId"])
            pl = parent_labels[did]
            raw = str(rec.get("joinedRawText") or "")
            bk = pl["bookingNumber"]
            orig = pl["numberOfOriginals"]
            svc = pl["serviceMode"]
            if bk is not None and bk not in raw:
                raise ValueError(f"{split_name} {did}: booking {bk!r} not verbatim in raw OCR")
            if orig is not None:
                _verify_originals_grounded(int(orig), raw)
            rec["target"] = _apply_r34_fields(
                rec["target"],
                booking_number=bk,
                number_of_originals=orig,
                service_mode=svc,
                r34_task=r34_task,
            )

    # 2. Refresh synthetic-train (11,052 records)
    booking_methods: Counter[str] = Counter()
    for rec in synth_train:
        did = str(rec["documentId"])
        pid = str(rec["sourceDocumentId"])
        pl = parent_labels[pid]
        raw = str(rec.get("joinedRawText") or "")

        bk_val: str | None = None
        if pl["bookingNumber"] is not None:
            rend_rel = ((rec.get("evidence") or {}).get("rendered") or {}).get("path")
            if not rend_rel:
                raise ValueError(f"Synthetic record {did} missing evidence.rendered.path")
            rendered = json.loads((_PROJECT_ROOT / rend_rel).read_text(encoding="utf-8"))
            bk_val, method = _reconstruct_booking_from_rendered(
                rendered=rendered,
                anchor=native_anchors[pid],
                raw_text=raw,
            )
            booking_methods[method] += 1
        else:
            booking_methods["parent_none"] += 1

        orig_val = pl["numberOfOriginals"]
        if orig_val is not None:
            _verify_originals_grounded(int(orig_val), raw)

        svc_val = pl["serviceMode"]
        if (
            isinstance(svc_val, dict)
            and svc_val.get("loadMode") == "BREAKBULK"
            and rec["target"].get("containerInformation")
        ):
            raise ValueError(f"Synthetic record {did} has BREAKBULK with containers")

        rec["target"] = _apply_r34_fields(
            rec["target"],
            booking_number=bk_val,
            number_of_originals=orig_val,
            service_mode=svc_val,
            r34_task=r34_task,
        )

    # 3. Rebuild exact canonical task-constraints.json & schema.json
    prev_constraints = json.loads((R34_DIR / "task-constraints.json").read_text(encoding="utf-8"))
    pkg_tokens, ctr_tokens = _extract_package_and_container_tokens(synth_train + real_train)
    constraints = RelationExplicitTaskConstraints.model_validate(
        {
            "schemaVersion": 1,
            "task": R34_TASK_NAME,
            "basePromptSchemaSha256": r34_task.base_prompt_schema_sha256(),
            "targetSchemaSha256": sha256_bytes(canonical_json_bytes(r34_task.target_schema())),
            "packageRegistrySha256": prev_constraints["packageRegistrySha256"],
            "containerRegistrySha256": prev_constraints["containerRegistrySha256"],
            "packageCategoryTokens": tuple(sorted(pkg_tokens)),
            "containerCategoryTokens": tuple(sorted(ctr_tokens)),
        },
        strict=True,
    )
    constraints_bytes = canonical_json_bytes(constraints.model_dump(mode="json")) + b"\n"
    bound_task = r34_task.bind_constraints(constraints)
    schema_bytes = (bound_task.prompt_schema_json() + "\n").encode("utf-8")

    real_bytes = _serialize_jsonl_bytes(real_train)
    val_bytes = _serialize_jsonl_bytes(validation)
    synth_bytes = _serialize_jsonl_bytes(synth_train)

    summary = {
        "dry_run": args.dry_run,
        "task": R34_TASK_NAME,
        "counts": {
            "real-train": len(real_train),
            "validation": len(validation),
            "synthetic-train": len(synth_train),
        },
        "r34_coverage": {
            "real-train": _split_r34_coverage(real_train),
            "validation": _split_r34_coverage(validation),
            "synthetic-train": _split_r34_coverage(synth_train),
        },
        "synthetic_booking_projection_methods": dict(booking_methods),
        "sha256": {
            "real-train.jsonl": sha256_bytes(real_bytes),
            "validation.jsonl": sha256_bytes(val_bytes),
            "synthetic-train.jsonl": sha256_bytes(synth_bytes),
            "task-constraints.json": sha256_bytes(constraints_bytes),
            "schema.json": sha256_bytes(schema_bytes),
        },
        "vocab_counts": {
            "packageCategoryTokens": len(pkg_tokens),
            "containerCategoryTokens": len(ctr_tokens),
        },
    }

    if not args.dry_run:
        _atomic_replace_bytes(R34_DIR / "real-train.jsonl", real_bytes)
        _atomic_replace_bytes(R34_DIR / "validation.jsonl", val_bytes)
        _atomic_replace_bytes(R34_DIR / "synthetic-train.jsonl", synth_bytes)
        _atomic_replace_bytes(R34_DIR / "task-constraints.json", constraints_bytes)
        _atomic_replace_bytes(R34_DIR / "schema.json", schema_bytes)

        manifest_path = R34_DIR / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["task"] = R34_TASK_NAME
        manifest["aggregateRecords"]["real-train"]["sha256"] = summary["sha256"]["real-train.jsonl"]
        manifest["aggregateRecords"]["validation"]["sha256"] = summary["sha256"]["validation.jsonl"]
        manifest["aggregateRecords"]["synthetic-train"]["sha256"] = summary["sha256"][
            "synthetic-train.jsonl"
        ]
        if "taskConstraints" in manifest and isinstance(manifest["taskConstraints"], dict):
            manifest["taskConstraints"]["sha256"] = summary["sha256"]["task-constraints.json"]
        if "schema" in manifest and isinstance(manifest["schema"], dict):
            manifest["schema"]["sha256"] = summary["sha256"]["schema.json"]
        for sp in ("real-train", "validation", "synthetic-train"):
            manifest.setdefault("coverage", {}).setdefault(sp, {}).update(
                summary["r34_coverage"][sp]
            )
        manifest["r34FieldExpansion"] = {
            "updatedAt": datetime.now(UTC).isoformat(),
            "task": R34_TASK_NAME,
            "addedFields": ["bookingNumber", "numberOfOriginals", "serviceMode"],
            "parentLabelingArtifact": {
                "path": "artifacts/r34-field-labeling/parent-707-labels.jsonl",
                "sha256": sha256_bytes(LABELS_PATH.read_bytes()),
                "parentsLabeled": 707,
                "model": "google/gemini-4-hydrogen",
            },
            "syntheticBookingProjectionMethods": dict(booking_methods),
            "verbatimBookingGroundingRate": 1.0,
            "r34Coverage": summary["r34_coverage"],
        }
        manifest_bytes = (
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        ).encode("utf-8")
        _atomic_replace_bytes(manifest_path, manifest_bytes)
        summary["sha256"]["manifest.json"] = sha256_bytes(manifest_bytes)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
