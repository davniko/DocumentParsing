"""R33 Pass A2 + A4: 12-field source-casing migration + R33 document-logical key ordering."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import time
from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from document_ocr.hashing import canonical_json_bytes, sha256_bytes
from document_ocr.label_schemas.bill_of_lading_r33 import order_r33_target
from document_ocr.labeling_agents.source_casing import (
    PrintedCaseIndex,
    case_key,
    recover_case,
)
from document_ocr.training.tasks import (
    RelationExplicitTaskConstraints,
    get_training_task,
)

ROOT = Path(__file__).resolve().parents[2]
STAGING_ROOT = ROOT / "data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
IN_DIR = STAGING_ROOT / "pass-a3-ports"
OUT_DIR = STAGING_ROOT / "pass-a2-a4-track-a-final"
R32_MANIFEST_PATH = ROOT / "data/curated/mpci-bl-r32-paddle-centroids-v1/manifest.json"
R32_CONSTRAINTS_PATH = (
    ROOT / "data/curated/mpci-bl-r32-paddle-centroids-v1/task-constraints.json"
)
R33_TASK_NAME = "bill_of_lading_extraction_r33_reduced_direct"

# Explicitly reviewed validation primary-box decisions (inspected directly against OCR regions).
_REVIEWED_CASING_OVERRIDES: dict[str, dict[str, str]] = {
    "doc_13ea92fa": {"/transport/vesselName": "CMA CGM MONTREAL"},
    "doc_217e911a": {"/placeOfIssue/name": "MILANO"},
    "doc_5fa29caa": {"/route/portOfDischarge/name": "SOKHNA PORT"},
    "doc_61d1d525": {"/goodsItemDetails/0/origin/name": "RUSSIAN"},
    "doc_7a02e126": {"/route/portOfDischarge/name": "PORT SAID"},
    "doc_7f6df7bd": {"/route/placeOfDelivery/name": "Damietta"},
}

_ROLE_CAPTIONS: dict[str, re.Pattern[str]] = {
    "/placeOfIssue/name": re.compile(
        r"PLACE\s+(?:(?:AND\s+(?:DATE|CLATE)\s+)?OF\s+)?ISSUE"
        r"|DATE\s*(?:&|AND)\s*PLACE\s+(?:OF\s+)?ISSUED?"
        r"|ISSUED\s+AT|DATED\s+AT|PLACE\s+ISSUED|SIGNED\s+(?:AT|ON\s+BEHALF)",
        re.I,
    ),
    "/freight/paymentPlace/name": re.compile(
        r"FREIGHT\s+(?:PAYABLE|TO\s+BE\s+PAID)\s+AT"
        r"|PAYABLE\s+AT|PAYMENT\s+PLACE|FREIGHT\s+AND\s+CHARGES",
        re.I,
    ),
    "/transport/vesselName": re.compile(
        r"VESSEL|OCEAN\s+VESSEL|MOTHER\s+VESSEL|CARRIAGE\s+BY", re.I
    ),
    "/route/placeOfReceipt/name": re.compile(
        r"PLACE\s+OF\s+RECEIPT|PRE-?CARRIAGE|RECEIPT", re.I
    ),
    "/route/portOfLoading/name": re.compile(
        r"POR[TL]\s+OF\s+L[OA]ADING|PORT\s+OF\s+LADING|LOADING\s+PORT|LOAD\s+PORT",
        re.I,
    ),
    "/route/transshipmentPort/name": re.compile(
        r"TRANSSHIPMENT|TRANSHIPMENT|\bVIA\b", re.I
    ),
    "/route/portOfDischarge/name": re.compile(
        r"PORT\s+OF\s+DISCHARGE|DISCHARGE\s+PORT|PORT\s+OF\s+UNLOADING", re.I
    ),
    "/route/placeOfDelivery/name": re.compile(
        r"PLACE\s+OF\s+(?:FINAL\s+)?DELIVERY|FINAL\s+PLACE\s+OF\s+DELIVERY", re.I
    ),
    "/route/finalDestination/name": re.compile(
        r"FINAL\s+DESTINATION|ONWARD\s+INLAND|IN\s+TRANSIT\s+TO", re.I
    ),
    "origin": re.compile(
        r"\bORIGIN\b|MADE\s+IN|COUNTRY\s+OF\s+ORIGIN"
        r"|EXPORTER\s+(?:REGISTRATION\s+)?COUNTRY"
        r"|MANUFACTURED\s+(?:AT|IN)|PRODUCT\s+OF",
        re.I,
    ),
    "contactName": re.compile(
        r"ATTN|CONTACT|PIC|CONSIGNEE|NOTIFY|SHIPPER|AGENT|DELIVERY", re.I
    ),
}

_NUMBERED_CLAUSE_RE = re.compile(r"^\s*\d+\.\s")
_MULTIMODAL_PLACE_HEADER_RE = re.compile(
    r"^\s*Place\s+of\s+(?:Receipt|Delivery|Issue)", re.I
)
_LEGAL_BOILERPLATE_RE = re.compile(
    r"surrender|discretion|governed|courts|tariff|witness\s+whereof"
    r"|returned\s+to\s+(?:the\s+)?origin",
    re.I,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _target_pointer(path: str) -> str:
    cleaned = path.removeprefix("documentPatch.")
    return "/" + re.sub(r"\[(\d+)\]", r".\1", cleaned).replace(".", "/")


@lru_cache(maxsize=64)
def _read_catalog(rel: str) -> dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


@lru_cache(maxsize=512)
def _read_template(rel: str) -> dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _iter_12_literal_fields(target: dict[str, Any]):
    place_of_issue = target.get("placeOfIssue")
    if isinstance(place_of_issue, dict) and place_of_issue.get("name"):
        yield "/placeOfIssue/name", place_of_issue["name"]
    freight = target.get("freight") or {}
    payment_place = freight.get("paymentPlace")
    if isinstance(payment_place, dict) and payment_place.get("name"):
        yield "/freight/paymentPlace/name", payment_place["name"]
    transport = target.get("transport") or {}
    if transport.get("vesselName"):
        yield "/transport/vesselName", transport["vesselName"]
    route = target.get("route") or {}
    for role in (
        "placeOfReceipt",
        "portOfLoading",
        "transshipmentPort",
        "portOfDischarge",
        "placeOfDelivery",
        "finalDestination",
    ):
        loc = route.get(role)
        if isinstance(loc, dict) and loc.get("name"):
            yield f"/route/{role}/name", loc["name"]
    for role, val in (target.get("parties") or {}).items():
        entries = enumerate(val) if isinstance(val, list) else [(None, val)]
        for idx, party in entries:
            if isinstance(party, dict):
                contact = (party.get("contactDetails") or {}).get("contactName")
                if contact:
                    prefix = f"/parties/{role}" + (f"/{idx}" if idx is not None else "")
                    yield f"{prefix}/contactDetails/contactName", contact
    for gi, goods in enumerate(target.get("goodsItemDetails") or []):
        origin = goods.get("origin")
        if isinstance(origin, dict) and origin.get("name"):
            yield f"/goodsItemDetails/{gi}/origin/name", origin["name"]
        for hi, text in enumerate(goods.get("handlingInstructions") or []):
            yield f"/goodsItemDetails/{gi}/handlingInstructions/{hi}", text


def _assign_ptr(target: dict[str, Any], ptr: str, value: str) -> None:
    parts = ptr.strip("/").split("/")
    cur: Any = target
    for part in parts[:-1]:
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    last = parts[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


def _recover_with_semicolon(
    ptr: str,
    value: str,
    full_idx: PrintedCaseIndex,
    owned_idx: PrintedCaseIndex | None,
) -> dict[str, Any]:
    res = recover_case(value, full_idx, owned=owned_idx)
    if "unresolved" not in res:
        return res
    if ptr.endswith("/contactName") and "; " in value:
        parts = value.split("; ")
        recovered = []
        for part in parts:
            sub = recover_case(part, full_idx, owned=owned_idx)
            if "unresolved" in sub:
                return res
            recovered.append(sub["value"])
        return {"value": "; ".join(recovered), "method": "semicolon_contact_parts"}
    return res


def _column_grouped_text(row: dict[str, Any]) -> str:
    """Reconstruct vertically contiguous column blocks without interleaving adjacent columns."""

    blocks: list[str] = []
    for pg in row["pages"]:
        w = max(pg.get("width", 1000), 1)
        h = max(pg.get("height", 1000), 1)
        # Each chain stores [last_x1, last_y1, list_of_texts]
        chains: list[list[Any]] = []
        for reg in pg["regions"]:
            bx = reg["box"]
            x1, y1 = bx[0] / w, bx[1] / h
            best_idx: int | None = None
            best_dist = 1e9
            for idx, ch in enumerate(chains):
                dx = abs(x1 - ch[0])
                dy = y1 - ch[1]
                if dx <= 0.035 and -0.005 <= dy <= 0.035:
                    dist = dx * 2.0 + max(0.0, dy)
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = idx
            if best_idx is not None:
                chains[best_idx][0] = x1
                chains[best_idx][1] = y1
                chains[best_idx][2].append(reg["text"])
            else:
                chains.append([x1, y1, [reg["text"]]])
        for _, _, lines in chains:
            blocks.append(" ".join(lines))
    return "\n\n".join(blocks)


def _get_owned_regions_ordered(
    row: dict[str, Any], split: str, default_catalog_path: str
) -> dict[str, list[tuple[int, int, str]]]:
    """Return owned (page, region_idx, text) tuples in document order per JSON pointer."""

    refs: dict[str, set[tuple[int, int]]] = {}
    if split == "synthetic-train":
        ev = row.get("evidence") or {}
        if "rendered" not in ev or "candidate" not in ev or "catalog" not in ev:
            return {}
        rendered_p = ROOT / ev["rendered"]["path"]
        cand_p = ROOT / ev["candidate"]["path"]
        if not rendered_p.is_file() or not cand_p.is_file():
            return {}
        rendered = json.loads(rendered_p.read_text(encoding="utf-8"))
        cand = json.loads(cand_p.read_text(encoding="utf-8"))
        if (
            cand.get("status") == "REVIEWED_SOURCE_PRESERVING_REBASE"
            or "proof" not in cand
            or "edits" not in cand["proof"]
        ):
            return {}
        paths: dict[str, set[str]] = {
            f"{e['key']}@{e['byteStart']}:{e['byteEnd']}": set(
                map(_target_pointer, e.get("targetPaths", []))
            )
            for e in cand["proof"]["edits"]
        }
        cat = _read_catalog(ev["catalog"]["path"])
        entry = cat["templates"].get(row["sourceDocumentId"])
        overlay = _read_template(entry["template"]["path"])["overlay"] if entry else {}
        for extra in overlay.get("extras", []):
            owner_key = extra.get("owner")
            if not owner_key:
                continue
            if "target" in extra:
                paths.setdefault(owner_key, set()).add(extra["target"])
            elif owner_key == "paddle:delivery_locality":
                paths.setdefault(owner_key, set()).add("/route/placeOfDelivery/name")

        # Map marksAndNumbers[0] anchor to finalDestination when the template prints
        # finalDestination inside the cargo marks block (e.g. doc_b739c4ad).
        fd_name = ((row["target"].get("route") or {}).get("finalDestination") or {}).get("name")
        marks_refs: set[tuple[int, int]] = set()
        for receipt in rendered.get("proof", []):
            owner = receipt["owner"].split(":frame:")[0]
            for ptr in paths.get(owner, ()):
                refs.setdefault(ptr, set()).update(
                    (s["page"], s["region"]) for s in receipt["spans"]
                )
            marks_prefix = "anchor:documentPatch.cargoGroups[0].marksAndNumbers[0]"
            if fd_name and owner.startswith(marks_prefix):
                marks_refs.update((s["page"], s["region"]) for s in receipt["spans"])

        if fd_name and "/route/finalDestination/name" not in refs and marks_refs:
            refs["/route/finalDestination/name"] = marks_refs

        out: dict[str, list[tuple[int, int, str]]] = {}
        for ptr, owned in refs.items():
            items: list[tuple[int, int, str]] = []
            for page in rendered.get("geometry", {}).get("pages", []):
                pi = page["page"]
                for block in page.get("blocks", []):
                    src_regs = [r for r in block.get("sourceRegions", []) if (pi, r) in owned]
                    if not src_regs:
                        continue
                    min_r = min(src_regs)
                    for frag in block.get("physicalFragments", []):
                        items.append((pi, min_r, frag["text"]))
            if items:
                items.sort(key=lambda t: (t[0], t[1]))
                out[ptr] = items
        return out

    if split == "real-train":
        cat = _read_catalog(default_catalog_path)
        entry = cat["templates"].get(row.get("sourceDocumentId"))
        if entry is None:
            return {}
        native = _read_template(entry["template"]["path"])
        source = _read_template(native["source"]["path"])
        orig = source["pages"]
        if len(orig) != len(row["pages"]) or any(
            len(a["regions"]) != len(b["regions"])
            for a, b in zip(orig, row["pages"], strict=True)
        ):
            return {}
        transfer = _read_template(native["transfer"]["path"])
        for slot in transfer["slots"]:
            overrides = [
                o
                for o in native["overlay"].get("overrides", [])
                if o["key"] == slot["key"]
                and ("byteStart" not in o or o["byteStart"] == slot["byteStart"])
                and ("byteEnd" not in o or o["byteEnd"] == slot["byteEnd"])
            ]
            rule = overrides[0] if len(overrides) == 1 else slot
            if "fragments" in rule:
                pos = [(p, i) for p, i, _ in rule["fragments"]]
            elif "regions" in rule:
                pos = [tuple(r) for r in rule["regions"]]
            else:
                pos = [
                    (s["page"], s["region"]) if isinstance(s, dict) else tuple(s[:2])
                    for s in rule.get("spans", [])
                ]
            for tp in slot.get("targetPaths", []):
                refs.setdefault(_target_pointer(tp), set()).update(pos)
        out = {}
        for ptr, pos_set in refs.items():
            items = [
                (p, i, row["pages"][p]["regions"][i]["text"])
                for p, i in sorted(pos_set)
                if p < len(row["pages"]) and i < len(row["pages"][p]["regions"])
            ]
            if items:
                out[ptr] = items
        return out
    return {}


def _is_legal_clause_caption(txt: str) -> bool:
    if _NUMBERED_CLAUSE_RE.match(txt):
        return True
    if _MULTIMODAL_PLACE_HEADER_RE.match(txt):
        return False
    return bool(_LEGAL_BOILERPLATE_RE.search(txt))


def _spatial_caption_variant(row: dict[str, Any], ptr: str, val: str) -> tuple[str | None, str]:
    cap_re = _ROLE_CAPTIONS.get(ptr)
    if cap_re is None:
        if ptr.endswith("/origin/name"):
            cap_re = _ROLE_CAPTIONS["origin"]
        elif ptr.endswith("/contactName"):
            cap_re = _ROLE_CAPTIONS["contactName"]
    if cap_re is None:
        return None, "no_caption_re"

    cands: list[tuple[int, int, float, float, str]] = []
    captions: list[tuple[int, int, float, float]] = []
    for pi, pg in enumerate(row["pages"]):
        w = max(pg.get("width", 1000), 1)
        h = max(pg.get("height", 1000), 1)
        for ri, reg in enumerate(pg["regions"]):
            txt = reg["text"]
            bx = reg["box"]
            x1, y1 = bx[0] / w, bx[1] / h
            if len(txt) <= 115 and not _is_legal_clause_caption(txt) and cap_re.search(txt):
                captions.append((pi, ri, x1, y1))
            ridx = PrintedCaseIndex(txt)
            rvars = ridx.variants(val, word_edges=True) or ridx.variants(val, word_edges=False)
            if len(rvars) == 1:
                cands.append((pi, ri, x1, y1, rvars[0]))

    if not cands:
        return None, "no_single_region_cand"
    if len({c[4] for c in cands}) == 1:
        return cands[0][4], "single_region_consensus"
    if not captions:
        return None, "no_caption"

    # Prefer page 0 on ties while still permitting exact caption matches on rider/attachment pages.
    best_score = 1e9
    best_var: str | None = None
    for ci, cri, cx, cy, cvar in cands:
        for kpi, kri, kx, ky in captions:
            if kpi != ci:
                continue
            page_penalty = 0.0 if ci == 0 else 0.05
            if cri == kri:
                score = page_penalty
            else:
                dx = cx - kx
                dy = cy - ky
                if dy < -0.025:
                    continue
                if abs(dy) <= 0.025 and 0.0 <= dx <= 0.60:
                    score = page_penalty + dx * 0.5 + abs(dy) * 3.0 + 0.005 * abs(cri - kri)
                else:
                    score = (
                        page_penalty
                        + abs(dx) * 1.5
                        + max(0.0, dy) * 3.0
                        + 0.005 * abs(cri - kri)
                    )
            if score < best_score:
                best_score = score
                best_var = cvar
    if best_var is not None and best_score < 0.45:
        return best_var, "spatial_caption_primary"
    return None, f"far_score={best_score:.3f}"


def _resolve_field_case(
    row: dict[str, Any],
    split: str,
    ptr: str,
    val: str,
    full_idx: PrintedCaseIndex,
    owned_map_holder: list[dict[str, list[tuple[int, int, str]]] | None],
    col_idx_holder: list[PrintedCaseIndex | None],
    default_catalog_path: str,
) -> tuple[str | None, str]:
    did = row["documentId"]
    # 0. Explicit reviewed override (inspected validation edge cases)
    if did[:12] in _REVIEWED_CASING_OVERRIDES and ptr in _REVIEWED_CASING_OVERRIDES[did[:12]]:
        override = _REVIEWED_CASING_OVERRIDES[did[:12]][ptr]
        if case_key(override) != case_key(val):
            raise RuntimeError(f"Reviewed override changed content on {did} {ptr}")
        return override, "reviewed_override"

    # 1. Fast path: unique match across entire document (no external provenance I/O)
    res = _recover_with_semicolon(ptr, val, full_idx, None)
    if "unresolved" not in res:
        return res["value"], f"doc_unique:{res['method']}"

    # 2. Lazy-load exact owned regions from template/render provenance
    if owned_map_holder[0] is None:
        owned_map_holder[0] = _get_owned_regions_ordered(row, split, default_catalog_path)
    owned_map = owned_map_holder[0]
    owned_items = owned_map.get(ptr)
    if not owned_items and "/handlingInstructions/" in ptr:
        owned_items = owned_map.get(ptr.rsplit("/", 1)[0])

    if owned_items:
        owned_idx = PrintedCaseIndex("\n".join(txt for _, _, txt in owned_items))
        res_owned = _recover_with_semicolon(ptr, val, full_idx, owned_idx)
        if "unresolved" not in res_owned:
            return res_owned["value"], f"owned_unique:{res_owned['method']}"
        for _, _, reg_txt in owned_items:
            pidx = PrintedCaseIndex(reg_txt)
            pres = _recover_with_semicolon(ptr, val, full_idx, pidx)
            if "unresolved" not in pres:
                return pres["value"], "owned_primary_occurrence"
        if ptr.endswith("/contactName") and "; " in val:
            parts = val.split("; ")
            recovered: list[str] = []
            ok_all = True
            for part in parts:
                found_part = None
                for _, _, reg_txt in owned_items:
                    pidx = PrintedCaseIndex(reg_txt)
                    pres = recover_case(part, full_idx, owned=pidx)
                    if "unresolved" not in pres:
                        found_part = pres["value"]
                        break
                if found_part is None:
                    ok_all = False
                    break
                recovered.append(found_part)
            if ok_all:
                return "; ".join(recovered), "owned_primary_contact_parts"

    # 3. Column-grouped reading-order reconstruction (for multi-column wrapped lines)
    if col_idx_holder[0] is None:
        col_idx_holder[0] = PrintedCaseIndex(_column_grouped_text(row))
    col_idx = col_idx_holder[0]
    res_col = _recover_with_semicolon(ptr, val, col_idx, None)
    if "unresolved" not in res_col:
        return res_col["value"], f"column_grouped:{res_col['method']}"

    # 4. Spatial caption-anchored primary box match (for val & non-template real docs)
    cap_val, cap_method = _spatial_caption_variant(row, ptr, val)
    if cap_val is not None:
        return cap_val, cap_method

    return None, "unresolved"


def run_pass_a2_a4(*, dry_run: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    in_stage = json.loads((IN_DIR / "stage.json").read_text(encoding="utf-8"))
    r32_manifest = json.loads(R32_MANIFEST_PATH.read_text(encoding="utf-8"))
    default_catalog_path = r32_manifest["templateCatalog"]["path"]
    r33_task = get_training_task(R33_TASK_NAME)

    if not dry_run:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_counts: dict[str, dict[str, int]] = {}
    unresolved_all: dict[str, list[dict[str, Any]]] = {}
    output_splits: dict[str, dict[str, Any]] = {}
    certificates: dict[str, list[dict[str, Any]]] = {}

    for split in ("validation", "real-train", "synthetic-train"):
        src_path = IN_DIR / f"{split}.jsonl"
        expected_sha = in_stage["splits"][split]["sha256"]
        if _sha256_file(src_path) != expected_sha:
            raise RuntimeError(f"Pass A3 SHA mismatch for {src_path}")

        counts: Counter[str] = Counter()
        unres: list[dict[str, Any]] = []
        split_certs: list[dict[str, Any]] = []
        dst_path = OUT_DIR / f"{split}.jsonl"
        fout = None if dry_run else dst_path.open("w", encoding="utf-8", newline="\n")
        written_rows = 0

        try:
            with src_path.open("r", encoding="utf-8") as fin:
                for line in fin:
                    row = json.loads(line)
                    did = row["documentId"]
                    full_text = "\n".join(
                        reg["text"] for pg in row["pages"] for reg in pg["regions"]
                    )
                    full_idx = PrintedCaseIndex(full_text)
                    owned_map_holder: list[
                        dict[str, list[tuple[int, int, str]]] | None
                    ] = [None]
                    col_idx_holder: list[PrintedCaseIndex | None] = [None]
                    target = copy.deepcopy(row["target"])
                    edits: list[dict[str, Any]] = []

                    for ptr, before in _iter_12_literal_fields(target):
                        counts["fields_checked"] += 1
                        after, method = _resolve_field_case(
                            row,
                            split,
                            ptr,
                            before,
                            full_idx,
                            owned_map_holder,
                            col_idx_holder,
                            default_catalog_path,
                        )
                        if after is None:
                            counts["unresolved"] += 1
                            unres.append(
                                {
                                    "documentId": did,
                                    "sourceDocumentId": row.get("sourceDocumentId", did),
                                    "path": ptr,
                                    "value": before,
                                }
                            )
                            continue
                        if case_key(after) != case_key(before):
                            raise RuntimeError(
                                f"Case recovery mutated content on {did} {ptr}: "
                                f"{before!r} -> {after!r}"
                            )
                        counts[f"method:{method}"] += 1
                        if after != before:
                            _assign_ptr(target, ptr, after)
                            counts["changed_case"] += 1
                            edits.append(
                                {
                                    "path": ptr,
                                    "before": before,
                                    "after": after,
                                    "method": method,
                                }
                            )
                        else:
                            counts["kept_case"] += 1

                    # Project through R33 direct contract (exact document-logical key ordering!)
                    canonical_r33 = r33_task.canonicalize(target)
                    ordered_r33 = order_r33_target(canonical_r33)
                    wire = r33_task.serialize_target(ordered_r33)
                    if json.loads(wire) != ordered_r33:
                        raise RuntimeError(f"R33 serialization round-trip failed on {did}")

                    if edits:
                        counts["modified_case_documents"] += 1
                        split_certs.append({"documentId": did, "edits": edits})

                    counts["documents"] += 1
                    if fout is not None:
                        row["target"] = ordered_r33
                        row_json = json.dumps(
                            row,
                            ensure_ascii=False,
                            allow_nan=False,
                            sort_keys=False,
                            separators=(",", ":"),
                        )
                        fout.write(row_json + "\n")
                        written_rows += 1
        finally:
            if fout is not None:
                fout.close()

        summary_counts[split] = dict(sorted(counts.items()))
        unresolved_all[split] = unres
        certificates[split] = split_certs
        if not dry_run:
            src_rel = (
                f"data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
                f"/pass-a3-ports/{split}.jsonl"
            )
            output_splits[split] = {
                "bytes": dst_path.stat().st_size,
                "records": written_rows,
                "sha256": _sha256_file(dst_path),
                "source": src_rel,
                "sourceSha256": expected_sha,
            }

    total_unres = sum(len(v) for v in unresolved_all.values())
    elapsed = time.perf_counter() - t0
    mode_lbl = "DRY RUN" if dry_run else "WRITE"
    print(f"Pass A2+A4 ({mode_lbl}) finished in {elapsed:.2f}s (unresolved={total_unres})")
    for split, c in summary_counts.items():
        print(
            f"  {split:16s}: docs={c.get('documents')} "
            f"checked={c.get('fields_checked')} "
            f"changed_case={c.get('changed_case', 0)} "
            f"unresolved={c.get('unresolved', 0)}"
        )
        for k, v in c.items():
            if k.startswith("method:"):
                print(f"    {k:55s}: {v}")
        if unresolved_all[split]:
            print(f"    UNRESOLVED in {split} ({len(unresolved_all[split])}):")
            for u in unresolved_all[split][:20]:
                print("     ", u)

    if total_unres > 0:
        if not dry_run:
            raise RuntimeError(
                f"Refusing to publish Pass A2+A4 with {total_unres} unresolved fields!"
            )
        return {"unresolved": unresolved_all, "counts": summary_counts}

    if dry_run:
        return {"unresolved": unresolved_all, "counts": summary_counts}

    # Rebuild R33 task-constraints.json and schema.json (document-logical property order!)
    old_constraints = json.loads(R32_CONSTRAINTS_PATH.read_text(encoding="utf-8"))
    new_constraints = {
        "schemaVersion": 1,
        "task": R33_TASK_NAME,
        "basePromptSchemaSha256": r33_task.base_prompt_schema_sha256(),
        "targetSchemaSha256": sha256_bytes(canonical_json_bytes(r33_task.target_schema())),
        "packageRegistrySha256": old_constraints["packageRegistrySha256"],
        "containerRegistrySha256": old_constraints["containerRegistrySha256"],
        "packageCategoryTokens": old_constraints["packageCategoryTokens"],
        "containerCategoryTokens": old_constraints["containerCategoryTokens"],
    }
    constraints_bytes = canonical_json_bytes(new_constraints) + b"\n"
    constraints_path = OUT_DIR / "task-constraints.json"
    constraints_path.write_bytes(constraints_bytes)

    bound_task = r33_task.bind_constraints(
        RelationExplicitTaskConstraints.model_validate_json(constraints_bytes, strict=True)
    )
    schema_bytes = bound_task.prompt_schema_json().encode("utf-8") + b"\n"
    schema_path = OUT_DIR / "schema.json"
    schema_path.write_bytes(schema_bytes)

    cert_path = OUT_DIR / "certificate.json"
    cert_payload = {
        "pass": "r33-pass-a2-12field-source-casing-and-a4-logical-order",
        "createdAt": datetime.now(UTC).isoformat(),
        "task": R33_TASK_NAME,
        "counts": summary_counts,
        "modifiedDocuments": {k: len(v) for k, v in certificates.items()},
        "validationAndRealEdits": {
            "validation": certificates["validation"],
            "real-train": certificates["real-train"],
        },
    }
    cert_path.write_text(
        json.dumps(cert_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    parent_stage_rel = (
        "data/curated/staging/mpci-bl-r33-paddle-centroids-v1/pass-a3-ports/stage.json"
    )
    stage_payload = {
        "createdAt": datetime.now(UTC).isoformat(),
        "parentStage": parent_stage_rel,
        "parentStageSha256": _sha256_file(IN_DIR / "stage.json"),
        "certificateSha256": _sha256_file(cert_path),
        "task": R33_TASK_NAME,
        "decoderContract": {
            "schema.json": _sha256_file(schema_path),
            "task-constraints.json": _sha256_file(constraints_path),
        },
        "counts": summary_counts,
        "splits": output_splits,
        "status": "track-a-staged-complete-awaiting-track-b-decision",
    }
    stage_json = (
        json.dumps(stage_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    )
    (OUT_DIR / "stage.json").write_text(stage_json, encoding="utf-8")
    print(f"Wrote verified R33 Track A staged dataset -> {OUT_DIR}")
    print(f"  schema.json           sha256={_sha256_file(schema_path)[:16]}...")
    print(f"  task-constraints.json sha256={_sha256_file(constraints_path)[:16]}...")
    return stage_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run_pass_a2_a4(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
