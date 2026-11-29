"""R33 Pass A3: unify literal printed port/facility names (Option A) on val & real-train."""

from __future__ import annotations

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

from document_ocr.label_schemas.bill_of_lading_r33 import BillOfLadingR33DirectTarget

ROOT = Path(__file__).resolve().parents[2]
STAGING_ROOT = ROOT / "data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
IN_DIR = STAGING_ROOT / "pass-a1-totals"
OUT_DIR = STAGING_ROOT / "pass-a3-ports"
R32_MANIFEST_PATH = ROOT / "data/curated/mpci-bl-r32-paddle-centroids-v1/manifest.json"

_LOC_PTRS = frozenset(
    (
        "/placeOfIssue/name",
        "/freight/paymentPlace/name",
        "/route/placeOfReceipt/name",
        "/route/portOfLoading/name",
        "/route/transshipmentPort/name",
        "/route/portOfDischarge/name",
        "/route/placeOfDelivery/name",
        "/route/finalDestination/name",
    )
)
_FAC_RE = re.compile(r"\b(?:PORT|SEAPORT|HARBOR|HARBOUR|TERMINAL|TML|ICD|CY|CFS|DEPOT)\b", re.I)

# Exhaustively reviewed literal port/facility restorations on validation (60 docs).
# Every entry is verified against role-owned OCR; captions and agent addresses are excluded.
_VAL_PORT_RESTORATIONS: dict[str, dict[str, tuple[str, str]]] = {
    "doc_4112ef7e": {
        "/placeOfIssue/name": ("HYDERABAD", "ICD HYDERABAD"),
        "/freight/paymentPlace/name": ("HYDERABAD", "ICD HYDERABAD"),
        "/route/placeOfReceipt/name": ("HYDERABAD", "ICD HYDERABAD"),
        "/route/portOfDischarge/name": ("AIN SOKHNA", "AIN SOKHNA PORT"),
        "/route/placeOfDelivery/name": ("AIN SOKHNA", "AIN SOKHNA PORT"),
    },
    "doc_4a68e8cb": {
        "/route/portOfLoading/name": ("SOHAR", "SOHAR PORT"),
        "/route/portOfDischarge/name": ("SOKHNA", "SOKHNA PORT"),
    },
    "doc_51820556": {
        "/route/placeOfDelivery/name": ("TUGHALKABAD", "ICD TUGHALKABAD"),
    },
    "doc_5d6b477c": {
        "/route/portOfLoading/name": ("AMBARLI (MARDAS)", "AMBARLI (MARDAS) PORT"),
        "/route/portOfDischarge/name": ("ALEXANDRIA", "ALEXANDRIA PORT"),
    },
    "doc_5fa29caa": {
        "/route/placeOfReceipt/name": ("THIMMAPUR", "CMTL ICD/THIMMAPUR"),
        "/route/portOfDischarge/name": ("SOKHNA", "SOKHNA PORT"),
    },
    "doc_6a1350a5": {
        "/route/portOfLoading/name": ("KHALIFA", "KHALIFA PORT"),
        "/route/portOfDischarge/name": ("ADABIYA", "ADABIYA PORT"),
    },
    "doc_6fa0b967": {
        "/route/portOfDischarge/name": ("SOKHNA", "SOKHNA PORT"),
    },
    "doc_9f97c8ed": {
        "/route/portOfDischarge/name": ("EL DEKHEILA", "EL DEKHEILA PORT-PUBLIC TML"),
        "/route/placeOfDelivery/name": ("EL DEKHEILA", "EL DEKHEILA PORT-PUBLIC TML"),
    },
    "doc_bde3a722": {
        "/route/portOfDischarge/name": ("SOKHNA", "SOKHNA PORT"),
        "/route/placeOfDelivery/name": ("SOKHNA", "SOKHNA PORT"),
    },
    "doc_d8363a4d": {
        "/route/portOfLoading/name": ("BUSAN", "BUSAN SEAPORT"),
    },
    "doc_da651f2f": {
        "/route/portOfLoading/name": ("OULU", "OULU PORT"),
        "/route/portOfDischarge/name": ("ALEXANDRIA", "ALEXANDRIA PORT"),
    },
    "doc_e42f749e": {
        "/route/portOfDischarge/name": ("SOKHNA", "SOKHNA PORT"),
        "/route/placeOfDelivery/name": ("SOKHNA", "SOKHNA PORT"),
    },
}

# Exhaustively reviewed literal port/facility restorations on the 191 non-template real-train docs.
# Excludes party addresses (doc_652941bf, doc_be5f10ca), freight clauses (doc_d1c9357d), and
# secondary transit prose where the role box prints plain city (doc_43769a91).
_REAL_ONLY_PORT_RESTORATIONS: dict[str, dict[str, tuple[str, str]]] = {
    "doc_00ea3f81": {"/route/portOfDischarge/name": ("ALEXANDRIA", "ALEXANDRIA SEAPORT")},
    "doc_01c3694f": {"/route/portOfDischarge/name": ("EL DEKHEILA", "EL DEKHEILA PORT")},
    "doc_09e085c6": {
        "/placeOfIssue/name": ("PIRAEUS", "PIRAEUS PORT"),
        "/route/portOfLoading/name": ("PIRAEUS", "PIRAEUS PORT"),
    },
    "doc_21883640": {
        "/route/portOfDischarge/name": ("SOKHNA", "SOKHNA PORT"),
        "/route/placeOfDelivery/name": ("SOKHNA", "SOKHNA PORT"),
    },
    "doc_2270ea62": {
        "/placeOfIssue/name": ("HYDERABAD", "ICD HYDERABAD"),
        "/freight/paymentPlace/name": ("HYDERABAD", "ICD HYDERABAD"),
        "/route/placeOfReceipt/name": ("HYDERABAD", "ICD HYDERABAD"),
        "/route/portOfDischarge/name": ("AIN SOKHNA", "AIN SOKHNA PORT"),
        "/route/placeOfDelivery/name": ("AIN SOKHNA", "AIN SOKHNA PORT"),
    },
    "doc_3cd700c8": {
        "/route/portOfDischarge/name": ("DAMIETTA", "DAMIETTA PORT"),
        "/route/placeOfDelivery/name": ("DAMIETTA", "DAMIETTA PORT"),
    },
    "doc_435cb516": {
        "/placeOfIssue/name": ("HYDERABAD", "ICD HYDERABAD"),
        "/route/portOfDischarge/name": ("AIN SOKHNA", "AIN SOKHNA PORT"),
        "/route/placeOfDelivery/name": ("AIN SOKHNA", "AIN SOKHNA PORT"),
    },
    "doc_4a48581c": {"/route/portOfDischarge/name": ("SOKHNA", "SOKHNA PORT")},
    "doc_55d71731": {"/route/placeOfDelivery/name": ("LUDHIANA", "ICD LUDHIANA")},
    "doc_56efdecb": {"/route/portOfLoading/name": ("BUSAN", "BUSAN SEAPORT")},
    "doc_740670f6": {"/route/portOfLoading/name": ("LONDON GATEWAY", "London Gateway Port")},
    "doc_81284d6c": {
        "/route/portOfDischarge/name": ("DAMIETTA", "DAMIETTA PORT"),
        "/route/placeOfDelivery/name": ("DAMIETTA", "DAMIETTA PORT"),
    },
    "doc_9099df4e": {"/placeOfIssue/name": ("PIRAEUS", "PIRAEUS PORT")},
    "doc_b956bed6": {
        "/route/placeOfReceipt/name": ("TAICHUNG", "TAICHUNG PORT"),
        "/route/portOfLoading/name": ("KAOHSIUNG", "KAOHSIUNG PORT"),
    },
    "doc_b9603de6": {
        "/route/portOfLoading/name": ("AMBARLI ISTANBUL", "Ambarli Port Istanbul"),
    },
    "doc_c073bdb4": {"/route/portOfLoading/name": ("ZHAPU", "ZHAPU PORT")},
    "doc_ce1f474c": {
        "/placeOfIssue/name": ("NEWYORK ELIZABETH", "NEWYORK APM TERMINAL ELIZABETH"),
        "/route/portOfLoading/name": ("NEWYORK ELIZABETH", "NEWYORK APM TERMINAL ELIZABETH"),
    },
    "doc_d1f52a4c": {
        "/route/portOfLoading/name": ("QINGDAO", "QINGDAO PORT"),
        "/route/portOfDischarge/name": ("SOKHNA", "SOKHNA PORT"),
        "/route/placeOfDelivery/name": ("SOKHNA", "SOKHNA PORT"),
    },
    "doc_d5990eb7": {
        "/route/portOfDischarge/name": ("ALEXANDRIA, EL DEKHEILA", "ALEXANDRIA, EL DEKHEILA PORT")
    },
    "doc_d684b168": {
        "/placeOfIssue/name": ("NEWYORK ELIZABETH", "NEWYORK APM TERMINAL ELIZABETH"),
        "/route/portOfLoading/name": ("NEWYORK ELIZABETH", "NEWYORK APM TERMINAL ELIZABETH"),
    },
    "doc_d6a78420": {
        "/route/portOfDischarge/name": ("ALEXANDRIA OLD", "ALEXANDRIA OLD PORT"),
        "/route/placeOfDelivery/name": ("ALEXANDRIA OLD", "ALEXANDRIA OLD PORT"),
    },
    "doc_dc2f1401": {
        "/route/portOfDischarge/name": ("ALEXANDRIA", "ALEXANDRIA SEAPORT"),
        "/route/placeOfDelivery/name": ("ALEXANDRIA", "ALEXANDRIA SEAPORT"),
    },
    "doc_e0d915cb": {
        "/placeOfIssue/name": ("DALIAN", "DALIAN PORT"),
        "/route/portOfLoading/name": ("DALIAN", "DALIAN PORT"),
        "/route/portOfDischarge/name": ("SAID WEST", "SAID WEST PORT"),
    },
    "doc_ef438af5": {
        "/route/portOfLoading/name": ("AMBARLI ISTANBUL", "Ambarli Port Istanbul"),
    },
    "doc_f06f5cf7": {"/route/portOfLoading/name": ("BUSAN", "BUSAN PORT")},
    "doc_ffb526f7": {
        "/route/portOfDischarge/name": ("ALEXANDRIA", "ALEXANDRIA PORT"),
        "/route/placeOfDelivery/name": ("ALEXANDRIA", "ALEXANDRIA PORT"),
    },
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _target_pointer(path: str) -> str:
    return "/" + re.sub(r"\[(\d+)\]", r".\1", path.removeprefix("documentPatch.")).replace(".", "/")


def _get_ptr(target: dict[str, Any], ptr: str) -> str | None:
    cur: Any = target
    for part in ptr.strip("/").split("/"):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur if isinstance(cur, str) else None


def _set_ptr(target: dict[str, Any], ptr: str, value: str) -> None:
    parts = ptr.strip("/").split("/")
    cur: Any = target
    for part in parts[:-1]:
        cur = cur[part]
    cur[parts[-1]] = value


@lru_cache(maxsize=512)
def _read_json(rel: str) -> dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _clean_slot_port(span_text: str) -> str:
    # Remove trailing footnote markers such as ", ++" or ",*" while preserving facility text.
    return re.sub(r"[\s,]*[+*]+$", "", span_text).strip()


def _template_slot_restorations(
    row: dict[str, Any],
    catalog_templates: dict[str, Any],
) -> dict[str, tuple[str, str]]:
    did = row["documentId"]
    entry = catalog_templates.get(did)
    if entry is None:
        return {}
    native = _read_json(entry["template"]["path"])
    transfer = _read_json(native["transfer"]["path"])
    restores: dict[str, tuple[str, str]] = {}
    for slot in transfer["slots"]:
        if not slot["key"].endswith(".name"):
            continue
        ptrs = [
            _target_pointer(tp)
            for tp in slot.get("targetPaths", [])
            if _target_pointer(tp) in _LOC_PTRS
        ]
        if not ptrs:
            continue
        for span in slot.get("spans") or []:
            if not isinstance(span, dict):
                continue
            p, ri, st, en = span["page"], span["region"], span["start"], span["end"]
            if p >= len(row["pages"]) or ri >= len(row["pages"][p]["regions"]):
                continue
            candidate = _clean_slot_port(row["pages"][p]["regions"][ri]["text"][st:en])
            for ptr in ptrs:
                if ptr in restores:
                    continue
                cur_val = _get_ptr(row["target"], ptr)
                if (
                    cur_val
                    and candidate.upper() != cur_val.upper()
                    and cur_val.upper() in candidate.upper()
                    and _FAC_RE.search(candidate)
                ):
                    restores[ptr] = (cur_val, candidate)
    return restores


def run_pass_a3() -> dict[str, Any]:
    t0 = time.perf_counter()
    in_stage = json.loads((IN_DIR / "stage.json").read_text(encoding="utf-8"))
    r32_manifest = json.loads(R32_MANIFEST_PATH.read_text(encoding="utf-8"))
    catalog_templates = _read_json(r32_manifest["templateCatalog"]["path"])["templates"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_counts: dict[str, dict[str, int]] = {}
    certificates: dict[str, list[dict[str, Any]]] = {}
    output_splits: dict[str, dict[str, Any]] = {}

    for split in ("validation", "real-train", "synthetic-train"):
        src_path = IN_DIR / f"{split}.jsonl"
        expected_sha = in_stage["splits"][split]["sha256"]
        if _sha256_file(src_path) != expected_sha:
            raise RuntimeError(f"Pass A1 SHA mismatch for {src_path}")

        dst_path = OUT_DIR / f"{split}.jsonl"
        counts: Counter[str] = Counter()
        split_certs: list[dict[str, Any]] = []
        written_rows = 0

        if split == "synthetic-train":
            # Proven across all 456 templates: synthetic slots already emit literal printed ports.
            dst_path.write_bytes(src_path.read_bytes())
            written_rows = in_stage["splits"][split]["records"]
            counts["documents"] = written_rows
            counts["passthrough_already_literal"] = written_rows
        else:
            applied_manual_prefixes: set[str] = set()
            manual_table = (
                _VAL_PORT_RESTORATIONS if split == "validation" else _REAL_ONLY_PORT_RESTORATIONS
            )
            with (
                src_path.open("r", encoding="utf-8") as fin,
                dst_path.open("w", encoding="utf-8", newline="\n") as fout,
            ):
                for line in fin:
                    row = json.loads(line)
                    did = row["documentId"]
                    pref = did[:12]
                    raw_norm = re.sub(r"\s+", " ", row["joinedRawText"])
                    target = copy.deepcopy(row["target"])
                    edits: list[dict[str, Any]] = []

                    restores: dict[str, tuple[str, str]] = {}
                    method = "manual_reviewed_witness"
                    if pref in manual_table:
                        restores = manual_table[pref]
                        applied_manual_prefixes.add(pref)
                    elif split == "real-train":
                        restores = _template_slot_restorations(row, catalog_templates)
                        method = "native_template_slot_span"

                    for ptr, (expected_old, new_val) in sorted(restores.items()):
                        actual_old = _get_ptr(target, ptr)
                        if actual_old != expected_old:
                            raise RuntimeError(
                                f"Port restoration mismatch on {did} {ptr}: "
                                f"expected {expected_old!r}, found {actual_old!r}"
                            )
                        if new_val.lower() not in raw_norm.lower():
                            raise RuntimeError(
                                f"Restored port witness {new_val!r} not found in OCR of {did}"
                            )
                        _set_ptr(target, ptr, new_val)
                        edits.append(
                            {
                                "path": ptr,
                                "before": actual_old,
                                "after": new_val,
                                "method": method,
                            }
                        )
                        counts["restored_locations"] += 1
                        counts[f"method:{method}"] += 1

                    if edits:
                        BillOfLadingR33DirectTarget.model_validate_json(
                            json.dumps(target, ensure_ascii=False, allow_nan=False),
                            strict=True,
                        )
                        row["target"] = target
                        counts["modified_documents"] += 1
                        split_certs.append({"documentId": did, "edits": edits})

                    counts["documents"] += 1
                    fout.write(
                        json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                        + "\n"
                    )
                    written_rows += 1

            missing = sorted(set(manual_table) - applied_manual_prefixes)
            if missing:
                raise RuntimeError(
                    f"Unapplied manual port restoration prefixes in {split}: {missing}"
                )

        summary_counts[split] = dict(sorted(counts.items()))
        certificates[split] = split_certs
        src_rel = (
            f"data/curated/staging/mpci-bl-r33-paddle-centroids-v1/pass-a1-totals/{split}.jsonl"
        )
        output_splits[split] = {
            "bytes": dst_path.stat().st_size,
            "records": written_rows,
            "sha256": _sha256_file(dst_path),
            "source": src_rel,
            "sourceSha256": expected_sha,
        }

    cert_path = OUT_DIR / "certificate.json"
    cert_path.write_text(
        json.dumps(
            {
                "pass": "r33-pass-a3-unified-literal-port-facility-policy",
                "createdAt": datetime.now(UTC).isoformat(),
                "counts": summary_counts,
                "records": certificates,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    stage_path = OUT_DIR / "stage.json"
    parent_stage_rel = (
        "data/curated/staging/mpci-bl-r33-paddle-centroids-v1/pass-a1-totals/stage.json"
    )
    stage_payload = {
        "createdAt": datetime.now(UTC).isoformat(),
        "parentStage": parent_stage_rel,
        "parentStageSha256": _sha256_file(IN_DIR / "stage.json"),
        "certificateSha256": _sha256_file(cert_path),
        "counts": summary_counts,
        "splits": output_splits,
        "status": "pass-a3-complete-not-a-training-release",
    }
    stage_path.write_text(
        json.dumps(stage_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    elapsed = time.perf_counter() - t0
    print(f"Pass A3 completed in {elapsed:.2f}s -> {OUT_DIR}")
    for split, c in summary_counts.items():
        print(f"  {split:16s}: {c}")
    return stage_payload


if __name__ == "__main__":
    run_pass_a3()
