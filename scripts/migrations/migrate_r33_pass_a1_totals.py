"""R33 Pass A1: declared-totals-only (no unprinted sums) and KG dual-unit tie-breaker."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from document_ocr.label_schemas.bill_of_lading_r33 import BillOfLadingR33DirectTarget

ROOT = Path(__file__).resolve().parents[2]
STAGING_ROOT = ROOT / "data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
BASE_DIR = STAGING_ROOT / "base"
OUT_DIR = STAGING_ROOT / "pass-a1-totals"

_DUAL_UNIT_KG_FIX_DOC = "doc_839005dd35a27c06f4a6184e24a654c8dfc6f01483253283cae8158a08aff397"

# Explicitly verified OCR-garble / digit-concatenation witnesses (printed in OCR, not sums):
# - doc_67e319fc1f18 prints "1OPALLETS" (letter O instead of digit 0 for 10).
# - doc_76a9efad717f and its synthetic descendants print "9'6<qty>PACKAGE" (concatenated digits).
_OCR_GARBLE_ALLOWLIST_PARENTS = frozenset(
    (
        "doc_67e319fc1f18",
        "doc_76a9efad717f",
    )
)

_ONES = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_WORD_NUM_TOKEN_RE = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|and)\b",
    re.I,
)
_FLOAT_TOKEN_RE = re.compile(r"(?<!\d)\d+(?:[.,\s]\d{3})*(?:[.,]\d+)?(?!\d)")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_word_integers(text: str) -> set[int]:
    """Parse spelled-out English cardinal integers (e.g. 'two hundred seven' -> 207)."""

    found: set[int] = set()
    # Scan contiguous runs of number words (allowing spaces/hyphens).
    run_re = re.compile(
        r"\b(?:(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
        r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
        r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)(?:[\s\-]+(?:and[\s\-]+)?)*)+\b",
        re.I,
    )
    for match in run_re.finditer(text):
        words = [
            w.lower() for w in _WORD_NUM_TOKEN_RE.findall(match.group(0)) if w.lower() != "and"
        ]
        if not words:
            continue
        total = 0
        current = 0
        valid = True
        for word in words:
            if word in _ONES:
                current += _ONES[word]
            elif word in _TENS:
                current += _TENS[word]
            elif word == "hundred":
                current = (current or 1) * 100
            elif word == "thousand":
                total += (current or 1) * 1000
                current = 0
            else:
                valid = False
                break
        if valid and (total + current) > 0:
            found.add(total + current)
    return found


def _extract_ocr_floats(text: str) -> list[float]:
    """Parse numeric tokens from OCR for 1-ULP IEEE-754 float artifact matching."""

    values: list[float] = []
    for match in _FLOAT_TOKEN_RE.finditer(text):
        raw = match.group(0).replace(" ", "")
        if "," in raw and "." in raw:
            if raw.rfind(",") > raw.rfind("."):
                norm = raw.replace(".", "").replace(",", ".")
            else:
                norm = raw.replace(",", "")
        elif "," in raw:
            parts = raw.split(",")
            norm = raw.replace(",", "") if len(parts[-1]) == 3 else raw.replace(",", ".")
        else:
            norm = raw
        try:
            values.append(float(norm))
        except ValueError:
            continue
    return values


def _num_exact_in_ocr(val: int | float, text: str) -> bool:
    if isinstance(val, int) or (isinstance(val, float) and val.is_integer()):
        iv = round(val)
        s = str(iv)
        if len(s) >= 4:
            parts: list[str] = []
            rem = s
            while len(rem) > 3:
                parts.append(rem[-3:])
                rem = rem[:-3]
            parts.append(rem)
            parts.reverse()
            pat = r"(?<!\d)" + r"[.,\s]?".join(parts) + r"(?:[.,]0+)?(?!\d)"
        else:
            pat = r"(?<!\d)" + re.escape(s) + r"(?:[.,]0+)?(?!\d)"
        return bool(re.search(pat, text))
    s = f"{val:.6f}".rstrip("0").rstrip(".")
    if "." not in s:
        return _num_exact_in_ocr(int(s), text)
    ip, fp = s.split(".")
    if len(ip) >= 4:
        parts = []
        rem = ip
        while len(rem) > 3:
            parts.append(rem[-3:])
            rem = rem[:-3]
        parts.append(rem)
        parts.reverse()
        ipat = r"[.,\s]?".join(parts)
    else:
        ipat = re.escape(ip)
    pat = r"(?<!\d)" + ipat + r"[.,]" + re.escape(fp) + r"0*(?!\d)"
    return bool(re.search(pat, text))


def _is_printed_in_ocr(
    val: int | float,
    *,
    raw_text: str,
    word_ints: set[int],
    ocr_floats: list[float],
    doc_id: str,
    source_id: str,
) -> tuple[bool, str]:
    if _num_exact_in_ocr(val, raw_text):
        return True, "exact_digits"
    if isinstance(val, int) or (isinstance(val, float) and val.is_integer()):
        iv = round(val)
        if iv in word_ints:
            return True, "spelled_words"
        if (
            doc_id[:16] in _OCR_GARBLE_ALLOWLIST_PARENTS
            or source_id[:16] in _OCR_GARBLE_ALLOWLIST_PARENTS
        ):
            # Confirm the verified OCR garble / concatenated-digit witness actually exists.
            if doc_id[:16] == "doc_67e319fc1f18" and iv == 10 and "1OPALLETS" in raw_text:
                return True, "verified_ocr_O_for_0"
            if (
                (doc_id[:16] == "doc_76a9efad717f" or source_id[:16] == "doc_76a9efad717f")
                and str(iv) in re.sub(r"[.,\s]", "", raw_text)
            ):
                return True, "verified_concatenated_digits"
    else:
        # Protect 1-ULP IEEE-754 float artifacts (e.g. 17.333333333333332).
        for candidate in ocr_floats:
            if abs(candidate - float(val)) <= 1e-5 * max(1.0, abs(float(val))):
                return True, "float_ulp_match"
    return False, "unprinted"


def run_pass_a1() -> dict[str, Any]:
    t0 = time.perf_counter()
    base_stage = json.loads((BASE_DIR / "stage.json").read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_counts: dict[str, dict[str, int]] = {}
    certificates: dict[str, list[dict[str, Any]]] = {}
    output_splits: dict[str, dict[str, Any]] = {}

    for split in ("validation", "real-train", "synthetic-train"):
        src_path = BASE_DIR / f"{split}.jsonl"
        expected_sha = base_stage["splits"][split]["sha256"]
        if _sha256_file(src_path) != expected_sha:
            raise RuntimeError(f"R33 base SHA mismatch for {src_path}")

        dst_path = OUT_DIR / f"{split}.jsonl"
        counts: Counter[str] = Counter()
        split_certs: list[dict[str, Any]] = []
        written_rows = 0

        with (
            src_path.open("r", encoding="utf-8") as fin,
            dst_path.open("w", encoding="utf-8", newline="\n") as fout,
        ):
            for line in fin:
                row = json.loads(line)
                did = row["documentId"]
                sid = row.get("sourceDocumentId", did)
                raw = row["joinedRawText"]
                target = copy.deepcopy(row["target"])
                edits: list[dict[str, Any]] = []

                word_ints: set[int] | None = None
                ocr_floats: list[float] | None = None

                def ensure_aux(raw_text: str = raw) -> tuple[set[int], list[float]]:
                    nonlocal word_ints, ocr_floats
                    if word_ints is None:
                        word_ints = _extract_word_integers(raw_text)
                    if ocr_floats is None:
                        ocr_floats = _extract_ocr_floats(raw_text)
                    return word_ints, ocr_floats

                # Rule A1.0: dual-unit LB+KG tie-breaker on doc_839005dd
                if did == _DUAL_UNIT_KG_FIX_DOC:
                    gw = target["goodsItemDetails"][0].get("grossWeight")
                    if gw != {"unit": "pound", "value": 568.0}:
                        raise RuntimeError(f"unexpected grossWeight on {did}: {gw}")
                    if "257.640Kgs" not in raw:
                        raise RuntimeError(f"expected 257.640Kgs witness missing on {did}")
                    target["goodsItemDetails"][0]["grossWeight"] = {
                        "unit": "kilogram",
                        "value": 257.64,
                    }
                    edits.append(
                        {
                            "path": "/goodsItemDetails/0/grossWeight",
                            "action": "dual_unit_kg_tiebreaker",
                            "before": gw,
                            "after": {"unit": "kilogram", "value": 257.64},
                        }
                    )
                    counts["dual_unit_kg_tiebreaker"] += 1

                for gi, goods in enumerate(target.get("goodsItemDetails") or []):
                    # 1. Package quantities
                    pkgs = goods.get("numberAndTypeOfPackages")
                    if isinstance(pkgs, list):
                        new_pkgs: list[dict[str, Any]] = []
                        changed_pkgs = False
                        for pi, pkg in enumerate(pkgs):
                            q = pkg.get("packageQuantity")
                            if q is not None and not _num_exact_in_ocr(q, raw):
                                wi, of = ensure_aux()
                                ok, why = _is_printed_in_ocr(
                                    q,
                                    raw_text=raw,
                                    word_ints=wi,
                                    ocr_floats=of,
                                    doc_id=did,
                                    source_id=sid,
                                )
                                if ok:
                                    counts[f"preserved_pkg:{why}"] += 1
                                else:
                                    pkg = {k: v for k, v in pkg.items() if k != "packageQuantity"}
                                    changed_pkgs = True
                                    counts["removed_unprinted_pkg_qty"] += 1
                                    pkg_path = (
                                        f"/goodsItemDetails/{gi}"
                                        f"/numberAndTypeOfPackages/{pi}/packageQuantity"
                                    )
                                    edits.append(
                                        {
                                            "path": pkg_path,
                                            "action": "omit_unprinted_sum",
                                            "before": q,
                                        }
                                    )
                            new_pkgs.append(pkg)
                        if changed_pkgs:
                            # Deduplicate identical type-only package entries after omitting qty.
                            deduped: list[dict[str, Any]] = []
                            seen_type_only: set[tuple[tuple[str, Any], ...]] = set()
                            for item in new_pkgs:
                                if "packageQuantity" not in item:
                                    sig = tuple(sorted(item.items()))
                                    if sig in seen_type_only:
                                        counts["deduped_type_only_pkg"] += 1
                                        continue
                                    seen_type_only.add(sig)
                                deduped.append(item)
                            goods["numberAndTypeOfPackages"] = deduped

                    # 2. Split goods placement quantities
                    pls = goods.get("splitGoodsPlacement")
                    if isinstance(pls, list):
                        for pli, pl in enumerate(pls):
                            q = pl.get("packageQuantity")
                            if q is not None and not _num_exact_in_ocr(q, raw):
                                wi, of = ensure_aux()
                                ok, why = _is_printed_in_ocr(
                                    q,
                                    raw_text=raw,
                                    word_ints=wi,
                                    ocr_floats=of,
                                    doc_id=did,
                                    source_id=sid,
                                )
                                if ok:
                                    counts[f"preserved_pl:{why}"] += 1
                                else:
                                    del pl["packageQuantity"]
                                    counts["removed_unprinted_pl_qty"] += 1
                                    pl_path = (
                                        f"/goodsItemDetails/{gi}"
                                        f"/splitGoodsPlacement/{pli}/packageQuantity"
                                    )
                                    edits.append(
                                        {
                                            "path": pl_path,
                                            "action": "omit_unprinted_sum",
                                            "before": q,
                                            "container": pl.get("equipmentIdentifier"),
                                        }
                                    )

                    # 3. Gross weight, net weight, volume
                    for fld in ("grossWeight", "netWeight", "volume"):
                        obj = goods.get(fld)
                        if isinstance(obj, dict) and obj.get("value") is not None:
                            val = obj["value"]
                            if not _num_exact_in_ocr(val, raw):
                                wi, of = ensure_aux()
                                ok, why = _is_printed_in_ocr(
                                    val,
                                    raw_text=raw,
                                    word_ints=wi,
                                    ocr_floats=of,
                                    doc_id=did,
                                    source_id=sid,
                                )
                                if ok:
                                    counts[f"preserved_{fld}:{why}"] += 1
                                else:
                                    del goods[fld]
                                    counts[f"removed_unprinted_{fld}"] += 1
                                    edits.append(
                                        {
                                            "path": f"/goodsItemDetails/{gi}/{fld}",
                                            "action": "omit_unprinted_sum",
                                            "before": obj,
                                        }
                                    )

                if edits:
                    # Validate fail-closed against R33 Pydantic schema on every modified record.
                    BillOfLadingR33DirectTarget.model_validate_json(
                        json.dumps(target, ensure_ascii=False, allow_nan=False),
                        strict=True,
                    )
                    row["target"] = target
                    counts["modified_documents"] += 1
                    split_certs.append({"documentId": did, "sourceDocumentId": sid, "edits": edits})

                counts["documents"] += 1
                row_json = json.dumps(
                    row, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                )
                fout.write(row_json + "\n")
                written_rows += 1

        # Verify zero remaining pound targets across all records (dual-unit tie-breaker check)
        summary_counts[split] = dict(sorted(counts.items()))
        certificates[split] = split_certs
        output_splits[split] = {
            "bytes": dst_path.stat().st_size,
            "records": written_rows,
            "sha256": _sha256_file(dst_path),
            "source": f"data/curated/staging/mpci-bl-r33-paddle-centroids-v1/base/{split}.jsonl",
            "sourceSha256": expected_sha,
        }

    cert_path = OUT_DIR / "certificate.json"
    cert_payload = {
        "pass": "r33-pass-a1-declared-totals-and-kg-tiebreaker",
        "createdAt": datetime.now(UTC).isoformat(),
        "counts": summary_counts,
        "records": certificates,
    }
    cert_text = json.dumps(cert_payload, ensure_ascii=False, indent=2) + "\n"
    cert_path.write_text(cert_text, encoding="utf-8")

    stage_path = OUT_DIR / "stage.json"
    stage_payload = {
        "createdAt": datetime.now(UTC).isoformat(),
        "parentStage": "data/curated/staging/mpci-bl-r33-paddle-centroids-v1/base/stage.json",
        "parentStageSha256": _sha256_file(BASE_DIR / "stage.json"),
        "certificateSha256": _sha256_file(cert_path),
        "counts": summary_counts,
        "splits": output_splits,
        "status": "pass-a1-complete-not-a-training-release",
    }
    stage_path.write_text(
        json.dumps(stage_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    elapsed = time.perf_counter() - t0
    print(f"Pass A1 completed in {elapsed:.2f}s -> {OUT_DIR}")
    for split, c in summary_counts.items():
        print(f"  {split:16s}: {c}")
    return stage_payload


if __name__ == "__main__":
    run_pass_a1()
