"""R33 Pass B3: Surgical deterministic realism & coverage drifts on synthetic-train.

Addresses the three verified input/surface coverage gaps without LLM cost:
  1. Pound-only shipments (~120 single-gross-only KG docs -> LBS/Lbs/LB + unit='pound').
  2. European decimal commas (~150 reefer temps e.g. -18,0 + ~200 EU weights/volumes).
  3. Rare canonical equipment surface aliases (~300 docs: HC40, DC20, DC40, 20OT, 40OT,
     40HC OT, 20TK, 40TK, 40NOR [non-setpoint], 22U1, 42U1, 40'HC, 20'GP, 40'GP,
     40'HC REEFER), each certified against container_semantics.validate_equipment_alias.

Validation and real-train are untouched byte-for-byte passthroughs. Every modified
synthetic row resynchronizes pages, joinedRawText, bboxText, positionedText,
positionedText6144 (using the exact pinned Gemma PageBudget), SHA-256 digests, and
strict R33 schema validation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import re
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from tokenizers import Tokenizer

from document_ocr.label_schemas.bill_of_lading_r33 import (
    BillOfLadingR33DirectTarget,
    order_r33_target,
)
from document_ocr.spatial_inputs.paddle import (
    pages_from_record,
    serialize,
    serialize_pages,
)
from document_ocr.spatial_inputs.page_budget import PageBudget
from document_ocr.synthesis.container_semantics import review_source_equipment_surface

ROOT = Path(__file__).resolve().parents[2]
STAGING_ROOT = ROOT / "data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
IN_DIR = STAGING_ROOT / "pass-a2-a4-track-a-final"
OUT_DIR = STAGING_ROOT / "pass-b3-realism-drifts"
TOKENIZER_PATH = (
    ROOT
    / "artifacts/kie-training/r32-r64-local-e10-mar1-smooth001-v1"
    / "checkpoints/checkpoint-600/tokenizer.json"
)
R32_REVIEW_PLAN_PATH = ROOT / "data/curated/mpci-bl-r32-paddle-centroids-v1/review-plan.json"

KG_TO_LB = 2.2046226218
SEED = 3303

_POUND_UNITS = ("LBS", "LBS.", "Lbs", "LB", "lbs", "POUNDS")
_KG_UNIT_RE = re.compile(r"\b(?:KGS|KG|Kgs|Kg|kgs|kg)\.?")
_FORBIDDEN_POUND_CONTEXT_RE = re.compile(
    r"\b(?:lb|lbs|pound|pounds|tare|net\s*wt|net\s*weight|n\.?\s*w\.?|mt|m\.t\.|ton|tons)\b",
    re.I,
)
_DESC_MASS_RE = re.compile(r"\b(?:kg|kgs|mt|ton|tons|lb|lbs|pound|pounds|gram|grams|g)\b", re.I)
_TEMP_CONTEXT_RE = re.compile(
    r"(?:°\s*[CF]|DEG|CELSIUS|TEMP|SET\s*POINT|SETPOINT|REEFER|CHILL|FROZEN|MINUS|PLUS|\bC\b)",
    re.I,
)

# Canonical rare equipment alias injection rules:
# (sizeCategory, typeCategory) -> (source_regex_matching_old_surface, target_aliases, max_docs)
_RARE_ALIAS_RULES: dict[tuple[str, str], tuple[re.Pattern[str], tuple[str, ...], int]] = {
    ("FORTY_FOOT_HIGH_CUBE", "GENERAL_PURPOSE"): (
        re.compile(r"(?<![A-Z0-9])(?:40HC|40HQ)(?![A-Z0-9])"),
        ("HC40", "HC40", "HC40", "40'HC", "40'HQ"),
        110,
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE"): (
        re.compile(r"(?<![A-Z0-9])(?:20GP|20DV|20DC)(?![A-Z0-9])"),
        ("DC20", "DC20", "DC20", "20'GP", "20'DC"),
        95,
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE"): (
        re.compile(r"(?<![A-Z0-9])(?:40GP|40DV|40DC)(?![A-Z0-9])"),
        ("DC40", "DC40", "40'GP"),
        55,
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "OPEN_TOP"): (
        re.compile(
            r"20'\s*STANDARD\s+HEIGHT\s+OPEN\s+TOP(?:\s+CONTAINER)?|(?<![A-Z0-9])20'?\s*UT(?![A-Z0-9])",
            re.I,
        ),
        ("20OT", "20OT", "22U1"),
        25,
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "OPEN_TOP"): (
        re.compile(
            r"40'\s*STANDARD\s+HEIGHT\s+OPEN\s+TOP(?:\s+CONTAINER)?|(?<![A-Z0-9])40'\s*OT(?![A-Z0-9])",
            re.I,
        ),
        ("40OT", "40OT", "42U1"),
        15,
    ),
    ("FORTY_FOOT_HIGH_CUBE", "OPEN_TOP"): (
        re.compile(r"40'\s*HIGH\s+CUBE\s+OPEN\s+TOP(?:\s+CONTAINER)?", re.I),
        ("40HC OT",),
        25,
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "PRESSURIZED_TANK"): (
        re.compile(
            r"20'\s*STANDARD\s+HEIGHT\s+PRESSURIZED\s+TANK(?:\s+CONTAINER)?|(?<![A-Z0-9])20KL(?![A-Z0-9])",
            re.I,
        ),
        ("20TK",),
        20,
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "PRESSURIZED_TANK"): (
        re.compile(
            r"40'\s*STANDARD\s+HEIGHT\s+PRESSURIZED\s+TANK(?:\s+CONTAINER)?|(?<![A-Z0-9])40KL(?![A-Z0-9])",
            re.I,
        ),
        ("40TK",),
        8,
    ),
    ("FORTY_FOOT_HIGH_CUBE", "REFRIGERATED"): (
        re.compile(r"(?<![A-Z0-9])(?:40RH|40HR)(?![A-Z0-9])"),
        ("40'HC REEFER", "40RQ"),
        30,
    ),
}
_NOR_PAIR = ("FORTY_FOOT_STANDARD_HEIGHT", "REFRIGERATED")
_NOR_SRC_RE = re.compile(r"(?<![A-Z0-9])(?:40RF|40RE)(?![A-Z0-9])")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _verify_all_aliases_semantically() -> None:
    for (size, kind), (_, aliases, _) in _RARE_ALIAS_RULES.items():
        for alias in set(aliases):
            obs = review_source_equipment_surface(alias, temperature_present=False)
            if (obs.size_category, obs.type_category) != (size, kind):
                got = (obs.size_category, obs.type_category)
                raise RuntimeError(f"Equipment alias {alias!r} mismatch: got {got}")
    obs_nor = review_source_equipment_surface("40NOR", temperature_present=False)
    if (obs_nor.size_category, obs_nor.type_category) != _NOR_PAIR or (
        obs_nor.thermal_operation != "non_operating"
    ):
        raise RuntimeError(f"40NOR semantics mismatch: {obs_nor}")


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


def _resync_views(row: dict[str, Any], budget: PageBudget) -> None:
    """Recompute all derived Paddle text views and SHA-256 digests fail-closed."""

    pages = pages_from_record(row)
    raw = serialize(pages, geometry="none")
    pos = serialize(pages, geometry="centroid")
    bbox = serialize(pages, geometry="bbox")
    row["joinedRawText"] = raw
    row["joinedRawTextSha256"] = _sha256_str(raw)
    row["positionedText"] = pos
    row["positionedTextSha256"] = _sha256_str(pos)
    row["bboxText"] = bbox
    if (
        row["joinedRawText"] != serialize(pages, geometry="none")
        or row["positionedText"] != serialize(pages, geometry="centroid")
        or row["bboxText"] != serialize(pages, geometry="bbox")
    ):
        raise RuntimeError("Derived Paddle view mismatch after resync")

    framed = serialize_pages(pages, geometry="centroid")
    # Fast path: only invoke PageBudget tokenizer when any page is large enough to near 6144 tokens.
    if any(len(pg_txt) > 12000 for pg_txt in framed):
        bounded = budget.apply([framed])[0]
        row["positionedText6144"] = bounded.text
    else:
        row["positionedText6144"] = pos
    row["positionedText6144Sha256"] = _sha256_str(row["positionedText6144"])


def _num_regex_for_float(val: float) -> re.Pattern[str]:
    """Match exact US/plain formatting of a positive numeric weight/volume."""

    s = f"{val:.6f}".rstrip("0").rstrip(".")
    if "." in s:
        ip, fp = s.split(".")
        if len(ip) >= 4:
            parts = []
            rem = ip
            while len(rem) > 3:
                parts.append(rem[-3:])
                rem = rem[:-3]
            parts.append(rem)
            parts.reverse()
            ipat = r",?".join(parts)
        else:
            ipat = re.escape(ip)
        return re.compile(r"(?<!\d)" + ipat + r"\." + re.escape(fp) + r"0*(?!\d)")
    if len(s) >= 4:
        parts = []
        rem = s
        while len(rem) > 3:
            parts.append(rem[-3:])
            rem = rem[:-3]
        parts.append(rem)
        parts.reverse()
        ipat = r",?".join(parts)
    else:
        ipat = re.escape(s)
    return re.compile(r"(?<!\d)" + ipat + r"(?:\.0+)?(?!\d)")


def _format_like_matched(matched: str, new_val: float) -> tuple[str, float]:
    """Format new_val mirroring decimal count and thousands-comma style of matched."""

    use_thousands = "," in matched
    dec_places = len(matched.split(".")[1]) if "." in matched else 0
    rounded = round(new_val, dec_places)
    if dec_places == 0:
        rounded_int = round(new_val)
        formatted = f"{rounded_int:,}" if use_thousands else str(rounded_int)
        return formatted, float(rounded_int)
    fmt = f"{{:,.{dec_places}f}}" if use_thousands else f"{{:.{dec_places}f}}"
    return fmt.format(rounded), float(rounded)


def _try_convert_pound_only(
    row: dict[str, Any], rng: random.Random
) -> tuple[bool, dict[str, Any] | None]:
    """Deterministically convert a clean single-gross-KG doc into a pound-only doc."""

    target = row["target"]
    goods = target.get("goodsItemDetails") or []
    ctrs = target.get("containerInformation") or []
    if len(goods) != 1 or len(ctrs) > 1:
        return False, None
    item = goods[0]
    gw = item.get("grossWeight")
    if (
        not isinstance(gw, dict)
        or gw.get("unit") != "kilogram"
        or item.get("netWeight") is not None
    ):
        return False, None
    kg_val = float(gw["value"])
    if kg_val <= 10.0:
        return False, None

    desc = item.get("description") or ""
    if _DESC_MASS_RE.search(desc):
        return False, None
    for hi in item.get("handlingInstructions") or []:
        if _DESC_MASS_RE.search(hi):
            return False, None
    raw = row["joinedRawText"]
    if _FORBIDDEN_POUND_CONTEXT_RE.search(raw):
        return False, None

    # Require at least one KG unit token and exact printed gross weight match.
    kg_matches = list(_KG_UNIT_RE.finditer(raw))
    if not kg_matches or len(kg_matches) > 6:
        return False, None
    num_re = _num_regex_for_float(kg_val)
    num_matches = list(num_re.finditer(raw))
    if not num_matches or len(num_matches) > 4:
        return False, None

    # Refuse if any other number adjacent to a KG unit disagrees with kg_val (e.g. sub-weight).
    for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*(?:KGS|KG|Kgs|Kg|kgs|kg)\b", raw):
        parsed = float(m.group(1).replace(",", ""))
        if abs(parsed - kg_val) > 1e-3:
            return False, None

    # Pick one consistent pound unit and formatting across all occurrences in this doc.
    first_num = num_matches[0].group(0)
    lb_str, lb_float = _format_like_matched(first_num, kg_val * KG_TO_LB)
    lb_unit = rng.choice(_POUND_UNITS)

    pages_copy = copy.deepcopy(row["pages"])
    replaced_nums = 0
    replaced_units = 0
    for pg in pages_copy:
        for reg in pg["regions"]:
            txt = reg["text"]
            new_txt, n_num = num_re.subn(lb_str, txt)
            new_txt, n_unit = _KG_UNIT_RE.subn(lb_unit, new_txt)
            if n_num or n_unit:
                reg["text"] = new_txt
                replaced_nums += n_num
                replaced_units += n_unit

    if replaced_nums == 0 or replaced_units == 0:
        return False, None

    # Check zero leftover KG tokens anywhere in pages.
    joined_check = "\n".join(r["text"] for pg in pages_copy for r in pg["regions"])
    if _KG_UNIT_RE.search(joined_check):
        return False, None
    if lb_str not in joined_check or lb_unit not in joined_check:
        return False, None

    row["pages"] = pages_copy
    target["goodsItemDetails"][0]["grossWeight"] = {"value": lb_float, "unit": "pound"}
    return True, {
        "transform": "pound_only_conversion",
        "beforeKg": kg_val,
        "afterLb": lb_float,
        "lbSurface": f"{lb_str} {lb_unit}",
        "replacedNums": replaced_nums,
        "replacedUnits": replaced_units,
    }


def _try_convert_reefer_eu_comma(row: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    """Convert printed decimal-point reefer temperature (e.g. -18.0 -> -18,0); target unchanged."""

    ctrs = row["target"].get("containerInformation") or []
    temps = []
    for c in ctrs:
        ts = c.get("temperatureSetpoint")
        if isinstance(ts, dict) and ts.get("value") is not None:
            temps.append(float(ts["value"]))
    if not temps or len(set(temps)) != 1:
        return False, None
    val = temps[0]

    # Match decimal-point printed representation(s) of val (e.g. -18.0, -18.00, +4.5, 4.5).
    base_1 = f"{val:.1f}"
    base_2 = f"{val:.2f}"
    abs_1 = f"{abs(val):.1f}"
    abs_2 = f"{abs(val):.2f}"
    candidates = [base_2, base_1] if val < 0 else [f"+{abs_2}", f"+{abs_1}", abs_2, abs_1]
    pat = re.compile(
        r"(?<![\d.])(" + "|".join(re.escape(c) for c in dict.fromkeys(candidates)) + r")(?![\d.])"
    )

    pages_copy = copy.deepcopy(row["pages"])
    replaced = 0
    examples: list[str] = []
    for pg in pages_copy:
        for reg in pg["regions"]:
            txt = reg["text"]
            if not pat.search(txt):
                continue
            if not _TEMP_CONTEXT_RE.search(txt):
                continue

            def _swap(match: re.Match[str]) -> str:
                after = match.group(1).replace(".", ",")
                examples.append(f"{match.group(1)}->{after}")
                return after

            new_txt, count = pat.subn(_swap, txt)
            if count:
                reg["text"] = new_txt
                replaced += count

    if replaced == 0:
        return False, None

    row["pages"] = pages_copy
    return True, {
        "transform": "reefer_eu_decimal_comma",
        "tempValue": val,
        "isNegative": val < 0,
        "replaced": replaced,
        "examples": examples[:4],
    }


def _to_eu_decimal(matched: str) -> str | None:
    """Convert unambiguous US decimal string to European decimal comma format."""

    if "," in matched and "." in matched:
        # e.g. 24,560.50 -> 24.560,50 or 18,420.350 -> 18.420,350 (100% unambiguous)
        return matched.replace(",", "\x00").replace(".", ",").replace("\x00", ".")
    if "." in matched and "," not in matched:
        ip, fp = matched.split(".")
        # Only convert if fractional part is NOT 3 digits (avoid 54,320 thousands ambiguity),
        # or insert European thousands dot when integer part >= 4 digits (18500.400 -> 18.500,400).
        if len(ip) >= 4:
            parts = []
            rem = ip
            while len(rem) > 3:
                parts.append(rem[-3:])
                rem = rem[:-3]
            parts.append(rem)
            parts.reverse()
            return ".".join(parts) + "," + fp
        if len(fp) in (1, 2):
            return f"{ip},{fp}"
    return None


def _try_convert_measure_eu_comma(row: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    """Convert unambiguous US decimal weight/volume surfaces to European comma format."""

    goods = row["target"].get("goodsItemDetails") or []
    if len(goods) != 1:
        return False, None
    item = goods[0]
    vals: list[tuple[str, float]] = []
    for fld in ("grossWeight", "netWeight", "volume"):
        obj = item.get(fld)
        if isinstance(obj, dict) and obj.get("value") is not None:
            v = float(obj["value"])
            if v > 0:
                vals.append((fld, v))
    if not vals:
        return False, None

    pages_copy = copy.deepcopy(row["pages"])
    replaced = 0
    edits: list[str] = []
    for fld, val in vals:
        num_re = _num_regex_for_float(val)
        for pg in pages_copy:
            for reg in pg["regions"]:
                txt = reg["text"]
                if not num_re.search(txt):
                    continue

                def _swap(m: re.Match[str], field: str = fld) -> str:
                    eu = _to_eu_decimal(m.group(0))
                    if eu is None:
                        return m.group(0)
                    edits.append(f"{field}:{m.group(0)}->{eu}")
                    return eu

                new_txt = num_re.sub(_swap, txt)
                if new_txt != txt:
                    reg["text"] = new_txt
                    replaced += 1

    if replaced == 0:
        return False, None

    row["pages"] = pages_copy
    return True, {
        "transform": "measure_eu_decimal_comma",
        "replacedRegions": replaced,
        "edits": edits[:6],
    }


def _try_apply_rare_equipment_alias(
    row: dict[str, Any],
    rng: random.Random,
    rule_counts: Counter[tuple[str, str]],
    nor_count: list[int],
) -> tuple[bool, dict[str, Any] | None]:
    """Swap printed equipment surface to a semantically verified rare alias on homogeneous docs."""

    ctrs = row["target"].get("containerInformation") or []
    if not ctrs:
        return False, None
    pairs = {(c.get("sizeCategory"), c.get("typeCategory")) for c in ctrs}
    if len(pairs) != 1:
        return False, None
    pair = next(iter(pairs))
    if pair[0] is None or pair[1] is None:
        return False, None

    # Special case: 40NOR strictly on non-operating reefers (no temperatureSetpoint).
    if (
        pair == _NOR_PAIR
        and all(c.get("temperatureSetpoint") is None for c in ctrs)
        and nor_count[0] < 25
        and _NOR_SRC_RE.search(row["joinedRawText"])
    ):
        pages_copy = copy.deepcopy(row["pages"])
        replaced = 0
        for pg in pages_copy:
            for reg in pg["regions"]:
                new_txt, n = _NOR_SRC_RE.subn("40NOR", reg["text"])
                if n:
                    reg["text"] = new_txt
                    replaced += n
        if replaced > 0:
            row["pages"] = pages_copy
            nor_count[0] += 1
            return True, {
                "transform": "rare_equipment_alias",
                "pair": list(pair),
                "alias": "40NOR",
                "replaced": replaced,
            }

    if pair not in _RARE_ALIAS_RULES:
        return False, None
    src_re, aliases, max_docs = _RARE_ALIAS_RULES[pair]
    if rule_counts[pair] >= max_docs:
        return False, None
    if not src_re.search(row["joinedRawText"]):
        return False, None

    alias = rng.choice(aliases)
    pages_copy = copy.deepcopy(row["pages"])
    replaced = 0
    for pg in pages_copy:
        for reg in pg["regions"]:
            new_txt, n = src_re.subn(alias, reg["text"])
            if n:
                reg["text"] = new_txt
                replaced += n
    if replaced == 0:
        return False, None

    row["pages"] = pages_copy
    rule_counts[pair] += 1
    return True, {
        "transform": "rare_equipment_alias",
        "pair": list(pair),
        "alias": alias,
        "replaced": replaced,
    }


def run_pass_b3() -> dict[str, Any]:
    t0 = time.perf_counter()
    _verify_all_aliases_semantically()
    budget = _load_pinned_budget()
    in_stage = json.loads((IN_DIR / "stage.json").read_text(encoding="utf-8"))
    schema_obj = json.loads((IN_DIR / "schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema_obj)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Copy pinned schema & constraints verbatim (targets remain 100% R33-contract compliant).
    for meta_name in ("schema.json", "task-constraints.json"):
        (OUT_DIR / meta_name).write_bytes((IN_DIR / meta_name).read_bytes())

    output_splits: dict[str, dict[str, Any]] = {}
    for split in ("validation", "real-train"):
        src_path = IN_DIR / f"{split}.jsonl"
        expected_sha = in_stage["splits"][split]["sha256"]
        if _sha256_file(src_path) != expected_sha:
            raise RuntimeError(f"Pass A2+A4 SHA mismatch on {src_path}")
        dst_path = OUT_DIR / f"{split}.jsonl"
        dst_path.write_bytes(src_path.read_bytes())
        output_splits[split] = {
            "bytes": dst_path.stat().st_size,
            "records": in_stage["splits"][split]["records"],
            "sha256": _sha256_file(dst_path),
            "source": (
                f"data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
                f"/pass-a2-a4-track-a-final/{split}.jsonl"
            ),
            "sourceSha256": expected_sha,
        }

    # Process synthetic-train with deterministic stratified caps across parent layouts.
    syn_src = IN_DIR / "synthetic-train.jsonl"
    syn_expected_sha = in_stage["splits"]["synthetic-train"]["sha256"]
    if _sha256_file(syn_src) != syn_expected_sha:
        raise RuntimeError(f"Pass A2+A4 SHA mismatch on {syn_src}")

    rng = random.Random(SEED)
    counts: Counter[str] = Counter()
    pound_per_parent: Counter[str] = Counter()
    reefer_per_parent: Counter[str] = Counter()
    eu_meas_per_parent: Counter[str] = Counter()
    alias_per_parent: Counter[str] = Counter()
    alias_rule_counts: Counter[tuple[str, str]] = Counter()
    alias_token_counts: Counter[str] = Counter()
    nor_count = [0]
    certs: list[dict[str, Any]] = []

    syn_dst = OUT_DIR / "synthetic-train.jsonl"
    written = 0
    with (
        syn_src.open("r", encoding="utf-8") as fin,
        syn_dst.open("w", encoding="utf-8", newline="\n") as fout,
    ):
        for line in fin:
            row = json.loads(line)
            did = row["documentId"]
            sid = row.get("sourceDocumentId", did)
            modified = False
            cert_entry: dict[str, Any] | None = None

            # 1. Rare equipment alias (highest priority for rare OPEN_TOP / TANK / NOR pairs)
            ctrs = row["target"].get("containerInformation") or []
            is_rare_eq_pair = bool(ctrs) and any(
                c.get("typeCategory") in {"OPEN_TOP", "PRESSURIZED_TANK"}
                or (
                    c.get("typeCategory") == "REFRIGERATED"
                    and c.get("temperatureSetpoint") is None
                )
                for c in ctrs
            )
            if is_rare_eq_pair:
                ok, info = _try_apply_rare_equipment_alias(
                    row, rng, alias_rule_counts, nor_count
                )
                if ok and info is not None:
                    modified = True
                    cert_entry = info
                    counts["drift3_rare_equipment_alias"] += 1
                    alias_token_counts[info["alias"]] += 1

            # 2. Pound-only conversion (~120 diverse docs, max 2/parent)
            if (
                not modified
                and counts["drift1_pound_only"] < 120
                and pound_per_parent[sid] < 2
            ):
                ok, info = _try_convert_pound_only(row, rng)
                if ok and info is not None:
                    modified = True
                    cert_entry = info
                    pound_per_parent[sid] += 1
                    counts["drift1_pound_only"] += 1

            # 3. Reefer European decimal commas (~150 docs: >=110 negative, <=40 positive)
            if not modified and reefer_per_parent[sid] < 4:
                has_neg = any(
                    isinstance(c.get("temperatureSetpoint"), dict)
                    and float(c["temperatureSetpoint"].get("value", 0)) < 0
                    for c in ctrs
                )
                has_pos = any(
                    isinstance(c.get("temperatureSetpoint"), dict)
                    and float(c["temperatureSetpoint"].get("value", 0)) > 0
                    for c in ctrs
                )
                want_neg = has_neg and counts["drift2a_reefer_neg_comma"] < 120
                want_pos = (
                    not has_neg and has_pos and counts["drift2a_reefer_pos_comma"] < 40
                )
                if want_neg or want_pos:
                    ok, info = _try_convert_reefer_eu_comma(row)
                    if ok and info is not None:
                        modified = True
                        cert_entry = info
                        reefer_per_parent[sid] += 1
                        if info["isNegative"]:
                            counts["drift2a_reefer_neg_comma"] += 1
                        else:
                            counts["drift2a_reefer_pos_comma"] += 1

            # 4. Remaining general-purpose / HC reefer rare equipment aliases (max 3/parent)
            if not modified and alias_per_parent[sid] < 3:
                ok, info = _try_apply_rare_equipment_alias(
                    row, rng, alias_rule_counts, nor_count
                )
                if ok and info is not None:
                    modified = True
                    cert_entry = info
                    alias_per_parent[sid] += 1
                    counts["drift3_rare_equipment_alias"] += 1
                    alias_token_counts[info["alias"]] += 1

            # 5. European decimal weight/volume formatting (~200 diverse docs, max 2/parent)
            if (
                not modified
                and counts["drift2b_measure_eu_comma"] < 200
                and eu_meas_per_parent[sid] < 2
            ):
                ok, info = _try_convert_measure_eu_comma(row)
                if ok and info is not None:
                    modified = True
                    cert_entry = info
                    eu_meas_per_parent[sid] += 1
                    counts["drift2b_measure_eu_comma"] += 1

            if modified:
                _resync_views(row, budget)
                ordered_target = order_r33_target(
                    BillOfLadingR33DirectTarget.model_validate_json(
                        json.dumps(row["target"], ensure_ascii=False, allow_nan=False),
                        strict=True,
                    ).canonical_target()
                )
                errs = list(validator.iter_errors(ordered_target))
                if errs:
                    raise RuntimeError(f"Schema error after Pass B3 on {did}: {errs[0].message}")
                row["target"] = ordered_target
                row["realismDriftTransform"] = cert_entry
                counts["modified_documents"] += 1
                certs.append({"documentId": did, "sourceDocumentId": sid, **(cert_entry or {})})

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
            "/pass-a2-a4-track-a-final/synthetic-train.jsonl"
        ),
        "sourceSha256": syn_expected_sha,
    }

    cert_path = OUT_DIR / "certificate.json"
    cert_payload = {
        "pass": "r33-pass-b3-surgical-realism-drifts",
        "createdAt": datetime.now(UTC).isoformat(),
        "seed": SEED,
        "counts": dict(sorted(counts.items())),
        "aliasTokenCounts": dict(sorted(alias_token_counts.items())),
        "records": certs,
    }
    cert_path.write_text(
        json.dumps(cert_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    stage_payload = {
        "createdAt": datetime.now(UTC).isoformat(),
        "parentStage": (
            "data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
            "/pass-a2-a4-track-a-final/stage.json"
        ),
        "parentStageSha256": _sha256_file(IN_DIR / "stage.json"),
        "certificateSha256": _sha256_file(cert_path),
        "task": in_stage["task"],
        "decoderContract": {
            "schema.json": _sha256_file(OUT_DIR / "schema.json"),
            "task-constraints.json": _sha256_file(OUT_DIR / "task-constraints.json"),
        },
        "counts": dict(sorted(counts.items())),
        "aliasTokenCounts": dict(sorted(alias_token_counts.items())),
        "splits": output_splits,
        "status": "pass-b3-complete-pending-pass-b2-jitter",
    }
    (OUT_DIR / "stage.json").write_text(
        json.dumps(stage_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    elapsed = time.perf_counter() - t0
    print(f"Pass B3 completed in {elapsed:.2f}s -> {OUT_DIR}")
    print("  counts:", dict(sorted(counts.items())))
    print("  alias tokens:", dict(sorted(alias_token_counts.items())))
    return stage_payload


if __name__ == "__main__":
    run_pass_b3()
