"""Fast (~2s) streaming decision-coverage, structural-zero & contradiction screen for R35 datasets.

Directly implements the pre-training decision-coverage audit from
`docs/r37-independent-audit-2026-12-18.md` §12.1 so structural zeroes, arithmetic
shortcuts, supervisory contradictions, and missing JSON key transitions are caught
in seconds before any GPU training or 12k synthesis run.

Usage:
    python scripts/screen_r35_decision_coverage.py \
        --train artifacts/r37-v2-prescale-gate-1500/train-1500.jsonl \
        --out scratch/decision_screen.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VAL60 = ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl"
DEFAULT_EXT89 = ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-ext-r35.jsonl"

_ALNUM_RE = re.compile(r"[^A-Z0-9]+")
_NON_DIGIT_RE = re.compile(r"[^0-9]+")
_VIN_CHASSIS_RE = re.compile(r"\b(VIN|CHASSIS|VEHICLE|AUTOMOBILE|RO-?RO)\b", re.I)
_GSTIN_ADJ_RE = re.compile(
    r"\bGST(?:IN)?\b[^A-Z0-9]{0,10}([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][0-9A-Z]Z[0-9A-Z])", re.I
)
_CR_ADJ_RE = re.compile(r"\bC\.?R\.?\s*NO\.?\s*[:#-]?\s*([A-Z0-9-]{4,20})", re.I)
_ISO6346_RE = re.compile(r"\b[A-Z]{3}[UJZ]\d{7}\b")
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


def _norm_alnum(text: str) -> str:
    return _ALNUM_RE.sub("", text.upper())


def _extract_region_texts_and_tops(rec: dict[str, Any]) -> list[tuple[int, int, float, str]]:
    """Return `(page_idx, region_idx, y_top_norm, text)` tuples from OCR pages."""
    out: list[tuple[int, int, float, str]] = []
    pages = rec.get("pages") or []
    for p_idx, page in enumerate(pages):
        if not isinstance(page, dict):
            continue
        regions = page.get("regions") or page.get("lines") or []
        p_h = float(page.get("height") or 1000.0)
        if p_h <= 0.0:
            p_h = 1000.0
        for r_idx, reg in enumerate(regions):
            if not isinstance(reg, dict):
                continue
            txt = str(reg.get("text") or "").strip()
            if not txt:
                continue
            bbox = reg.get("box") or reg.get("bbox")
            y_top = 0.0
            if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                y_val = float(bbox[1])
                y_top = y_val / p_h if y_val > 1.5 else y_val
            out.append((p_idx, r_idx, y_top, txt))
    return out


def _collect_json_transitions(obj: Any, path: str, out: set[tuple[str, str, str]]) -> None:
    """Collect ordered adjacent key pairs `(object_path, prev_key, next_key)` incl. START/END."""
    if isinstance(obj, dict):
        keys = list(obj.keys())
        prev = "<START>"
        for k in keys:
            out.add((path, prev, k))
            prev = k
            _collect_json_transitions(obj[k], f"{path}.{k}", out)
        out.add((path, prev, "<END>"))
    elif isinstance(obj, list):
        for item in obj:
            _collect_json_transitions(item, f"{path}[]", out)


def _iter_party_roles(parties: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    roles: list[tuple[str, dict[str, Any]]] = []
    for role in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
        p = parties.get(role)
        if isinstance(p, dict):
            roles.append((role, p))
    for ni, np in enumerate(parties.get("notifyParties") or []):
        if isinstance(np, dict):
            roles.append((f"notifyParties[{ni}]", np))
    return roles


def _gross_weight_kg(gw: dict[str, Any] | None) -> float | None:
    if not isinstance(gw, dict):
        return None
    val = gw.get("value")
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return None
    unit = str(gw.get("unit") or "kilogram").lower()
    if unit == "metric_tonne":
        return float(val) * 1000.0
    if unit == "pound":
        return float(val) * 0.45359237
    return float(val)


def _volume_cbm(vol: dict[str, Any] | None) -> float | None:
    if not isinstance(vol, dict):
        return None
    val = vol.get("value")
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return None
    unit = str(vol.get("unit") or "cubic_metre").lower()
    if unit == "cubic_foot":
        return float(val) * 0.02831685
    return float(val)


def scan_corpus(jsonl_paths: list[Path]) -> dict[str, Any]:
    """Stream one or more JSONL files and return structured decision-coverage metrics."""
    n_docs = 0
    cargo_states: Counter[str] = Counter()
    nested_different = 0
    non_nested_different = 0
    mixed_size_type_docs = 0
    partial_sgp_qty_docs = 0
    multi_family_sum_contradictions = 0
    one_ctr_unprinted_qty_digits = 0

    ge3_ctr_pos = 0
    ge3_ctr_div3 = 0
    two_ctr_pos = 0
    two_ctr_even = 0
    ge5_ctr_kg_per_ctr: list[float] = []
    c0_total = 0
    c0_short_non_roro = 0
    c0_exceed_one_unit_limit = 0
    c0_iso_distractor_docs = 0
    total_ctrs = 0
    leading_zero_serials = 0
    bare_seals = 0
    total_seals_checked = 0
    bank_to_order_docs = 0
    bank_to_order_cargo_importer_id_docs = 0
    uuid_or_short_pids = 0
    total_pids = 0

    # Party IDs
    role_multi_id_order: Counter[tuple[str, tuple[str, ...]]] = Counter()
    role_multi_id_multiset: Counter[tuple[str, tuple[str, ...]]] = Counter()
    roles_with_2_ids = 0
    roles_with_3plus_ids = 0
    multi_id_matchable = 0
    multi_id_spread_gt4_or_5pct_or_xpage = 0
    multi_id_substring_overlap = 0

    # Boundaries, repeated contacts, omissions, marks
    eligible_name_addr_pairs = 0
    same_region_name_addr = 0
    same_region_sep_counts: Counter[str] = Counter()

    repeated_cng_notify_with_cd = 0
    repeated_cng_notify_exact_cd = 0
    repeated_cng_notify_asymmetric = 0
    repeated_cng_notify_with_phone = 0
    repeated_cng_notify_exact_phone = 0

    omissions: Counter[str] = Counter()
    total_marks = 0
    short_alnum_marks = 0

    # Policy & corridor cues
    gstin_types: Counter[str] = Counter()
    cr_types: Counter[str] = Counter()
    uae_1003_types: Counter[str] = Counter()
    eg_docs = 0
    eg_importer_cue = 0
    eg_foreign_exporter_country_cue = 0

    # Ordered JSON key transitions
    transitions_union: set[tuple[str, str, str]] = set()
    transitions_doc_counts: Counter[tuple[str, str, str]] = Counter()

    for path in jsonl_paths:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                target = rec.get("target")
                if not isinstance(target, dict):
                    continue
                n_docs += 1
                raw_text = str(rec.get("joinedRawText") or "")
                raw_alnum = _norm_alnum(raw_text)
                raw_digits = _NON_DIGIT_RE.sub("", raw_text)
                regions = _extract_region_texts_and_tops(rec)

                # JSON transitions
                doc_trans: set[tuple[str, str, str]] = set()
                _collect_json_transitions(target, "$", doc_trans)
                transitions_union.update(doc_trans)
                for tr_item in doc_trans:
                    transitions_doc_counts[tr_item] += 1

                # Egypt corridor cues
                route = target.get("route") or {}
                pod = route.get("portOfDischarge") or {}
                pod_str = (
                    f"{pod.get('name', '')} {pod.get('country', '')} {pod.get('code', '')}".upper()
                )
                is_eg = (
                    ("EGYPT" in pod_str)
                    or (str(pod.get("code") or "")[:2].upper() == "EG")
                    or ("ACID" in raw_text.upper())
                )
                if is_eg:
                    eg_docs += 1
                    if "EGYPTIANIMPORTER" in raw_alnum:
                        eg_importer_cue += 1
                    if "FOREIGNEXPORTERCOUNTRY" in raw_alnum:
                        eg_foreign_exporter_country_cue += 1

                # Optional omissions
                tr_obj = target.get("transport") or {}
                if not target.get("billOfLadingNumber"):
                    omissions["billOfLadingNumber"] += 1
                if not tr_obj.get("vesselName"):
                    omissions["vesselName"] += 1
                if not pod.get("name"):
                    omissions["portOfDischarge.name"] += 1

                # Containers & cargo
                ctrs = target.get("containerInformation") or []
                total_ctrs += len(ctrs)
                sz_tp_set = set()
                raw_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
                for c in ctrs:
                    if not isinstance(c, dict):
                        continue
                    eq_id = str(c.get("equipmentIdentifier") or "").strip().upper()
                    if len(eq_id) == 11 and eq_id[4] == "0":
                        leading_zero_serials += 1
                    sz_tp = (c.get("sizeCategory"), c.get("typeCategory"))
                    if sz_tp != (None, None):
                        sz_tp_set.add(sz_tp)
                    seals_c = [
                        s
                        for s in (c.get("seals") or [])
                        if isinstance(s, dict) and s.get("sealNumber")
                    ]
                    if seals_c:
                        s0 = str(seals_c[0]["sealNumber"]).upper()
                        hit_ln = next((ln for ln in raw_lines if s0 in ln.upper()), "")
                        if hit_ln:
                            total_seals_checked += 1
                            hu = hit_ln.upper()
                            if not any(
                                tok in hu for tok in ("SEAL", "S/N", "SL:", "C.S.NO", "A.S.NO")
                            ):
                                bare_seals += 1
                if len(sz_tp_set) >= 2:
                    mixed_size_type_docs += 1

                goods_list = target.get("goodsItemDetails") or []
                g0 = goods_list[0] if goods_list and isinstance(goods_list[0], dict) else {}
                if not g0.get("description"):
                    omissions["goods.description"] += 1
                if not g0.get("grossWeight"):
                    omissions["goods.grossWeight"] += 1
                pkgs = g0.get("numberAndTypeOfPackages") or []
                if pkgs and isinstance(pkgs[0], dict) and not pkgs[0].get("packageFamily"):
                    omissions["goods.pkg[0].packageFamily"] += 1

                sgp = g0.get("splitGoodsPlacement") or []
                pkg_qtys = [
                    p["packageQuantity"]
                    for p in pkgs
                    if isinstance(p, dict)
                    and isinstance(p.get("packageQuantity"), int)
                    and not isinstance(p.get("packageQuantity"), bool)
                ]
                sgp_qtys = [
                    s["packageQuantity"]
                    for s in sgp
                    if isinstance(s, dict)
                    and isinstance(s.get("packageQuantity"), int)
                    and not isinstance(s.get("packageQuantity"), bool)
                ]
                if ctrs and 0 < len(sgp_qtys) < len(sgp):
                    partial_sgp_qty_docs += 1

                sp = sum(pkg_qtys)
                ss = sum(sgp_qtys)
                if not ctrs:
                    cargo_states["c0"] += 1
                    c0_total += 1
                    if _ISO6346_RE.search(raw_text):
                        c0_iso_distractor_docs += 1
                    if len(raw_text) < 3000 and not _VIN_CHASSIS_RE.search(raw_text):
                        c0_short_non_roro += 1
                    gw_kg = _gross_weight_kg(g0.get("grossWeight"))
                    vol_m3 = _volume_cbm(g0.get("volume"))
                    if (gw_kg is not None and gw_kg > 28000.0) or (
                        vol_m3 is not None and vol_m3 > 68.0
                    ):
                        c0_exceed_one_unit_limit += 1
                else:
                    if sp > 0 and ss > 0 and sp == ss:
                        cargo_states["equal"] += 1
                    elif sp == 0 and ss > 0:
                        cargo_states["rows_only"] += 1
                    elif sp > 0 and ss > 0 and sp != ss:
                        cargo_states["different"] += 1
                        if any(q == ss for q in pkg_qtys):
                            nested_different += 1
                        else:
                            non_nested_different += 1
                    elif sp > 0 and ss == 0:
                        cargo_states["total_only"] += 1
                    else:
                        cargo_states["neither"] += 1

                    # Contradiction: multiple distinct package families whose sum == sgp_sum!
                    distinct_fams = {
                        p.get("packageFamily")
                        for p in pkgs
                        if isinstance(p, dict)
                        and isinstance(p.get("packageQuantity"), int)
                        and p.get("packageFamily")
                    }
                    if len(pkg_qtys) >= 2 and len(distinct_fams) >= 2 and ss > 0 and sp == ss:
                        multi_family_sum_contradictions += 1

                    if len(ctrs) == 1 and len(sgp_qtys) == 1:
                        q_str = str(sgp_qtys[0])
                        if q_str not in raw_digits:
                            one_ctr_unprinted_qty_digits += 1

                    if len(ctrs) >= 3 and sp > 0:
                        ge3_ctr_pos += 1
                        if sp % 3 == 0:
                            ge3_ctr_div3 += 1
                    if len(ctrs) == 2 and sp > 0:
                        two_ctr_pos += 1
                        if sp % 2 == 0:
                            two_ctr_even += 1
                    if len(ctrs) >= 5:
                        gw_kg = _gross_weight_kg(g0.get("grossWeight"))
                        if gw_kg is not None and gw_kg > 0:
                            ge5_ctr_kg_per_ctr.append(gw_kg / len(ctrs))

                # Marks
                for mk in g0.get("marksAndNumbers") or []:
                    if isinstance(mk, str) and mk.strip():
                        total_marks += 1
                        ms = mk.strip()
                        if any(ch.isdigit() for ch in ms) and not any(ch.isspace() for ch in ms):
                            short_alnum_marks += 1

                # Parties: IDs, boundaries, omissions, contacts
                parties = target.get("parties") or {}
                role_entries = _iter_party_roles(parties)
                for role, p_obj in role_entries:
                    role_norm = "notifyParties[]" if role.startswith("notifyParties[") else role
                    p_name = str(p_obj.get("name") or "").strip()
                    p_addr = str(p_obj.get("addressLine") or "").strip()
                    if role != "shipper" and p_name and not p_addr:
                        omissions["non_shipper_missing_addressLine"] += 1

                    # 6-char name/address boundary inside a single OCR region
                    n_alnum = _norm_alnum(p_name)
                    a_alnum = _norm_alnum(p_addr)
                    if len(n_alnum) >= 6 and len(a_alnum) >= 6:
                        eligible_name_addr_pairs += 1
                        needle = n_alnum[-6:] + a_alnum[:6]
                        for _, _, _, rtxt in regions:
                            r_alnum = _norm_alnum(rtxt)
                            if needle in r_alnum:
                                same_region_name_addr += 1
                                # Inspect separator between last 6 name and first 6 addr chars
                                pat = (
                                    r"".join(re.escape(c) + r"[^A-Z0-9]*" for c in n_alnum[-6:-1])
                                    + re.escape(n_alnum[-1])
                                    + r"([^A-Z0-9]*)"
                                    + re.escape(a_alnum[0])
                                )
                                m_sep = re.search(pat, rtxt.upper())
                                sep_str = m_sep.group(1) if m_sep else ""
                                if "," in sep_str:
                                    same_region_sep_counts["comma"] += 1
                                elif ")" in sep_str:
                                    same_region_sep_counts["closing_paren"] += 1
                                elif sep_str.strip() == "":
                                    same_region_sep_counts["whitespace_only"] += 1
                                else:
                                    same_region_sep_counts["other"] += 1
                                break

                    # Party IDs
                    pids = [
                        x
                        for x in (p_obj.get("partyIdentifiers") or [])
                        if isinstance(x, dict) and x.get("identifierType") and x.get("value")
                    ]
                    for pid in pids:
                        total_pids += 1
                        val_s = str(pid["value"]).strip()
                        typ_s = str(pid["identifierType"])
                        if _UUID_RE.fullmatch(val_s) or (len(val_s) <= 6 and val_s.isdigit()):
                            uuid_or_short_pids += 1
                        if re.fullmatch(r"100\d{11}3", val_s):
                            uae_1003_types[typ_s] += 1
                        if re.fullmatch(
                            r"\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z]", val_s.upper()
                        ) and re.search(r"\bGST(?:IN)?\b", raw_text, re.I):
                            gstin_types[typ_s] += 1
                        for m_cr in _CR_ADJ_RE.finditer(raw_text):
                            if (
                                _norm_alnum(m_cr.group(1)) == _norm_alnum(val_s)
                                and len(_norm_alnum(val_s)) >= 4
                            ):
                                cr_types[typ_s] += 1
                                break

                    if len(pids) >= 2:
                        if len(pids) == 2:
                            roles_with_2_ids += 1
                        else:
                            roles_with_3plus_ids += 1
                        ord_types = tuple(str(x["identifierType"]) for x in pids)
                        mset_types = tuple(sorted(ord_types))
                        role_multi_id_order[(role_norm, ord_types)] += 1
                        role_multi_id_multiset[(role_norm, mset_types)] += 1

                        # Substring / equal check
                        vals_n = [_norm_alnum(str(x["value"])) for x in pids]
                        has_sub = False
                        for i_v in range(len(vals_n)):
                            for j_v in range(i_v + 1, len(vals_n)):
                                if (
                                    vals_n[i_v]
                                    and vals_n[j_v]
                                    and (vals_n[i_v] in vals_n[j_v] or vals_n[j_v] in vals_n[i_v])
                                ):
                                    has_sub = True
                        if has_sub:
                            multi_id_substring_overlap += 1
                        else:
                            # Locate each ID in regions to check spatial separation
                            locs_per_id: list[list[tuple[int, int, float]]] = []
                            for v_n in vals_n:
                                hits = [
                                    (p_i, r_i, yt)
                                    for p_i, r_i, yt, rt in regions
                                    if v_n and v_n in _norm_alnum(rt)
                                ]
                                locs_per_id.append(hits)
                            if all(locs_per_id):
                                multi_id_matchable += 1
                                # Check if any arrangement fits <=4 regions and <=0.05 y-span
                                min_same_page_rspan: int | None = None
                                min_same_page_yspan: float | None = None
                                pages_common = set.intersection(
                                    *({h[0] for h in lh} for lh in locs_per_id)
                                )
                                for pg in pages_common:
                                    pg_r = [[h[1] for h in lh if h[0] == pg] for lh in locs_per_id]
                                    pg_y = [[h[2] for h in lh if h[0] == pg] for lh in locs_per_id]
                                    best_r = min(
                                        max(a, b) - min(a, b) for a in pg_r[0] for b in pg_r[1]
                                    )
                                    best_y = min(abs(a - b) for a in pg_y[0] for b in pg_y[1])
                                    if min_same_page_rspan is None or best_r < min_same_page_rspan:
                                        min_same_page_rspan = best_r
                                    if min_same_page_yspan is None or best_y < min_same_page_yspan:
                                        min_same_page_yspan = best_y
                                if (
                                    not pages_common
                                    or (min_same_page_rspan is not None and min_same_page_rspan > 4)
                                    or (
                                        min_same_page_yspan is not None
                                        and min_same_page_yspan > 0.05
                                    )
                                ):
                                    multi_id_spread_gt4_or_5pct_or_xpage += 1

                # Bank / TO-ORDER consignee + cargo-body IMPORTER ID -> notifyParties[0] coverage
                cng = parties.get("consignee")
                nps = parties.get("notifyParties") or []
                np0 = nps[0] if nps and isinstance(nps[0], dict) else None
                cng_nm_u = (
                    str((cng or {}).get("name") or "").upper() if isinstance(cng, dict) else ""
                )
                is_bank_or_to = (
                    (cng is None)
                    or ("BANK" in cng_nm_u)
                    or ("TO ORDER" in cng_nm_u)
                    or (
                        "TO THE ORDER" in raw_text[:1500].upper()
                        and "BANK" in raw_text[:1500].upper()
                    )
                )
                if is_bank_or_to and isinstance(np0, dict) and not np0.get("sameAs"):
                    bank_to_order_docs += 1
                    np_pids = np0.get("partyIdentifiers") or []
                    for npid in np_pids:
                        nv = str(npid.get("value") or "").strip()
                        if nv and any(
                            nv in ln and "IMPORTER" in ln.upper() and "NOTIFY" not in ln.upper()
                            for ln in raw_lines
                        ):
                            bank_to_order_cargo_importer_id_docs += 1
                            break

                # Repeated Consignee == Notify[0] contact equality + asymmetric omission coverage
                if (
                    isinstance(cng, dict)
                    and isinstance(np0, dict)
                    and not np0.get("sameAs")
                    and str(cng.get("name") or "").strip()
                    and str(cng.get("name") or "").strip().upper()
                    == str(np0.get("name") or "").strip().upper()
                ):
                    cd_c = cng.get("contactDetails")
                    cd_n = np0.get("contactDetails")
                    if cd_c or cd_n:
                        repeated_cng_notify_with_cd += 1
                        if (
                            json.dumps(cd_c, sort_keys=True).lower()
                            == json.dumps(cd_n, sort_keys=True).lower()
                        ):
                            repeated_cng_notify_exact_cd += 1
                        elif cd_c and not cd_n:
                            repeated_cng_notify_asymmetric += 1
                    ph_c = [
                        str(x).strip().lower() for x in ((cd_c or {}).get("phoneNumbers") or [])
                    ]
                    ph_n = [
                        str(x).strip().lower() for x in ((cd_n or {}).get("phoneNumbers") or [])
                    ]
                    if ph_c or ph_n:
                        repeated_cng_notify_with_phone += 1
                        if ph_c == ph_n:
                            repeated_cng_notify_exact_phone += 1

    return {
        "n_docs": n_docs,
        "cargo_states": dict(cargo_states),
        "nested_different": nested_different,
        "non_nested_different": non_nested_different,
        "mixed_size_type_docs": mixed_size_type_docs,
        "partial_sgp_qty_docs": partial_sgp_qty_docs,
        "multi_family_sum_contradictions": multi_family_sum_contradictions,
        "one_ctr_unprinted_qty_digits": one_ctr_unprinted_qty_digits,
        "ge3_ctr_div3": [ge3_ctr_div3, ge3_ctr_pos],
        "two_ctr_even": [two_ctr_even, two_ctr_pos],
        "ge5_ctr_median_kg_per_ctr": round(statistics.median(ge5_ctr_kg_per_ctr), 1)
        if ge5_ctr_kg_per_ctr
        else None,
        "ge5_ctr_count": len(ge5_ctr_kg_per_ctr),
        "c0_total": c0_total,
        "c0_short_non_roro": c0_short_non_roro,
        "c0_exceed_one_unit_limit": c0_exceed_one_unit_limit,
        "c0_iso_distractor_docs": c0_iso_distractor_docs,
        "leading_zero_serials": [leading_zero_serials, total_ctrs],
        "bare_seals": [bare_seals, total_seals_checked],
        "bank_to_order_cargo_importer_id_docs": [
            bank_to_order_cargo_importer_id_docs,
            bank_to_order_docs,
        ],
        "uuid_or_short_pids": [uuid_or_short_pids, total_pids],
        "roles_with_2_ids": roles_with_2_ids,
        "roles_with_3plus_ids": roles_with_3plus_ids,
        "multi_id_matchable": multi_id_matchable,
        "multi_id_spread_gt4_or_5pct_or_xpage": multi_id_spread_gt4_or_5pct_or_xpage,
        "multi_id_substring_overlap": multi_id_substring_overlap,
        "role_multi_id_order": role_multi_id_order,
        "role_multi_id_multiset": role_multi_id_multiset,
        "eligible_name_addr_pairs": eligible_name_addr_pairs,
        "same_region_name_addr": same_region_name_addr,
        "same_region_sep_counts": dict(same_region_sep_counts),
        "repeated_cng_notify_exact_cd": [repeated_cng_notify_exact_cd, repeated_cng_notify_with_cd],
        "repeated_cng_notify_asymmetric": repeated_cng_notify_asymmetric,
        "repeated_cng_notify_exact_phone": [
            repeated_cng_notify_exact_phone,
            repeated_cng_notify_with_phone,
        ],
        "omissions": dict(omissions),
        "short_alnum_marks": [short_alnum_marks, total_marks],
        "gstin_types": dict(gstin_types),
        "cr_types": dict(cr_types),
        "uae_1003_types": dict(uae_1003_types),
        "eg_docs": eg_docs,
        "eg_importer_cue": eg_importer_cue,
        "eg_foreign_exporter_country_cue": eg_foreign_exporter_country_cue,
        "transitions_union": transitions_union,
        "transitions_doc_counts": transitions_doc_counts,
    }


def compare_train_vs_real(
    train_stats: dict[str, Any], real_stats: dict[str, Any]
) -> dict[str, Any]:
    """Compare training support against real validation support and emit veto flags."""
    missing_trans = sorted(real_stats["transitions_union"] - train_stats["transitions_union"])
    missing_trans_obs = sum(real_stats["transitions_doc_counts"][t] for t in missing_trans)
    total_real_trans_obs = sum(real_stats["transitions_doc_counts"].values())

    real_m_order: Counter = real_stats["role_multi_id_order"]
    train_m_order: Counter = train_stats["role_multi_id_order"]
    real_m_mset: Counter = real_stats["role_multi_id_multiset"]
    train_m_mset: Counter = train_stats["role_multi_id_multiset"]

    unseen_order_occ = sum(cnt for k, cnt in real_m_order.items() if train_m_order.get(k, 0) == 0)
    total_real_multi_occ = sum(real_m_order.values())
    unseen_mset_occ = sum(cnt for k, cnt in real_m_mset.items() if train_m_mset.get(k, 0) == 0)

    veto_failures: list[str] = []
    warnings: list[str] = []

    if (
        train_stats["cargo_states"].get("rows_only", 0) == 0
        and real_stats["cargo_states"].get("rows_only", 0) > 0
    ):
        veto_failures.append("STRUCTURAL_ZERO: cargo_state 'rows_only' = 0 in train")
    if train_stats["nested_different"] == 0 and real_stats["nested_different"] > 0:
        veto_failures.append(
            "STRUCTURAL_ZERO: nested multi-level packaging ('different') = 0 in train"
        )
    if train_stats["multi_family_sum_contradictions"] > 0:
        n_mf = train_stats["multi_family_sum_contradictions"]
        veto_failures.append(f"CONTRADICTION: {n_mf} multi-family package sum contradictions")
    if train_stats["one_ctr_unprinted_qty_digits"] > 0:
        n_u1 = train_stats["one_ctr_unprinted_qty_digits"]
        veto_failures.append(f"CONTRADICTION: {n_u1} 1-container targets with unprinted qty digits")
    if train_stats["mixed_size_type_docs"] == 0:
        veto_failures.append("STRUCTURAL_ZERO: mixed container size/type = 0 in train")
    if (
        train_stats["omissions"].get("goods.grossWeight", 0) == 0
        and real_stats["omissions"].get("goods.grossWeight", 0) > 0
    ):
        veto_failures.append("STRUCTURAL_ZERO: omitted grossWeight = 0 in train")
    if (
        train_stats["leading_zero_serials"][0] == 0
        and train_stats["leading_zero_serials"][1] >= 100
    ):
        veto_failures.append("STRUCTURAL_ZERO: leading-zero container serials = 0 in train")
    if train_stats["roles_with_3plus_ids"] == 0 and real_stats["roles_with_3plus_ids"] > 0:
        veto_failures.append("STRUCTURAL_ZERO: 3+ party identifiers on a single role = 0 in train")
    if (
        train_stats["multi_id_spread_gt4_or_5pct_or_xpage"] == 0
        and real_stats["multi_id_spread_gt4_or_5pct_or_xpage"] > 0
    ):
        veto_failures.append(
            "STRUCTURAL_ZERO: spatially separated multi-IDs (>4 boxes/>5% y/x-page) = 0 in train"
        )
    if (
        train_stats["same_region_sep_counts"].get("whitespace_only", 0) == 0
        and real_stats["same_region_sep_counts"].get("whitespace_only", 0) > 0
    ):
        veto_failures.append(
            "STRUCTURAL_ZERO: whitespace-only same-region name/address boundary = 0 in train"
        )

    # Arithmetic shortcut & policy checks
    d3_n, d3_den = train_stats["ge3_ctr_div3"]
    if d3_den >= 20 and (d3_n / d3_den) > 0.60:
        pct3 = 100.0 * d3_n / d3_den
        veto_failures.append(
            f"SHORTCUT: >=3-ctr totals divisible by 3 = {d3_n}/{d3_den} ({pct3:.1f}%)"
        )
    ev_n, ev_den = train_stats["two_ctr_even"]
    if ev_den >= 20 and (ev_n / ev_den) > 0.75:
        pct2 = 100.0 * ev_n / ev_den
        veto_failures.append(f"SHORTCUT: 2-ctr totals even = {ev_n}/{ev_den} ({pct2:.1f}%)")
    gst_bad = {
        k: v for k, v in train_stats["gstin_types"].items() if k != "TAX_REGISTRATION_NUMBER"
    }
    if gst_bad:
        veto_failures.append(
            f"POLICY_CONFLICT: GSTIN mapped to non-TAX_REGISTRATION_NUMBER: {gst_bad}"
        )
    cr_bad = {
        k: v for k, v in train_stats["cr_types"].items() if k != "COMMERCIAL_REGISTRATION_NUMBER"
    }
    if cr_bad:
        warnings.append(
            f"POLICY_WARN: CR NO. mapped to non-COMMERCIAL_REGISTRATION_NUMBER: {cr_bad}"
        )
    if train_stats["c0_total"] >= 10 and train_stats["c0_short_non_roro"] == 0:
        warnings.append("COVERAGE_WARN: short (<3k) non-RoRo c0 bills = 0 in train")
    if train_stats["c0_total"] >= 10 and train_stats["c0_exceed_one_unit_limit"] == 0:
        warnings.append("COVERAGE_WARN: c0 bills exceeding 28t/68m3 = 0 in train")
    if train_stats["c0_total"] >= 10 and train_stats["c0_iso_distractor_docs"] == 0:
        veto_failures.append("STRUCTURAL_ZERO: c0 bills with ISO-6346 ref distractor = 0 in train")
    bs_n, bs_den = train_stats["bare_seals"]
    if bs_den >= 50 and (bs_n / bs_den) < 0.35:
        pct_bs = 100.0 * bs_n / bs_den
        warnings.append(
            f"REALISM_WARN: bare unlabeled seals = {bs_n}/{bs_den} ({pct_bs:.1f}% < 35%)"
        )
    bk_n, bk_den = train_stats["bank_to_order_cargo_importer_id_docs"]
    if bk_den >= 8 and bk_n == 0:
        veto_failures.append(
            "STRUCTURAL_ZERO: Bank/TO-ORDER cargo-body IMPORTER ID -> notify[0] = 0 in train"
        )
    if (
        train_stats["repeated_cng_notify_exact_cd"][1] >= 20
        and train_stats["repeated_cng_notify_asymmetric"] == 0
    ):
        warnings.append(
            "COVERAGE_WARN: asymmetric repeated consignee/notify contact omission = 0 in train"
        )

    def _serialize(st: dict[str, Any]) -> dict[str, Any]:
        clean = dict(st)
        clean["transitions_unique_count"] = len(clean.pop("transitions_union"))
        clean.pop("transitions_doc_counts")
        clean.pop("role_multi_id_order")
        clean.pop("role_multi_id_multiset")
        return clean

    return {
        "verdict": "PASS" if not veto_failures else "FAIL",
        "veto_failures": veto_failures,
        "warnings": warnings,
        "train": _serialize(train_stats),
        "real": _serialize(real_stats),
        "coverage_deltas": {
            "missing_json_transitions_count": len(missing_trans),
            "missing_json_transition_obs": [missing_trans_obs, total_real_trans_obs],
            "missing_json_transitions_sample": [list(x) for x in missing_trans[:25]],
            "real_multi_id_unseen_order_occ": [unseen_order_occ, total_real_multi_occ],
            "real_multi_id_unseen_multiset_occ": [unseen_mset_occ, total_real_multi_occ],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Fast streaming decision-coverage & structural-zero screen for R35."
    )
    ap.add_argument("--train", type=Path, nargs="+", required=True, help="Training JSONL path(s)")
    ap.add_argument(
        "--real",
        type=Path,
        nargs="+",
        default=[DEFAULT_VAL60, DEFAULT_EXT89],
        help="Real reference JSONL path(s)",
    )
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    ap.add_argument(
        "--strict", action="store_true", help="Exit non-zero if any veto_failures occur"
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    train_stats = scan_corpus(args.train)
    real_stats = scan_corpus(args.real)
    report = compare_train_vs_real(train_stats, real_stats)
    elapsed = time.perf_counter() - t0
    report["elapsed_seconds"] = round(elapsed, 3)

    tr = report["train"]
    rl = report["real"]
    cd = report["coverage_deltas"]

    print(f"=== R35 DECISION-COVERAGE SCREEN ({elapsed:.2f}s) | VERDICT: {report['verdict']} ===")
    print(f"Train docs: {tr['n_docs']} | Real docs: {rl['n_docs']}")
    print(
        f"  Cargo states    train={tr['cargo_states']} (nested_diff={tr['nested_different']}) | "
        f"real={rl['cargo_states']} (nested_diff={rl['nested_different']})"
    )
    print(
        f"  Mixed sz/tp     train={tr['mixed_size_type_docs']} | real={rl['mixed_size_type_docs']}"
    )
    print(
        f"  Contradictions  multi_fam_sum={tr['multi_family_sum_contradictions']} | "
        f"1ctr_unprinted_digits={tr['one_ctr_unprinted_qty_digits']}"
    )
    print(
        f"  Shortcuts       div3={tr['ge3_ctr_div3']} (real={rl['ge3_ctr_div3']}) | "
        f"even2={tr['two_ctr_even']} (real={rl['two_ctr_even']}) | "
        f"med_kg_ge5={tr['ge5_ctr_median_kg_per_ctr']} (real={rl['ge5_ctr_median_kg_per_ctr']})"
    )
    print(
        f"  c0 & serials    c0_short={tr['c0_short_non_roro']}/{tr['c0_total']} "
        f"(real={rl['c0_short_non_roro']}/{rl['c0_total']}) | "
        f"c0_gt28t={tr['c0_exceed_one_unit_limit']}/{tr['c0_total']} | "
        f"c0_iso_dist={tr['c0_iso_distractor_docs']} | "
        f"lead0_ser={tr['leading_zero_serials']}"
    )
    print(
        f"  Seals & Bank    bare_seals={tr['bare_seals']} (real={rl['bare_seals']}) | "
        f"bank_cargo_imp={tr['bank_to_order_cargo_importer_id_docs']} | "
        f"uuid_short_ids={tr['uuid_or_short_pids']} (real={rl['uuid_or_short_pids']})"
    )
    print(
        f"  Multi-IDs       2id={tr['roles_with_2_ids']} 3+id={tr['roles_with_3plus_ids']} "
        f"spread={tr['multi_id_spread_gt4_or_5pct_or_xpage']}/{tr['multi_id_matchable']} "
        f"overlap={tr['multi_id_substring_overlap']} | "
        f"unseen_order={cd['real_multi_id_unseen_order_occ']} "
        f"unseen_mset={cd['real_multi_id_unseen_multiset_occ']}"
    )
    print(
        f"  Name/Addr bdry  train={tr['same_region_name_addr']}/{tr['eligible_name_addr_pairs']} "
        f"{tr['same_region_sep_counts']} | "
        f"real={rl['same_region_name_addr']}/{rl['eligible_name_addr_pairs']} "
        f"{rl['same_region_sep_counts']}"
    )
    print(
        f"  Repeat contacts train_cd={tr['repeated_cng_notify_exact_cd']} "
        f"asym={tr['repeated_cng_notify_asymmetric']} "
        f"phone={tr['repeated_cng_notify_exact_phone']} | "
        f"real_cd={rl['repeated_cng_notify_exact_cd']} "
        f"phone={rl['repeated_cng_notify_exact_phone']}"
    )
    print(f"  Omissions       train={tr['omissions']} | real={rl['omissions']}")
    print(f"  Short marks     train={tr['short_alnum_marks']} | real={rl['short_alnum_marks']}")
    print(
        f"  Policy          gstin={tr['gstin_types']} | cr={tr['cr_types']} | "
        f"uae_1003={tr['uae_1003_types']}"
    )
    print(
        f"  Egypt cues      eg_docs={tr['eg_docs']} EGYPTIAN_IMPORTER={tr['eg_importer_cue']} "
        f"FOREIGN_EXP_CTRY={tr['eg_foreign_exporter_country_cue']} | "
        f"real={rl['eg_docs']} {rl['eg_importer_cue']} {rl['eg_foreign_exporter_country_cue']}"
    )
    miss_o = cd["missing_json_transition_obs"]
    print(
        f"  JSON trans      missing={cd['missing_json_transitions_count']} "
        f"({miss_o[0]}/{miss_o[1]} real obs)"
    )
    if report["veto_failures"]:
        print("  VETO FAILURES:")
        for vf in report["veto_failures"]:
            print(f"    [FAIL] {vf}")
    if report["warnings"]:
        print("  WARNINGS:")
        for wn in report["warnings"]:
            print(f"    [WARN] {wn}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {args.out}")

    if args.strict and report["veto_failures"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
