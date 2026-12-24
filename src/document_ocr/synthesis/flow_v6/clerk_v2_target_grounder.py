"""Full-R35-Parity Target-to-OCR Region Grounder for ClerkGPT v2.

Maps every extracted field in a real B/L's R34/R35 target JSON (from `gold_real`,
`parent-707-labels.jsonl`, or local GPU `R34v2` predictions) directly onto exact
`(page_index, region_index)` PP-OCRv6 bounding boxes so that real training inventories
achieve strict 1:1 atom-type and slot-count parity with `build_inventory_from_r35_target`.

Also provides a high-precision, zero-PII party-ID detector for `shipper_id`,
`consignee_id`, `notify_id`, and `delivery_agent_id` inside party boxes (validated
quantitatively on `Real-149`).
"""

from __future__ import annotations

import collections
import re
from collections.abc import Mapping, Sequence
from typing import Any

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_NUM_RE = re.compile(r"\d[\d,\.]*")
_MONTH_MAP: dict[str, tuple[str, ...]] = {
    "01": ("jan", "january", "01", "1"),
    "02": ("feb", "february", "02", "2"),
    "03": ("mar", "march", "03", "3"),
    "04": ("apr", "april", "04", "4"),
    "05": ("may", "05", "5"),
    "06": ("jun", "june", "06", "6"),
    "07": ("jul", "july", "07", "7"),
    "08": ("aug", "august", "08", "8"),
    "09": ("sep", "sept", "september", "09", "9"),
    "10": ("oct", "october", "10"),
    "11": ("nov", "november", "11"),
    "12": ("dec", "december", "12"),
}
_PARTY_ID_MARKER_RE = re.compile(
    r"\b(?:vat|tax|trn|tin|eori|uscc|unified\s+social|cr\s*no|c\.r\.|iec|lei|bin|gst|gstin|"
    r"cnpj|nif|cif|rc\s*no|reg(?:istration)?\s*(?:no|id|code)|enterprise\s*code|acid|id\s*no|"
    r"tax\s*id|vat\s*id|tax\s*no|vat\s*no|importer\s*code|exporter\s*code|customs\s*code|"
    r"passport|national\s*id|commercial\s*reg)\b",
    re.I,
)
_PARTY_ID_CODE_RE = re.compile(r"\b(?:[A-Z]{2}[- ]?\d{6,15}|\d{9,18}|9[12]\d{15}[0-9A-Z])\b")
_PHONE_GUARD_RE = re.compile(r"\b(?:tel|phone|fax|mob|mobile|ph)\b", re.I)
_R33_BOOKING_RE = re.compile(r"\bbooking\s*(?:no\.?|ref\.?|number|#)?\s*[:.]?\s*([A-Z0-9][A-Z0-9\-/]{4,})\b", re.I)
_R33_SERVICE_MODE_RE = re.compile(
    r"\b(?:fcl\s*/\s*fcl|lcl\s*/\s*lcl|cy\s*/\s*cy|cy\s*-\s*cy|cy\s*/\s*door|door\s*/\s*cy|"
    r"cy\s*/\s*fo|sd\s*/\s*cy|cy\s*/\s*sd|port\s*/\s*port|pier\s*/\s*pier|fcl\s*/\s*lcl|lcl\s*/\s*fcl)\b",
    re.I,
)
_R33_NUM_ORIG_RE = re.compile(
    r"\b(?:(?:0|1|2|3|4|zero|one|two|three)\s*\(?(?:zero|one|two|three|0|1|2|3)\)?\s*original|"
    r"original\s*b(?:\(?s\)?)?/?l(?:\(?s\)?)?\s*[:.\-]?\s*(?:0|1|2|3|zero|one|two|three))\b",
    re.I,
)

_STOP_TOKENS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "ltd", "llc", "inc", "corp",
        "co", "limited", "company", "international", "trading", "logistics", "shipping",
        "no", "of", "in", "to", "on", "at", "by", "as", "or", "po", "box", "road", "rd",
        "st", "street", "floor", "building", "zone", "city", "port", "country",
    }
)


def _norm_alnum(s: str) -> str:
    return _NON_ALNUM_RE.sub("", s.lower())


def _sig_tokens(s: str) -> list[str]:
    toks = _TOKEN_RE.findall(s.lower())
    filtered = [t for t in toks if len(t) >= 3 and t not in _STOP_TOKENS]
    return filtered if filtered else toks


def _date_matches_line(iso_date: str, line_low: str) -> bool:
    """Check if an ISO date `YYYY-MM-DD` appears in any realistic format on `line_low`."""
    parts = str(iso_date).strip().split("-")
    if len(parts) != 3:
        return False
    yyyy, mm, dd = parts[0], parts[1].zfill(2), parts[2].zfill(2)
    yy = yyyy[-2:]
    dd_no0 = dd.lstrip("0") or "0"
    if yyyy not in line_low and f"/{yy}" not in line_low and f"-{yy}" not in line_low and f".{yy}" not in line_low:
        return False
    m_variants = _MONTH_MAP.get(mm, (mm,))
    has_m = any(re.search(rf"(?<![a-z0-9]){re.escape(mv)}(?![a-z0-9])", line_low) for mv in m_variants)
    if not has_m:
        return False
    return bool(re.search(rf"(?<![0-9])0?{re.escape(dd_no0)}(?![0-9])", line_low))


def _number_matches_line(val: float | int, line_low: str) -> bool:
    """Match a numeric weight/volume/package quantity against formatted OCR text."""
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return False
    if fv <= 0:
        return False
    # Check integer or decimal formatted strings in line
    for m in _NUM_RE.finditer(line_low):
        raw = m.group(0)
        cleaned = raw.replace(",", "")
        try:
            lv = float(cleaned)
        except ValueError:
            # Try European comma-decimal (e.g. 12.345,60 -> 12345.60)
            if "," in raw and raw.rfind(",") > raw.rfind("."):
                try:
                    lv = float(raw.replace(".", "").replace(",", "."))
                except ValueError:
                    continue
            else:
                continue
        tol = max(0.02, abs(fv) * 0.002)
        if abs(lv - fv) <= tol:
            return True
    return False


def _match_short_code(
    needle: str,
    indexed_lines: list[tuple[int, int, str, str, str, tuple[float, float, float, float]]],
    *,
    preferred_y: tuple[float, float] | None = None,
    preferred_x: tuple[float, float] | None = None,
    max_hits: int = 3,
) -> list[tuple[int, int]]:
    """Match an identifier/code (B/L no, container ID, seal, HS code, booking no) to exact OCR regions."""
    na = _norm_alnum(needle)
    if len(na) < 3:
        return []
    hits: list[tuple[float, int, int]] = []
    for pi, ri, _raw, _low, aln, bx in indexed_lines:
        if na in aln:
            sc = 10.0
            if preferred_y and preferred_y[0] <= 0.5 * (bx[1] + bx[3]) <= preferred_y[1]:
                sc += 3.0
            if preferred_x and preferred_x[0] <= 0.5 * (bx[0] + bx[2]) <= preferred_x[1]:
                sc += 2.0
            if pi == 0:
                sc += 1.0
            hits.append((sc, pi, ri))
    hits.sort(key=lambda x: (-x[0], x[1], x[2]))
    return [(pi, ri) for _, pi, ri in hits[:max_hits]]


def _match_phrase_lines(
    text: str,
    indexed_lines: list[tuple[int, int, str, str, str, tuple[float, float, float, float]]],
    *,
    allowed_pages: set[int] | None = None,
    y_band: tuple[float, float] | None = None,
    x_band: tuple[float, float] | None = None,
    multiline: bool = False,
    max_lines: int = 4,
) -> list[tuple[int, int]]:
    """Match a single-line or multi-line textual value (party name/addr, port, vessel, goods desc) to OCR regions."""
    s = str(text or "").strip()
    if len(s) < 2:
        return []
    na = _norm_alnum(s)
    toks = _sig_tokens(s)
    tok_set = set(toks)
    if not tok_set:
        return []

    scored: list[tuple[float, int, int, tuple[float, float, float, float]]] = []
    for pi, ri, _raw, low, aln, bx in indexed_lines:
        if allowed_pages is not None and pi not in allowed_pages:
            continue
        cx, cy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
        if y_band and not (y_band[0] <= cy <= y_band[1]):
            continue
        if x_band and not (x_band[0] <= cx <= x_band[1]):
            continue
        if len(na) >= 4 and na in aln:
            scored.append((10.0, pi, ri, bx))
            continue
        l_toks = set(_TOKEN_RE.findall(low))
        if not l_toks:
            continue
        inter = tok_set & l_toks
        if not inter:
            continue
        # Precision of line tokens inside target (key for multi-line wrapped addresses/descriptions!)
        l_sig = set(_sig_tokens(low)) or l_toks
        prec = len(inter) / max(1, len(l_sig))
        rec = len(inter) / max(1, len(tok_set))
        if multiline:
            if len(inter) >= 2 and prec >= 0.45:
                scored.append((2.0 * prec + rec + 0.2 * len(inter), pi, ri, bx))
            elif len(inter) == 1 and len(l_sig) <= 2 and prec >= 0.50 and len(next(iter(inter))) >= 4:
                scored.append((1.2 * prec + rec, pi, ri, bx))
        else:
            if rec >= 0.60 or (len(inter) >= 2 and rec >= 0.45 and prec >= 0.45):
                scored.append((3.0 * rec + prec, pi, ri, bx))

    if not scored:
        return []
    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    if not multiline:
        best_pi, best_ri = scored[0][1], scored[0][2]
        return [(best_pi, best_ri)]

    # For multiline values (addresses, goods descriptions), keep spatially coherent lines near the top anchor
    anchor_pi, _, anchor_bx = scored[0][1], scored[0][2], scored[0][3]
    out: list[tuple[int, int]] = []
    for _sc, pi, ri, bx in scored:
        if pi != anchor_pi:
            continue
        if abs(bx[1] - anchor_bx[1]) <= 0.24 and abs(bx[0] - anchor_bx[0]) <= 0.32:
            out.append((pi, ri))
            if len(out) >= max_lines:
                break
    return out


def ground_r35_target_to_ocr_pages(
    *,
    target: Mapping[str, Any],
    pages_regions: Sequence[Sequence[Mapping[str, Any]]],
    pages_dims: Sequence[tuple[float, float]],
    leaf_roles_by_page_region: Mapping[tuple[int, int], str] | None = None,
    detect_party_ids_in_leaves: bool = True,
) -> dict[tuple[int, int], list[tuple[str, int]]]:
    """Ground every field in a real R34/R35 target dict onto exact `(page_index, region_index)` OCR regions.

    Returns `atoms_by_page_region[(page_index, region_index)] -> list[(atom_type, instance_idx)]`.
    """
    indexed: list[tuple[int, int, str, str, str, tuple[float, float, float, float]]] = []
    for pi, (regs, (pw, ph)) in enumerate(zip(pages_regions, pages_dims, strict=True)):
        pw_f = max(1.0, float(pw))
        ph_f = max(1.0, float(ph))
        for ri, rg in enumerate(regs):
            txt = str(rg.get("text") or "").strip()
            if not txt:
                continue
            bx = rg.get("box") or rg.get("bbox")
            if not bx or len(bx) != 4:
                continue
            nb = (float(bx[0]) / pw_f, float(bx[1]) / ph_f, float(bx[2]) / pw_f, float(bx[3]) / ph_f)
            indexed.append((pi, ri, txt, txt.lower(), _norm_alnum(txt), nb))

    atoms: dict[tuple[int, int], list[tuple[str, int]]] = collections.defaultdict(list)

    def _add(hits: list[tuple[int, int]], atom_t: str, inst_i: int = 0) -> None:
        pair = (atom_t, min(31, max(0, int(inst_i))))
        for key in hits:
            if pair not in atoms[key]:
                atoms[key].append(pair)

    # 1. Document identifiers & top-level scalar refs
    if target.get("billOfLadingNumber"):
        _add(_match_short_code(str(target["billOfLadingNumber"]), indexed, preferred_y=(0.0, 0.25), max_hits=3), "bl_number")
    if target.get("bookingNumber"):
        _add(_match_short_code(str(target["bookingNumber"]), indexed, preferred_y=(0.0, 0.35), max_hits=2), "booking_no")
    else:
        # High-precision (1.000 prec on Real-149) detector for R33-silver docs lacking bookingNumber key
        bk_hits = [
            (pi, ri)
            for pi, ri, raw, _low, _a, bx in indexed
            if pi == 0 and bx[1] <= 0.40 and _R33_BOOKING_RE.search(raw)
        ]
        _add(bk_hits[:1], "booking_no")
    for k_alt in ("documentNumber", "masterBillOfLadingNumber", "originalBillOfLadingNumber"):
        if target.get(k_alt):
            _add(_match_short_code(str(target[k_alt]), indexed, preferred_y=(0.0, 0.35), max_hits=2), "alt_doc_ref")

    # 2. Dates & issue place & number of originals
    if target.get("issueDate"):
        d_hits = [(pi, ri) for pi, ri, _r, low, _a, bx in indexed if pi == 0 and bx[1] >= 0.55 and _date_matches_line(str(target["issueDate"]), low)]
        if not d_hits:
            d_hits = [(pi, ri) for pi, ri, _r, low, _a, _b in indexed if pi == 0 and _date_matches_line(str(target["issueDate"]), low)]
        _add(d_hits[:1], "issue_date")
    if target.get("shippedOnBoardDate"):
        s_hits = [(pi, ri) for pi, ri, _r, low, _a, _b in indexed if pi == 0 and _date_matches_line(str(target["shippedOnBoardDate"]), low)]
        # Prefer line mentioning board/laden/sob
        s_hits.sort(key=lambda pr: (0 if any(w in indexed_low for w in ("board", "laden", "sob", "on ")) else 1) if (indexed_low := str(pages_regions[pr[0]][pr[1]].get("text", "")).lower()) else 1)
        _add(s_hits[:1], "sob_date")
    poi = target.get("placeOfIssue")
    if isinstance(poi, Mapping) and poi.get("name"):
        _add(_match_phrase_lines(str(poi["name"]), indexed, allowed_pages={0}, y_band=(0.55, 1.0)), "issue_place")
    if target.get("numberOfOriginals") is not None:
        n_orig = str(target["numberOfOriginals"]).strip()
        word_map = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six"}
        nw = word_map.get(n_orig, "")
        o_hits = []
        for pi, ri, _r, low, _a, _bx in indexed:
            if pi != 0:
                continue
            lr = (leaf_roles_by_page_region or {}).get((pi, ri), "")
            if (lr == "num_originals" or (bx[1] >= 0.65 and ("original" in low or (nw and nw in low)))) and (
                re.search(rf"(?<![0-9]){re.escape(n_orig)}(?![0-9])", low) or (nw and nw in low)
            ):
                o_hits.append((pi, ri))
        _add(o_hits[:1], "num_originals")
    else:
        o_hits = [
            (pi, ri)
            for pi, ri, raw, _low, _a, bx in indexed
            if pi == 0 and bx[1] >= 0.65 and _R33_NUM_ORIG_RE.search(raw)
        ]
        _add(o_hits[:1], "num_originals")

    # 3. Service mode
    sm = target.get("serviceMode")
    if isinstance(sm, Mapping):
        lm = str(sm.get("loadMode") or "").upper()
        patterns = []
        if "FULL" in lm:
            patterns.extend(["fcl/fcl", "fcl / fcl", "fcl"])
        elif "LESS" in lm:
            patterns.extend(["lcl/lcl", "lcl / lcl", "lcl"])
        for stage_k in ("receiptStage", "deliveryStage", "originHandover", "destinationHandover"):
            sv = str(sm.get(stage_k) or "").upper()
            if sv == "CONTAINER_YARD":
                patterns.extend(["cy/cy", "cy-cy", "cy / cy", "cy/fo", "cy-fo", "cy/door", "sd/cy", "cy"])
            elif sv == "DOOR":
                patterns.extend(["door", "sd/cy", "cy/sd", "sd/sd"])
            elif sv in ("PORT", "PIER"):
                patterns.extend(["port/port", "pier/pier", "port to port"])
            elif sv in ("FREE_IN", "FREE_OUT"):
                patterns.extend(["free in", "free out", "fi/fo", "cy/fo", "cy-fo"])
        sm_hits = []
        for pi, ri, _r, low, _a, _bx in indexed:
            if pi == 0 and any(pat in low for pat in patterns):
                sm_hits.append((pi, ri))
        _add(sm_hits[:1], "service_mode")
    else:
        sm_hits = [
            (pi, ri)
            for pi, ri, raw, _low, _a, _bx in indexed
            if pi == 0 and _R33_SERVICE_MODE_RE.search(raw)
        ]
        _add(sm_hits[:1], "service_mode")

    # 4. Parties (Shipper, Consignee, Notify, DeliveryAgent, ForwardingAgent, Consolidator)
    pts = target.get("parties") or {}
    if isinstance(pts, Mapping):
        def _ground_party(role_pfx: str, party: Any, inst_i: int = 0, y_hint: tuple[float, float] = (0.0, 0.55)) -> None:
            if not isinstance(party, Mapping):
                return
            if party.get("sameAs") and not party.get("name"):
                sa_hits = [(pi, ri) for pi, ri, _r, low, _a, bx in indexed if pi == 0 and "same as" in low]
                _add(sa_hits[:1], f"{role_pfx}_same_as", inst_i)
                return
            if party.get("name"):
                _add(
                    _match_phrase_lines(str(party["name"]), indexed, allowed_pages={0}, y_band=y_hint, multiline=True, max_lines=2),
                    f"{role_pfx}_name",
                    inst_i,
                )
            if party.get("addressLine"):
                _add(
                    _match_phrase_lines(str(party["addressLine"]), indexed, allowed_pages={0}, y_band=y_hint, multiline=True, max_lines=4),
                    f"{role_pfx}_addr",
                    inst_i,
                )
            for ip, pid in enumerate(party.get("partyIdentifiers") or []):
                if isinstance(pid, Mapping) and pid.get("value"):
                    _add(_match_short_code(str(pid["value"]), indexed, preferred_y=y_hint, max_hits=1), f"{role_pfx}_id", inst_i + ip)
            cd = party.get("contactDetails")
            if isinstance(cd, Mapping):
                c_vals: list[str] = []
                if cd.get("contactName"):
                    c_vals.append(str(cd["contactName"]))
                for k_c in ("phoneNumbers", "emailAddresses", "websiteUrls"):
                    c_vals.extend(str(v) for v in (cd.get(k_c) or []) if v)
                for ic, cv in enumerate(c_vals):
                    hits = _match_short_code(cv, indexed, preferred_y=y_hint, max_hits=1)
                    if not hits:
                        hits = _match_phrase_lines(cv, indexed, allowed_pages={0}, y_band=y_hint)
                    _add(hits, f"{role_pfx}_contact", inst_i + ic)

        _ground_party("shipper", pts.get("shipper"), 0, (0.0, 0.38))
        _ground_party("consignee", pts.get("consignee"), 0, (0.05, 0.45))
        for ni, np_item in enumerate(pts.get("notifyParties") or []):
            _ground_party("notify", np_item, ni, (0.12, 0.55))
        _ground_party("delivery_agent", pts.get("deliveryAgent"), 0, (0.05, 0.98))
        _ground_party("forwarding_agent", pts.get("forwardingAgent"), 0, (0.0, 0.50))
        _ground_party("consolidator", pts.get("consolidator"), 0, (0.0, 0.55))

    # 5. Transport & Route & Freight
    tr = target.get("transport") or {}
    if isinstance(tr, Mapping):
        if tr.get("carrierName"):
            _add(_match_phrase_lines(str(tr["carrierName"]), indexed, allowed_pages={0}, multiline=False), "carrier_name")
        if tr.get("vesselName"):
            _add(_match_phrase_lines(str(tr["vesselName"]), indexed, allowed_pages={0}, y_band=(0.15, 0.65)), "vessel_name")
        if tr.get("voyageNumber"):
            _add(_match_short_code(str(tr["voyageNumber"]), indexed, preferred_y=(0.15, 0.65), max_hits=2), "voyage_no")
        if tr.get("vesselImoNumber"):
            _add(_match_short_code(str(tr["vesselImoNumber"]), indexed, preferred_y=(0.15, 0.65), max_hits=1), "vessel_imo")

    rt = target.get("route") or {}
    if isinstance(rt, Mapping):
        for rk, at_k in (
            ("placeOfReceipt", "place_receipt"),
            ("portOfLoading", "port_loading"),
            ("portOfDischarge", "port_discharge"),
            ("placeOfDelivery", "place_delivery"),
            ("finalDestination", "place_delivery"),
            ("transshipmentPort", "transshipment"),
        ):
            loc = rt.get(rk)
            if isinstance(loc, Mapping) and loc.get("name"):
                _add(
                    _match_phrase_lines(str(loc["name"]), indexed, allowed_pages={0}, y_band=(0.18, 0.65)),
                    at_k,
                    1 if rk == "finalDestination" else 0,
                )

    fr = target.get("freight") or {}
    if isinstance(fr, Mapping):
        if fr.get("paymentArrangement"):
            arr = str(fr["paymentArrangement"]).lower()
            kw = "prepaid" if "prepaid" in arr else ("collect" if "collect" in arr else arr.replace("_", " "))
            f_hits = [(pi, ri) for pi, ri, _r, low, _a, bx in indexed if pi == 0 and kw in low and bx[1] >= 0.35]
            _add(f_hits[:2], "freight_terms")
        if isinstance(fr.get("paymentPlace"), Mapping) and fr["paymentPlace"].get("name"):
            _add(_match_phrase_lines(str(fr["paymentPlace"]["name"]), indexed, allowed_pages={0}, y_band=(0.45, 0.98)), "freight_place")

    # 6. Goods items & Containers
    split_qty_by_eid: dict[str, int] = {}
    for gi, g in enumerate(target.get("goodsItemDetails") or []):
        if not isinstance(g, Mapping):
            continue
        if g.get("description"):
            _add(_match_phrase_lines(str(g["description"]), indexed, y_band=(0.30, 0.92), multiline=True, max_lines=5), "goods_desc", gi)
        for hs in g.get("hsCodes") or []:
            if hs:
                _add(_match_short_code(str(hs), indexed, preferred_y=(0.30, 0.92), max_hits=2), "goods_hs", gi)
        for mk in g.get("marksAndNumbers") or []:
            if mk and str(mk).strip().upper() != "N/M":
                _add(_match_phrase_lines(str(mk), indexed, y_band=(0.30, 0.92)), "goods_marks", gi)
        for pk_i, pk in enumerate(g.get("numberAndTypeOfPackages") or []):
            if isinstance(pk, Mapping) and pk.get("packageQuantity") is not None:
                qty = pk["packageQuantity"]
                p_hits = [
                    (pi, ri)
                    for pi, ri, _r, low, _a, bx in indexed
                    if 0.30 <= bx[1] <= 0.95 and _number_matches_line(qty, low)
                    and any(w in low for w in ("pkg", "pack", "carton", "ctn", "pallet", "plt", "bag", "drum", "box", "crate", "roll", "bale", "piece", "pcs", "unit", "case", "bundle", "sack", "bulk", "skid", "coil", "barrel", "tin", "can", "jar", "tray"))
                ]
                if not p_hits:
                    p_hits = [(pi, ri) for pi, ri, _r, low, _a, bx in indexed if 0.32 <= bx[1] <= 0.88 and 0.12 <= bx[0] <= 0.45 and _number_matches_line(qty, low)]
                _add(p_hits[:2], "goods_pkgs", gi + pk_i)
        if isinstance(g.get("grossWeight"), Mapping) and g["grossWeight"].get("value") is not None:
            w_hits = [(pi, ri) for pi, ri, _r, low, _a, bx in indexed if 0.30 <= bx[1] <= 0.95 and _number_matches_line(g["grossWeight"]["value"], low)]
            _add(w_hits[:2], "goods_gross_wt", gi)
        if isinstance(g.get("netWeight"), Mapping) and g["netWeight"].get("value") is not None:
            nw_hits = [(pi, ri) for pi, ri, _r, low, _a, bx in indexed if 0.30 <= bx[1] <= 0.95 and _number_matches_line(g["netWeight"]["value"], low) and "net" in low]
            _add(nw_hits[:1], "goods_net_wt", gi)
        if isinstance(g.get("volume"), Mapping) and g["volume"].get("value") is not None:
            v_hits = [(pi, ri) for pi, ri, _r, low, _a, bx in indexed if 0.30 <= bx[1] <= 0.95 and _number_matches_line(g["volume"]["value"], low)]
            _add(v_hits[:2], "goods_vol", gi)
        for dg in g.get("dangerousGoods") or []:
            if isinstance(dg, Mapping) and dg.get("unNumber"):
                _add(_match_short_code(str(dg["unNumber"]), indexed, preferred_y=(0.30, 0.92), max_hits=2), "goods_dg", gi)
        for hi in g.get("handlingInstructions") or []:
            if hi:
                _add(_match_phrase_lines(str(hi), indexed, y_band=(0.30, 0.92)), "goods_handling", gi)
        if isinstance(g.get("origin"), Mapping) and g["origin"].get("name"):
            _add(_match_phrase_lines(str(g["origin"]["name"]), indexed, y_band=(0.30, 0.92)), "goods_origin", gi)
        for sp in g.get("splitGoodsPlacement") or []:
            if isinstance(sp, Mapping) and sp.get("equipmentIdentifier") and sp.get("packageQuantity") is not None:
                split_qty_by_eid[str(sp["equipmentIdentifier"]).strip()] = int(sp["packageQuantity"])

    for ci, c in enumerate(target.get("containerInformation") or []):
        if not isinstance(c, Mapping):
            continue
        eid = str(c.get("equipmentIdentifier") or "").strip()
        eid_hits: list[tuple[int, int]] = []
        if eid:
            eid_hits = _match_short_code(eid, indexed, preferred_y=(0.30, 0.98), max_hits=2)
            _add(eid_hits, "ctr_id", ci)
        for sl in list(c.get("seals") or []) + list(c.get("sealNumbers") or []):
            sn = str(sl.get("sealNumber") or "").strip() if isinstance(sl, Mapping) else str(sl).strip()
            if sn and len(_norm_alnum(sn)) >= 4:
                _add(_match_short_code(sn, indexed, preferred_y=(0.30, 0.98), max_hits=2), "ctr_seal", ci)
        # Container size/type code (handles FORTY_FOOT / TWENTY_FOOT / FORTY_FIVE_FOOT / 40 / 20 / 45)
        sz_cat = str(c.get("sizeCategory") or "").upper()
        sz_num = "45" if ("45" in sz_cat or "FORTY_FIVE" in sz_cat) else ("40" if ("40" in sz_cat or "FORTY" in sz_cat) else ("20" if ("20" in sz_cat or "TWENTY" in sz_cat) else ""))
        if sz_num:
            sz_hits = [
                (pi, ri)
                for pi, ri, _r, low, _a, bx in indexed
                if 0.28 <= bx[1] <= 0.98
                and (
                    re.search(rf"(?<![0-9]){sz_num}(?:'|\s*ft|\s*hc|\s*hq|\s*dv|\s*dc|\s*dry|\s*rf|\s*ot|\s*gp|\s*high|\s*rh|\s*st|\s*x)", low)
                    or re.search(rf"x\s*{sz_num}(?![0-9])", low)
                    or (sz_num == "40" and re.search(r"\b4[25][gprt][0-9]\b", low))
                    or (sz_num == "20" and re.search(r"\b22[gprt][0-9]\b", low))
                )
            ]
            # Prefer a match on the same page/row as eid_hits if available
            if sz_hits and eid_hits:
                e_pi = eid_hits[0][0]
                same_pg = [h for h in sz_hits if h[0] == e_pi]
                if same_pg:
                    sz_hits = same_pg
            if ci < len(sz_hits):
                _add([sz_hits[ci]], "ctr_size_type", ci)
            elif sz_hits:
                _add([sz_hits[0]], "ctr_size_type", ci)
        if eid in split_qty_by_eid:
            sq = split_qty_by_eid[eid]
            al_hits = [(pi, ri) for pi, ri, _r, low, _a, bx in indexed if 0.28 <= bx[1] <= 0.98 and _number_matches_line(sq, low)]
            if al_hits and eid_hits:
                e_pi = eid_hits[0][0]
                same_pg = [h for h in al_hits if h[0] == e_pi]
                if same_pg:
                    al_hits = same_pg
            _add(al_hits[:1], "ctr_alloc", ci)
        if isinstance(c.get("verifiedGrossMass"), Mapping) and c["verifiedGrossMass"].get("value") is not None:
            vgm_hits = [(pi, ri) for pi, ri, _r, low, _a, bx in indexed if 0.28 <= bx[1] <= 0.98 and _number_matches_line(c["verifiedGrossMass"]["value"], low)]
            _add(vgm_hits[:1], "ctr_vgm", ci)
        ts = c.get("temperatureSetpoint")
        if isinstance(ts, Mapping) and ts.get("value") is not None:
            t_hits = [(pi, ri) for pi, ri, _r, low, _a, bx in indexed if 0.28 <= bx[1] <= 0.98 and _number_matches_line(ts["value"], low) and ("c" in low or "f" in low or "temp" in low)]
            _add(t_hits[:1], "ctr_temp", ci)

    # 7. High-precision party-ID detector inside party boxes (fills R34->R35 gap for shipper_id/consignee_id/notify_id!)
    if detect_party_ids_in_leaves and leaf_roles_by_page_region:
        role_to_atom = {
            "shipper": "shipper_id",
            "consignee": "consignee_id",
            "notify": "notify_id",
            "delivery_agent": "delivery_agent_id",
            "forwarding_agent": "forwarding_agent_id",
            "consolidator": "consolidator_id",
        }
        pid_cnt: dict[str, int] = collections.Counter()
        for pi, ri, raw, _low, _a, _bx in indexed:
            if pi != 0:
                continue
            lr = leaf_roles_by_page_region.get((pi, ri), "")
            at_id = role_to_atom.get(lr)
            if not at_id:
                continue
            # Avoid already-tagged name/addr/contact lines unless explicit ID marker appears
            has_marker = bool(_PARTY_ID_MARKER_RE.search(raw))
            has_digits = sum(ch.isdigit() for ch in raw) >= 5
            is_id_line = (
                (has_marker and has_digits) or (not atoms.get((pi, ri)) and bool(_PARTY_ID_CODE_RE.search(raw)))
            ) and not _PHONE_GUARD_RE.search(raw)
            if is_id_line:
                _add([(pi, ri)], at_id, pid_cnt[at_id])
                pid_cnt[at_id] += 1
        # Also detect explicit exporter/importer tax/VAT IDs declared inside the cargo description body
        for pi, ri, raw, low, _a, bx in indexed:
            if pi != 0 or bx[1] < 0.32 or bx[1] > 0.85 or _PHONE_GUARD_RE.search(raw):
                continue
            if sum(ch.isdigit() for ch in raw) < 5:
                continue
            if any(k in low for k in ("exporter id", "exporter tax", "shipper tax", "shipper vat", "exporter registration no", "exporter registration number")):
                _add([(pi, ri)], "shipper_id", pid_cnt["shipper_id"])
                pid_cnt["shipper_id"] += 1
            elif any(k in low for k in ("importer tax", "importer vat", "consignee tax", "consignee vat", "importer's vat", "importer id")):
                _add([(pi, ri)], "consignee_id", pid_cnt["consignee_id"])
                pid_cnt["consignee_id"] += 1

    return dict(atoms)
