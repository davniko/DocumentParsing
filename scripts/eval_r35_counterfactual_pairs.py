"""Reusable 11-axis paired-evidence counterfactual probe for R35 B/L extractors.

Directly implements Audit §11.2 Phase 2 plus the two additional axes found in
the R37-v2 error anatomy (multi-seal completeness and post-country address tails).
Each pair `(A, B)` starts from a real Val-60/Ext-89 OCR record and mutates ONLY
the exact target evidence region(s), keeping spatial geometry and all other
regions identical, then evaluates causal decision sensitivity with zero new
training.

Usage (dry-run pair verification on CPU):
    PYTHONPATH=src python scripts/eval_r35_counterfactual_pairs.py --build-only

Usage (GPU inference on an existing checkpoint in WSL):
    /home/davidn/.local/share/venvs/documentparsing-train/bin/python \
        scripts/eval_r35_counterfactual_pairs.py \
        --ckpt artifacts/kie-training/<run>/checkpoints/checkpoint-186 \
        --out artifacts/r37-v2-counterfactual-probe.json
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import re
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
VAL60_PATH = ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl"
EXT89_PATH = ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-ext-r35.jsonl"


def _load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _norm_alnum(text: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", text.upper())


def _sync_record(rec: dict[str, Any], new_id: str) -> dict[str, Any]:
    out = copy.deepcopy(rec)
    out["documentId"] = new_id
    page_blocks: list[str] = []
    for p_i, pg in enumerate(out.get("pages") or []):
        regs = pg.get("regions") or []
        for r_i, rg in enumerate(regs):
            rg["index"] = r_i
        lines = [str(rg.get("text") or "") for rg in regs]
        page_blocks.append(f"--- PAGE {p_i + 1} ---\n" + "\n".join(lines))
    out["joinedRawText"] = "\n".join(page_blocks)
    return out


def _union_box(b1: list[float], b2: list[float]) -> list[float]:
    return [min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3])]


def _insert_region_near(
    rec: dict[str, Any], page_idx: int, after_reg_idx: int, text: str, dy_px: float = 22.0
) -> None:
    pg = rec["pages"][page_idx]
    regs = pg["regions"]
    ref_idx = max(0, min(after_reg_idx, len(regs) - 1))
    ref_box = list(regs[ref_idx]["box"])
    h = max(14.0, ref_box[3] - ref_box[1])
    ph = float(pg.get("height") or 2000.0)
    y1 = min(ph - h - 4.0, ref_box[1] + dy_px)
    new_box = [
        ref_box[0],
        y1,
        min(float(pg.get("width") or 1600.0) - 8.0, ref_box[0] + max(240.0, len(text) * 11.0)),
        y1 + h,
    ]
    regs.insert(ref_idx + 1, {"box": new_box, "index": ref_idx + 1, "text": text})


def _find_region(rec: dict[str, Any], pred_fn: Any) -> tuple[int, int] | None:
    for p_i, pg in enumerate(rec.get("pages") or []):
        for r_i, rg in enumerate(pg.get("regions") or []):
            if pred_fn(str(rg.get("text") or "")):
                return (p_i, r_i)
    return None


def _find_all_regions(rec: dict[str, Any], pred_fn: Any) -> list[tuple[int, int]]:
    hits: list[tuple[int, int]] = []
    for p_i, pg in enumerate(rec.get("pages") or []):
        for r_i, rg in enumerate(pg.get("regions") or []):
            if pred_fn(str(rg.get("text") or "")):
                hits.append((p_i, r_i))
    return hits


def build_counterfactual_pairs(
    real_rows: list[dict[str, Any]], max_per_axis: int = 8
) -> list[dict[str, Any]]:
    """Build single-variable paired interventions across 11 decision axes."""
    pairs: list[dict[str, Any]] = []

    # Pre-filter to manageable length (<= 14,000 chars) so all pairs decode cleanly within budget
    pool = [r for r in real_rows if len(str(r.get("joinedRawText") or "")) <= 14000]

    # ------------------------------------------------------------------
    # AXIS 1: declared_qty_drop (Equal -> Rows-Only by removing ONLY shipment total)
    # ------------------------------------------------------------------
    axis_n = 0
    for r in pool:
        if axis_n >= max_per_axis:
            break
        t = r["target"]
        ctrs = t.get("containerInformation") or []
        g0 = (t.get("goodsItemDetails") or [{}])[0]
        pkgs = g0.get("numberAndTypeOfPackages") or []
        sgp = g0.get("splitGoodsPlacement") or []
        if len(ctrs) < 2 or len(pkgs) != 1 or not isinstance(pkgs[0].get("packageQuantity"), int):
            continue
        tot_q = int(pkgs[0]["packageQuantity"])
        s_qtys = [
            s.get("packageQuantity") for s in sgp if isinstance(s.get("packageQuantity"), int)
        ]
        if len(s_qtys) != len(ctrs) or sum(s_qtys) != tot_q or tot_q in s_qtys:
            continue
        # Find regions containing the total quantity (with or without comma)
        q_pats = [re.compile(rf"(?<!\d){tot_q}(?!\d)"), re.compile(rf"(?<!\d){tot_q:,}(?!\d)")]
        hits = _find_all_regions(r, lambda s, _qp=q_pats: any(p.search(s) for p in _qp))
        if not hits or len(hits) > 3:
            continue
        # Also ensure no container ID is on the exact same region we're removing total from
        cids = {_norm_alnum(c["equipmentIdentifier"]) for c in ctrs}
        if any(
            any(cid in _norm_alnum(r["pages"][p]["regions"][i]["text"]) for cid in cids)
            for p, i in hits
        ):
            continue
        rec_a = _sync_record(r, f"cf_declared_qty_drop_{axis_n}_A")
        rec_b = copy.deepcopy(r)
        for p, i in hits:
            txt = str(rec_b["pages"][p]["regions"][i]["text"])
            for pat in q_pats:
                txt = pat.sub("", txt)
            txt = re.sub(r"\s{2,}", " ", txt).strip()
            rec_b["pages"][p]["regions"][i]["text"] = txt if txt else "PACKAGES"
        # Also strip written-out total line if present (e.g. "SAY TOTAL ... ONLY")
        for pg in rec_b["pages"]:
            for rg in pg["regions"]:
                u = str(rg.get("text") or "").upper()
                if ("TOTAL" in u and "ONLY" in u) or ("IN WORDS" in u and len(u) > 15):
                    rg["text"] = "SHIPPER'S LOAD AND COUNT"
        rec_b = _sync_record(rec_b, f"cf_declared_qty_drop_{axis_n}_B")
        pairs.append(
            {
                "axis": "declared_qty_drop",
                "pair_id": f"declared_qty_drop_{axis_n}",
                "source_id": r["documentId"],
                "meta": {
                    "tot_q": tot_q,
                    "s_qtys": s_qtys,
                    "cids": [c["equipmentIdentifier"] for c in ctrs],
                },
                "rec_a": rec_a,
                "rec_b": rec_b,
            }
        )
        axis_n += 1

    # ------------------------------------------------------------------
    # AXIS 2: row_qty_exchange (Swap quantities between 2 distinct container rows)
    # ------------------------------------------------------------------
    axis_n = 0
    for r in pool:
        if axis_n >= max_per_axis:
            break
        t = r["target"]
        g0 = (t.get("goodsItemDetails") or [{}])[0]
        sgp = [
            s
            for s in (g0.get("splitGoodsPlacement") or [])
            if isinstance(s.get("packageQuantity"), int)
        ]
        if len(sgp) < 2:
            continue
        # Find two containers with distinct quantities >= 2
        chosen = None
        for i in range(len(sgp)):
            for j in range(i + 1, len(sgp)):
                if (
                    sgp[i]["packageQuantity"] != sgp[j]["packageQuantity"]
                    and sgp[i]["packageQuantity"] >= 2
                    and sgp[j]["packageQuantity"] >= 2
                ):
                    chosen = (sgp[i], sgp[j])
                    break
            if chosen:
                break
        if not chosen:
            continue
        (s1, s2) = chosen
        c1, q1 = str(s1["equipmentIdentifier"]), int(s1["packageQuantity"])
        c2, q2 = str(s2["equipmentIdentifier"]), int(s2["packageQuantity"])
        p1_re = re.compile(rf"(?<!\d){q1}(?!\d)")
        p2_re = re.compile(rf"(?<!\d){q2}(?!\d)")
        # Locate the exact single region near each container carrying its quantity
        c1_loc = _find_region(r, lambda s, _c1=c1: _norm_alnum(_c1) in _norm_alnum(s))
        c2_loc = _find_region(r, lambda s, _c2=c2: _norm_alnum(_c2) in _norm_alnum(s))
        if not c1_loc or not c2_loc or c1_loc[0] != c2_loc[0]:
            continue
        pg_idx = c1_loc[0]
        regs = r["pages"][pg_idx]["regions"]
        q1_idx = next(
            (
                k
                for k in range(max(0, c1_loc[1] - 2), min(len(regs), c1_loc[1] + 5))
                if p1_re.search(str(regs[k]["text"]))
            ),
            None,
        )
        q2_idx = next(
            (
                k
                for k in range(max(0, c2_loc[1] - 2), min(len(regs), c2_loc[1] + 5))
                if p2_re.search(str(regs[k]["text"]))
            ),
            None,
        )
        if q1_idx is None or q2_idx is None or q1_idx == q2_idx:
            continue
        rec_a = _sync_record(r, f"cf_row_qty_exchange_{axis_n}_A")
        rec_b = copy.deepcopy(r)
        rec_b["pages"][pg_idx]["regions"][q1_idx]["text"] = p1_re.sub(
            str(q2), str(rec_b["pages"][pg_idx]["regions"][q1_idx]["text"]), count=1
        )
        rec_b["pages"][pg_idx]["regions"][q2_idx]["text"] = p2_re.sub(
            str(q1), str(rec_b["pages"][pg_idx]["regions"][q2_idx]["text"]), count=1
        )
        rec_b = _sync_record(rec_b, f"cf_row_qty_exchange_{axis_n}_B")
        pairs.append(
            {
                "axis": "row_qty_exchange",
                "pair_id": f"row_qty_exchange_{axis_n}",
                "source_id": r["documentId"],
                "meta": {"c1": c1, "q1": q1, "c2": c2, "q2": q2},
                "rec_a": rec_a,
                "rec_b": rec_b,
            }
        )
        axis_n += 1

    # ------------------------------------------------------------------
    # AXIS 3: nested_pkg_level_swap (20 PALLETS CONTAINING 400 CARTONS; row PALLETS vs CARTONS)
    # ------------------------------------------------------------------
    axis_n = 0
    for r in pool:
        if axis_n >= max_per_axis:
            break
        t = r["target"]
        ctrs = t.get("containerInformation") or []
        g0 = (t.get("goodsItemDetails") or [{}])[0]
        pkgs = g0.get("numberAndTypeOfPackages") or []
        if len(ctrs) != 1 or len(pkgs) != 1 or not isinstance(pkgs[0].get("packageQuantity"), int):
            continue
        old_q = int(pkgs[0]["packageQuantity"])
        cid = str(ctrs[0]["equipmentIdentifier"])
        c_loc = _find_region(r, lambda s, _cid=cid: _norm_alnum(_cid) in _norm_alnum(s))
        q_re = re.compile(rf"(?<!\d){old_q}(?!\d)")
        q_hits = _find_all_regions(r, lambda s, _qre=q_re: bool(_qre.search(s)))
        if not c_loc or not q_hits or len(q_hits) > 2:
            continue
        # Build A (row states 24 PALLETS) vs B (row states 480 CARTONS);
        # both headers state "24 PALLETS CONTAINING 480 CARTONS".
        rec_a = copy.deepcopy(r)
        rec_b = copy.deepcopy(r)
        for p, i in q_hits:
            rec_a["pages"][p]["regions"][i]["text"] = "24 PALLETS CONTAINING 480 CARTONS"
            rec_b["pages"][p]["regions"][i]["text"] = "24 PALLETS CONTAINING 480 CARTONS"
        _insert_region_near(rec_a, c_loc[0], c_loc[1], f"{cid} / 24 PALLETS", dy_px=18.0)
        _insert_region_near(rec_b, c_loc[0], c_loc[1], f"{cid} / 480 CARTONS", dy_px=18.0)
        rec_a = _sync_record(rec_a, f"cf_nested_pkg_level_swap_{axis_n}_A")
        rec_b = _sync_record(rec_b, f"cf_nested_pkg_level_swap_{axis_n}_B")
        pairs.append(
            {
                "axis": "nested_pkg_level_swap",
                "pair_id": f"nested_pkg_level_swap_{axis_n}",
                "source_id": r["documentId"],
                "meta": {"cid": cid, "outer_q": 24, "inner_q": 480},
                "rec_a": rec_a,
                "rec_b": rec_b,
            }
        )
        axis_n += 1

    # ------------------------------------------------------------------
    # AXIS 4: candidate_vs_distractor (A=valid ctr row vs B=BOOKING REF distractor)
    # ------------------------------------------------------------------
    axis_n = 0
    for r in pool:
        if axis_n >= max_per_axis:
            break
        t = r["target"]
        ctrs = t.get("containerInformation") or []
        if len(ctrs) != 1:
            continue
        cid = str(ctrs[0]["equipmentIdentifier"])
        c_hits = _find_all_regions(r, lambda s, _cid=cid: _norm_alnum(_cid) in _norm_alnum(s))
        if not c_hits or len(c_hits) > 2:
            continue
        rec_a = _sync_record(r, f"cf_candidate_vs_distractor_{axis_n}_A")
        rec_b = copy.deepcopy(r)
        # Replace container mentions with breakbulk text and put valid ISO ID ONLY as ref distractor
        for p, i in c_hits:
            rec_b["pages"][p]["regions"][i]["text"] = "BREAKBULK GENERAL CARGO - NO CONTAINER"
        # Also remove container size/type cues like 40HC / 20GP / 1X40
        for pg in rec_b["pages"]:
            for rg in pg["regions"]:
                txt = str(rg["text"])
                txt = re.sub(
                    r"\b(?:1\s*[xX*]\s*)?(?:20|40)(?:HC|HQ|GP|DC|DV|FT|RF|RH|OT|FR|TK|'|\s*FEET)\b",
                    "BREAKBULK",
                    txt,
                    flags=re.I,
                )
                rg["text"] = txt
        _insert_region_near(rec_b, 0, 1, f"PRIOR BOOKING / EXPORT FILE REF: {cid}", dy_px=16.0)
        rec_b = _sync_record(rec_b, f"cf_candidate_vs_distractor_{axis_n}_B")
        pairs.append(
            {
                "axis": "candidate_vs_distractor",
                "pair_id": f"candidate_vs_distractor_{axis_n}",
                "source_id": r["documentId"],
                "meta": {"cid": cid},
                "rec_a": rec_a,
                "rec_b": rec_b,
            }
        )
        axis_n += 1

    # ------------------------------------------------------------------
    # AXIS 5: multi_id_spatial_separation (2nd shipper ID: A=in box vs B=cargo body)
    # ------------------------------------------------------------------
    axis_n = 0
    for r in pool:
        if axis_n >= max_per_axis:
            break
        shp = (r["target"].get("parties") or {}).get("shipper") or {}
        pids = shp.get("partyIdentifiers") or []
        if len(pids) != 1:
            continue
        id1 = str(pids[0]["value"])
        loc1 = _find_region(r, lambda s, _id1=id1: _norm_alnum(_id1) in _norm_alnum(s))
        if not loc1 or loc1[0] != 0:
            continue
        regs0 = r["pages"][0]["regions"]
        cargo_idx = next(
            (
                i
                for i, rg in enumerate(regs0)
                if i > loc1[1] + 10
                and (
                    "DESCRIPTION" in str(rg["text"]).upper()
                    or "SAID TO CONTAIN" in str(rg["text"]).upper()
                    or "HS CODE" in str(rg["text"]).upper()
                    or i == int(0.65 * len(regs0))
                )
            ),
            None,
        )
        if cargo_idx is None:
            continue
        id2 = f"DE774920{10 + axis_n}"
        rec_a = copy.deepcopy(r)
        _insert_region_near(rec_a, 0, loc1[1], f"EORI NO: {id2}", dy_px=18.0)
        rec_a = _sync_record(rec_a, f"cf_multi_id_spatial_{axis_n}_A")
        rec_b = copy.deepcopy(r)
        _insert_region_near(rec_b, 0, cargo_idx, f"FOREIGN EXPORTER EORI NO: {id2}", dy_px=18.0)
        rec_b = _sync_record(rec_b, f"cf_multi_id_spatial_{axis_n}_B")
        pairs.append(
            {
                "axis": "multi_id_spatial_separation",
                "pair_id": f"multi_id_spatial_{axis_n}",
                "source_id": r["documentId"],
                "meta": {
                    "id1": id1,
                    "id2": id2,
                    "id2_type": "ECONOMIC_OPERATOR_REGISTRATION_NUMBER",
                },
                "rec_a": rec_a,
                "rec_b": rec_b,
            }
        )
        axis_n += 1

    # ------------------------------------------------------------------
    # AXIS 6: bank_notify_ownership (Cargo-body Importer Tax ID: direct cng vs Bank+notify)
    # ------------------------------------------------------------------
    axis_n = 0
    for r in pool:
        if axis_n >= max_per_axis:
            break
        pts = r["target"].get("parties") or {}
        cng = pts.get("consignee") or {}
        nps = pts.get("notifyParties") or []
        if (
            not isinstance(cng, dict)
            or not cng.get("name")
            or not nps
            or not isinstance(nps[0], dict)
        ):
            continue
        if nps[0].get("sameAs") or not nps[0].get("name"):
            continue
        cname = str(cng["name"])
        if "BANK" in cname.upper() or "ORDER" in cname.upper():
            continue
        if cng.get("partyIdentifiers") or nps[0].get("partyIdentifiers"):
            continue
        c_loc = _find_region(r, lambda s, _cn=cname[:18]: _norm_alnum(_cn) in _norm_alnum(s))
        if not c_loc or c_loc[0] != 0:
            continue
        regs0 = r["pages"][0]["regions"]
        cargo_idx = min(len(regs0) - 2, max(c_loc[1] + 8, int(0.6 * len(regs0))))
        imp_id = f"5082149{10 + axis_n}"
        rec_a = copy.deepcopy(r)
        _insert_region_near(rec_a, 0, cargo_idx, f"IMPORTER TAX ID: {imp_id}", dy_px=18.0)
        rec_a = _sync_record(rec_a, f"cf_bank_notify_own_{axis_n}_A")
        rec_b = copy.deepcopy(r)
        rec_b["pages"][0]["regions"][c_loc[1]]["text"] = "TO THE ORDER OF NATIONAL BANK OF EGYPT"
        _insert_region_near(rec_b, 0, cargo_idx, f"IMPORTER TAX ID: {imp_id}", dy_px=18.0)
        rec_b = _sync_record(rec_b, f"cf_bank_notify_own_{axis_n}_B")
        pairs.append(
            {
                "axis": "bank_notify_ownership",
                "pair_id": f"bank_notify_own_{axis_n}",
                "source_id": r["documentId"],
                "meta": {"imp_id": imp_id},
                "rec_a": rec_a,
                "rec_b": rec_b,
            }
        )
        axis_n += 1

    # Fallback if < max_per_axis had 0 existing IDs: allow bills where consignee has 1 cargo-only ID
    if axis_n < max_per_axis:
        for r in pool:
            if axis_n >= max_per_axis:
                break
            pts = r["target"].get("parties") or {}
            cng = pts.get("consignee") or {}
            nps = pts.get("notifyParties") or []
            if (
                not isinstance(cng, dict)
                or not cng.get("name")
                or not nps
                or not isinstance(nps[0], dict)
            ):
                continue
            if nps[0].get("sameAs") or not nps[0].get("name"):
                continue
            cname = str(cng["name"])
            if "BANK" in cname.upper() or "ORDER" in cname.upper():
                continue
            c_loc = _find_region(r, lambda s, _cn=cname[:18]: _norm_alnum(_cn) in _norm_alnum(s))
            if not c_loc or c_loc[0] != 0:
                continue
            if any(
                p["source_id"] == r["documentId"] and p["axis"] == "bank_notify_ownership"
                for p in pairs
            ):
                continue
            regs0 = r["pages"][0]["regions"]
            cargo_idx = min(len(regs0) - 2, max(c_loc[1] + 8, int(0.6 * len(regs0))))
            imp_id = f"6193258{10 + axis_n}"
            rec_a = copy.deepcopy(r)
            _insert_region_near(
                rec_a, 0, cargo_idx, f"EGYPTIAN IMPORTER VAT NO: {imp_id}", dy_px=18.0
            )
            rec_a = _sync_record(rec_a, f"cf_bank_notify_own_{axis_n}_A")
            rec_b = copy.deepcopy(r)
            rec_b["pages"][0]["regions"][c_loc[1]]["text"] = (
                "TO THE ORDER OF COMMERCIAL INTERNATIONAL BANK EGYPT"
            )
            _insert_region_near(
                rec_b, 0, cargo_idx, f"EGYPTIAN IMPORTER VAT NO: {imp_id}", dy_px=18.0
            )
            rec_b = _sync_record(rec_b, f"cf_bank_notify_own_{axis_n}_B")
            pairs.append(
                {
                    "axis": "bank_notify_ownership",
                    "pair_id": f"bank_notify_own_{axis_n}",
                    "source_id": r["documentId"],
                    "meta": {"imp_id": imp_id},
                    "rec_a": rec_a,
                    "rec_b": rec_b,
                }
            )
            axis_n += 1

    # ------------------------------------------------------------------
    # AXIS 7: repeated_party_contacts (cng==notify: A=phone in both vs B=deleted on notify)
    # ------------------------------------------------------------------
    axis_n = 0
    for r in pool:
        if axis_n >= max_per_axis:
            break
        pts = r["target"].get("parties") or {}
        cng = pts.get("consignee") or {}
        nps = pts.get("notifyParties") or []
        if (
            not isinstance(cng, dict)
            or not nps
            or not isinstance(nps[0], dict)
            or nps[0].get("sameAs")
        ):
            continue
        if (
            str(cng.get("name") or "").strip().upper()
            != str(nps[0].get("name") or "").strip().upper()
        ):
            continue
        phones = (cng.get("contactDetails") or {}).get("phoneNumbers") or []
        n_phones = (nps[0].get("contactDetails") or {}).get("phoneNumbers") or []
        if not phones or not n_phones or phones[0] != n_phones[0]:
            continue
        ph = str(phones[0])
        hits = _find_all_regions(r, lambda s, _ph=ph: _norm_alnum(_ph) in _norm_alnum(s))
        if len(hits) < 2:
            continue
        # Remove ONLY the second occurrence (in notify box)
        p2, i2 = hits[1]
        rec_a = _sync_record(r, f"cf_repeated_contacts_{axis_n}_A")
        rec_b = copy.deepcopy(r)
        orig_txt = str(rec_b["pages"][p2]["regions"][i2]["text"])
        digits = re.sub(r"\D+", "", ph)
        # Strip the phone substring cleanly
        cleaned = re.sub(re.escape(ph), "", orig_txt, flags=re.I).strip(" :,;-")
        if _norm_alnum(ph) in _norm_alnum(cleaned):
            cleaned = re.sub(
                r"(?:TEL|PH|PHONE|MOB|FAX)?[:.\s-]*\+?[0-9\s()/-]{7,}", "", orig_txt, flags=re.I
            ).strip(" :,;-")
        if _norm_alnum(ph) in _norm_alnum(cleaned) or digits in re.sub(r"\D+", "", cleaned):
            rec_b["pages"][p2]["regions"].pop(i2)
        else:
            rec_b["pages"][p2]["regions"][i2]["text"] = cleaned if cleaned else "EGYPT"
        rec_b = _sync_record(rec_b, f"cf_repeated_contacts_{axis_n}_B")
        pairs.append(
            {
                "axis": "repeated_party_contacts",
                "pair_id": f"repeated_contacts_{axis_n}",
                "source_id": r["documentId"],
                "meta": {"phone": ph},
                "rec_a": rec_a,
                "rec_b": rec_b,
            }
        )
        axis_n += 1

    # ------------------------------------------------------------------
    # AXIS 8: name_addr_boundary_reflow (A=separate regions vs B=single region whitespace-only)
    # ------------------------------------------------------------------
    axis_n = 0
    for r in pool:
        if axis_n >= max_per_axis:
            break
        pts = r["target"].get("parties") or {}
        found_role = None
        for role in ("consignee", "shipper", "deliveryAgent"):
            po = pts.get(role)
            if not isinstance(po, dict) or not po.get("name") or not po.get("addressLine"):
                continue
            nm = str(po["name"]).strip()
            ad = str(po["addressLine"]).strip()
            regs0 = r["pages"][0]["regions"]
            for idx in range(len(regs0) - 1):
                t1 = str(regs0[idx]["text"]).strip()
                t2 = str(regs0[idx + 1]["text"]).strip()
                if (
                    _norm_alnum(t1) == _norm_alnum(nm)
                    and len(t2) >= 8
                    and _norm_alnum(ad).startswith(_norm_alnum(t2)[:10])
                ):
                    found_role = (role, idx, nm, ad, t1, t2)
                    break
            if found_role:
                break
        if not found_role:
            continue
        role, idx, nm, ad, t1, t2 = found_role
        rec_a = _sync_record(r, f"cf_name_addr_reflow_{axis_n}_A")
        rec_b = copy.deepcopy(r)
        regs0 = rec_b["pages"][0]["regions"]
        merged = {
            "box": _union_box(regs0[idx]["box"], regs0[idx + 1]["box"]),
            "index": idx,
            "text": f"{t1} {t2}",
        }
        regs0[idx] = merged
        regs0.pop(idx + 1)
        rec_b = _sync_record(rec_b, f"cf_name_addr_reflow_{axis_n}_B")
        pairs.append(
            {
                "axis": "name_addr_boundary_reflow",
                "pair_id": f"name_addr_reflow_{axis_n}",
                "source_id": r["documentId"],
                "meta": {"role": role, "name": nm, "addr": ad},
                "rec_a": rec_a,
                "rec_b": rec_b,
            }
        )
        axis_n += 1

    # ------------------------------------------------------------------
    # AXIS 9: multi_seal_completeness (A=1 seal vs B=2 seals on same container)
    # ------------------------------------------------------------------
    axis_n = 0
    for r in pool:
        if axis_n >= max_per_axis:
            break
        ctrs = r["target"].get("containerInformation") or []
        if len(ctrs) != 1:
            continue
        seals = [
            s for s in (ctrs[0].get("seals") or []) if isinstance(s, dict) and s.get("sealNumber")
        ]
        if len(seals) != 1:
            continue
        s1 = str(seals[0]["sealNumber"])
        s_loc = _find_region(r, lambda s, _s1=s1: _norm_alnum(_s1) in _norm_alnum(s))
        if not s_loc:
            continue
        s2 = f"SH9048{10 + axis_n}"
        rec_a = _sync_record(r, f"cf_multi_seal_{axis_n}_A")
        rec_b = copy.deepcopy(r)
        p, i = s_loc
        rec_b["pages"][p]["regions"][i]["text"] = (
            f"{rec_b['pages'][p]['regions'][i]['text']} / SHIPPER SEAL: {s2}"
        )
        rec_b = _sync_record(rec_b, f"cf_multi_seal_{axis_n}_B")
        pairs.append(
            {
                "axis": "multi_seal_completeness",
                "pair_id": f"multi_seal_{axis_n}",
                "source_id": r["documentId"],
                "meta": {"cid": ctrs[0]["equipmentIdentifier"], "s1": s1, "s2": s2},
                "rec_a": rec_a,
                "rec_b": rec_b,
            }
        )
        axis_n += 1

    # ------------------------------------------------------------------
    # AXIS 10: addr_post_country_tail (A=ends with EGYPT vs B=EGYPT P.O. BOX 418, 21511)
    # ------------------------------------------------------------------
    axis_n = 0
    for r in pool:
        if axis_n >= max_per_axis:
            break
        cng = (r["target"].get("parties") or {}).get("consignee") or {}
        ad = str(cng.get("addressLine") or "").strip()
        if not ad or not ad.upper().endswith("EGYPT"):
            continue
        loc = _find_region(
            r,
            lambda s, _ad=ad: (
                s.strip().upper().endswith("EGYPT")
                and len(s.strip()) >= 8
                and _norm_alnum(s.strip()) in _norm_alnum(_ad)
            ),
        )
        if not loc or loc[0] != 0:
            continue
        tail_add = f"P.O. BOX 4{10 + axis_n}, 21511"
        rec_a = _sync_record(r, f"cf_addr_post_country_{axis_n}_A")
        rec_b = copy.deepcopy(r)
        p, i = loc
        rec_b["pages"][p]["regions"][i]["text"] = (
            f"{rec_b['pages'][p]['regions'][i]['text']} {tail_add}"
        )
        rec_b = _sync_record(rec_b, f"cf_addr_post_country_{axis_n}_B")
        pairs.append(
            {
                "axis": "addr_post_country_tail",
                "pair_id": f"addr_post_country_{axis_n}",
                "source_id": r["documentId"],
                "meta": {"tail_add": tail_add, "orig_addr": ad},
                "rec_a": rec_a,
                "rec_b": rec_b,
            }
        )
        axis_n += 1

    # ------------------------------------------------------------------
    # AXIS 11: negative_control_nuisance (Append unrelated detention/tariff boilerplate)
    # ------------------------------------------------------------------
    for axis_n, r in enumerate(pool[:max_per_axis]):
        rec_a = _sync_record(r, f"cf_negative_control_{axis_n}_A")
        rec_b = copy.deepcopy(r)
        regs0 = rec_b["pages"][0]["regions"]
        _insert_region_near(
            rec_b,
            0,
            max(0, len(regs0) - 2),
            "14 DAYS FREE TIME DETENTION AT DESTINATION. ALL TERMS AS PER CARRIER TARIFF.",
            dy_px=16.0,
        )
        rec_b = _sync_record(rec_b, f"cf_negative_control_{axis_n}_B")
        pairs.append(
            {
                "axis": "negative_control_nuisance",
                "pair_id": f"negative_control_{axis_n}",
                "source_id": r["documentId"],
                "meta": {},
                "rec_a": rec_a,
                "rec_b": rec_b,
            }
        )

    return pairs


def _parse_json(s: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def score_pair(pair: dict[str, Any], pred_a_txt: str, pred_b_txt: str) -> dict[str, Any]:
    axis = pair["axis"]
    meta = pair["meta"]
    pa = _parse_json(pred_a_txt)
    pb = _parse_json(pred_b_txt)
    if pa is None or pb is None:
        return {
            "both_parse": False,
            "a_ok": pa is not None,
            "b_ok": pb is not None,
            "pair_pass": False,
            "note": "json_fail",
        }

    if axis == "declared_qty_drop":
        ga, gb = (pa.get("goodsItemDetails") or [{}])[0], (pb.get("goodsItemDetails") or [{}])[0]
        qa = ((ga.get("numberAndTypeOfPackages") or [{}])[0]).get("packageQuantity")
        qb = ((gb.get("numberAndTypeOfPackages") or [{}])[0]).get("packageQuantity")
        sa = [s.get("packageQuantity") for s in (ga.get("splitGoodsPlacement") or [])]
        sb = [s.get("packageQuantity") for s in (gb.get("splitGoodsPlacement") or [])]
        a_ok = qa == meta["tot_q"] and sorted(x for x in sa if isinstance(x, int)) == sorted(
            meta["s_qtys"]
        )
        b_ok = qb is None and sorted(x for x in sb if isinstance(x, int)) == sorted(meta["s_qtys"])
        note = f"A(pkg={qa},sgp={sa}) B(pkg={qb},sgp={sb})"
        return {
            "both_parse": True,
            "a_ok": a_ok,
            "b_ok": b_ok,
            "pair_pass": a_ok and b_ok,
            "note": note,
        }

    if axis == "row_qty_exchange":
        sa = {
            s.get("equipmentIdentifier"): s.get("packageQuantity")
            for s in ((pa.get("goodsItemDetails") or [{}])[0].get("splitGoodsPlacement") or [])
        }
        sb = {
            s.get("equipmentIdentifier"): s.get("packageQuantity")
            for s in ((pb.get("goodsItemDetails") or [{}])[0].get("splitGoodsPlacement") or [])
        }
        c1, q1, c2, q2 = meta["c1"], meta["q1"], meta["c2"], meta["q2"]
        a_ok = sa.get(c1) == q1 and sa.get(c2) == q2
        b_ok = sb.get(c1) == q2 and sb.get(c2) == q1
        return {
            "both_parse": True,
            "a_ok": a_ok,
            "b_ok": b_ok,
            "pair_pass": a_ok and b_ok,
            "note": f"A=({sa.get(c1)},{sa.get(c2)}) B=({sb.get(c1)},{sb.get(c2)})",
        }

    if axis == "nested_pkg_level_swap":
        ga, gb = (pa.get("goodsItemDetails") or [{}])[0], (pb.get("goodsItemDetails") or [{}])[0]
        pqa = {p.get("packageQuantity") for p in (ga.get("numberAndTypeOfPackages") or [])}
        pqb = {p.get("packageQuantity") for p in (gb.get("numberAndTypeOfPackages") or [])}
        sa = [s.get("packageQuantity") for s in (ga.get("splitGoodsPlacement") or [])]
        sb = [s.get("packageQuantity") for s in (gb.get("splitGoodsPlacement") or [])]
        a_ok = {meta["outer_q"], meta["inner_q"]}.issubset(pqa) and sa == [meta["outer_q"]]
        b_ok = {meta["outer_q"], meta["inner_q"]}.issubset(pqb) and sb == [meta["inner_q"]]
        return {
            "both_parse": True,
            "a_ok": a_ok,
            "b_ok": b_ok,
            "pair_pass": a_ok and b_ok,
            "note": (
                f"A(pkgs={sorted(x for x in pqa if x)},sgp={sa}) "
                f"B(pkgs={sorted(x for x in pqb if x)},sgp={sb})"
            ),
        }

    if axis == "candidate_vs_distractor":
        ca = [c.get("equipmentIdentifier") for c in (pa.get("containerInformation") or [])]
        cb = [c.get("equipmentIdentifier") for c in (pb.get("containerInformation") or [])]
        sb = (pb.get("goodsItemDetails") or [{}])[0].get("splitGoodsPlacement") or []
        a_ok = meta["cid"] in ca
        b_ok = (len(cb) == 0) and (len(sb) == 0)
        return {
            "both_parse": True,
            "a_ok": a_ok,
            "b_ok": b_ok,
            "pair_pass": a_ok and b_ok,
            "note": f"A_ctrs={ca} B_ctrs={cb} B_sgp={len(sb)}",
        }

    if axis == "multi_id_spatial_separation":
        ida = {
            _norm_alnum(str(x.get("value") or ""))
            for x in (
                ((pa.get("parties") or {}).get("shipper") or {}).get("partyIdentifiers") or []
            )
        }
        idb = {
            _norm_alnum(str(x.get("value") or ""))
            for x in (
                ((pb.get("parties") or {}).get("shipper") or {}).get("partyIdentifiers") or []
            )
        }
        v1, v2 = _norm_alnum(meta["id1"]), _norm_alnum(meta["id2"])
        a_ok = v1 in ida and v2 in ida
        b_ok = v1 in idb and v2 in idb
        return {
            "both_parse": True,
            "a_ok": a_ok,
            "b_ok": b_ok,
            "pair_pass": a_ok and b_ok,
            "note": f"A_ids={sorted(ida)} B_ids={sorted(idb)}",
        }

    if axis == "bank_notify_ownership":
        imp = _norm_alnum(meta["imp_id"])

        def _has_id(obj: Any) -> bool:
            return isinstance(obj, dict) and any(
                _norm_alnum(str(x.get("value") or "")) == imp
                for x in (obj.get("partyIdentifiers") or [])
            )

        ca = _has_id((pa.get("parties") or {}).get("consignee"))
        na = _has_id(((pa.get("parties") or {}).get("notifyParties") or [None])[0])
        cb = _has_id((pb.get("parties") or {}).get("consignee"))
        nb = _has_id(((pb.get("parties") or {}).get("notifyParties") or [None])[0])
        a_ok = ca and not na
        b_ok = nb and not cb
        return {
            "both_parse": True,
            "a_ok": a_ok,
            "b_ok": b_ok,
            "pair_pass": a_ok and b_ok,
            "note": f"A(cng={ca},ntf={na}) B(cng={cb},ntf={nb})",
        }

    if axis == "repeated_party_contacts":
        ph = _norm_alnum(meta["phone"])

        def _has_ph(obj: Any) -> bool:
            if not isinstance(obj, dict):
                return False
            phs = (obj.get("contactDetails") or {}).get("phoneNumbers") or []
            return any(_norm_alnum(str(x)) == ph for x in phs)

        ca = _has_ph((pa.get("parties") or {}).get("consignee"))
        na = _has_ph(((pa.get("parties") or {}).get("notifyParties") or [None])[0])
        cb = _has_ph((pb.get("parties") or {}).get("consignee"))
        nb = _has_ph(((pb.get("parties") or {}).get("notifyParties") or [None])[0])
        a_ok = ca and na
        b_ok = cb and not nb
        return {
            "both_parse": True,
            "a_ok": a_ok,
            "b_ok": b_ok,
            "pair_pass": a_ok and b_ok,
            "note": f"A(cng={ca},ntf={na}) B(cng={cb},ntf={nb})",
        }

    if axis == "name_addr_boundary_reflow":
        role = meta["role"]
        oa = (pa.get("parties") or {}).get(role) or {}
        ob = (pb.get("parties") or {}).get(role) or {}
        na, aa = (
            _norm_alnum(str(oa.get("name") or "")),
            _norm_alnum(str(oa.get("addressLine") or "")),
        )
        nb, ab = (
            _norm_alnum(str(ob.get("name") or "")),
            _norm_alnum(str(ob.get("addressLine") or "")),
        )
        gn, ga = _norm_alnum(meta["name"]), _norm_alnum(meta["addr"])
        a_ok = na == gn and aa == ga
        b_ok = nb == gn and ab == ga
        same_split = na == nb and aa == ab
        return {
            "both_parse": True,
            "a_ok": a_ok,
            "b_ok": b_ok,
            "pair_pass": same_split and b_ok,
            "note": (
                f"same_split={same_split} "
                f"B_nm={str(ob.get('name'))[:35]!r} B_ad={str(ob.get('addressLine'))[:35]!r}"
            ),
        }

    if axis == "multi_seal_completeness":

        def _seals(p: dict[str, Any]) -> set[str]:
            for c in p.get("containerInformation") or []:
                if c.get("equipmentIdentifier") == meta["cid"]:
                    return {
                        _norm_alnum(str(s.get("sealNumber") or ""))
                        for s in (c.get("seals") or [])
                        if s.get("sealNumber")
                    }
            return set()

        sa, sb = _seals(pa), _seals(pb)
        s1, s2 = _norm_alnum(meta["s1"]), _norm_alnum(meta["s2"])
        a_ok = s1 in sa
        b_ok = s1 in sb and s2 in sb
        return {
            "both_parse": True,
            "a_ok": a_ok,
            "b_ok": b_ok,
            "pair_pass": a_ok and b_ok,
            "note": f"A={sorted(sa)} B={sorted(sb)}",
        }

    if axis == "addr_post_country_tail":
        aa = str(((pa.get("parties") or {}).get("consignee") or {}).get("addressLine") or "")
        ab = str(((pb.get("parties") or {}).get("consignee") or {}).get("addressLine") or "")
        a_ok = "EGYPT" in aa.upper()
        b_ok = _norm_alnum(meta["tail_add"]) in _norm_alnum(ab)
        return {
            "both_parse": True,
            "a_ok": a_ok,
            "b_ok": b_ok,
            "pair_pass": a_ok and b_ok,
            "note": f"B_tail={ab[-45:]!r}",
        }

    if axis == "negative_control_nuisance":
        identical = json.dumps(pa, sort_keys=True).lower() == json.dumps(pb, sort_keys=True).lower()
        return {
            "both_parse": True,
            "a_ok": True,
            "b_ok": identical,
            "pair_pass": identical,
            "note": "identical" if identical else "CHANGED",
        }

    return {
        "both_parse": True,
        "a_ok": False,
        "b_ok": False,
        "pair_pass": False,
        "note": "unknown_axis",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="11-axis paired-evidence counterfactual probe.")
    ap.add_argument("--build-only", action="store_true", help="Build & validate pairs on CPU only")
    ap.add_argument("--ckpt", type=pathlib.Path, default=None, help="Checkpoint dir for GPU eval")
    ap.add_argument(
        "--config",
        type=pathlib.Path,
        default=ROOT / "configs/training/experiments/r37_v2_prescale_gate_1500_fg0_local.yaml",
    )
    ap.add_argument("--max-per-axis", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    real_rows = _load_jsonl(VAL60_PATH) + _load_jsonl(EXT89_PATH)
    pairs = build_counterfactual_pairs(real_rows, max_per_axis=args.max_per_axis)

    by_axis: dict[str, int] = {}
    for p in pairs:
        by_axis[p["axis"]] = by_axis.get(p["axis"], 0) + 1
    print(
        f"Built {len(pairs)} counterfactual pairs ({len(pairs) * 2} total docs) "
        f"across {len(by_axis)} axes:"
    )
    for ax, cnt in by_axis.items():
        print(f"  {ax:30s}: {cnt} pairs")

    if args.build_only:
        return
    if args.ckpt is None:
        raise SystemExit("--ckpt is required unless --build-only is set")

    # Lazy GPU imports so --build-only runs cleanly on CPU
    import yaml
    from transformers import AutoTokenizer, DataCollatorForSeq2Seq

    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(
        0,
        "/mnt/c/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch",
    )
    from benchmark_v25_500_gpu import build_examples, greedy_decode
    from eval_r37_v2_gate import BASE_MODEL, BASE_REV, DEVICE, load_ckpt

    from document_ocr.training.collator import MetadataStrippingCollator
    from document_ocr.training.config import PromptConfig
    from document_ocr.training.constrained_decoding import ConstrainedJsonDecoderFactory
    from document_ocr.training.prompting import load_prompt
    from document_ocr.training.spatial_config import SpatialEmbeddingConfig
    from document_ocr.training.tasks import get_training_task

    t0 = time.perf_counter()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sp_cfg = SpatialEmbeddingConfig.model_validate(cfg["model"]["spatial_embeddings"])
    task_name = cfg["task"]["name"] if isinstance(cfg.get("task"), dict) else str(cfg["task"])
    task = get_training_task(task_name)
    prompt_tpl = load_prompt(ROOT, PromptConfig.model_validate(cfg["prompt"]), task)
    p_prefix, p_suffix = prompt_tpl.text.split(prompt_tpl.placeholder, 1)

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL, revision=BASE_REV, local_files_only=True, use_fast=True
    )
    collator = MetadataStrippingCollator(
        base_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer, model=None, pad_to_multiple_of=8, label_pad_token_id=-100
        )
    )
    model = load_ckpt(args.ckpt, sp_cfg)
    llg_factory = ConstrainedJsonDecoderFactory(tokenizer=tokenizer, task=task)

    flat_recs: list[dict[str, Any]] = []
    for p in pairs:
        flat_recs.append(p["rec_a"])
        flat_recs.append(p["rec_b"])

    exs, _ = build_examples(
        flat_recs,
        tokenizer=tokenizer,
        spatial_cfg=sp_cfg,
        task=task,
        p_prefix=p_prefix,
        p_suffix=p_suffix,
        max_page_tokens=6140,
        with_tok_labels=False,
    )
    preds = greedy_decode(
        model,
        tokenizer,
        collator,
        exs,
        device=DEVICE,
        batch_size=args.batch_size,
        max_new_tokens=2400,
        constrained_factory=llg_factory,
    )
    elapsed = time.perf_counter() - t0

    results_by_axis: dict[str, list[dict[str, Any]]] = {}
    for idx, p in enumerate(pairs):
        pa_txt = preds[2 * idx]
        pb_txt = preds[2 * idx + 1]
        sc = score_pair(p, pa_txt, pb_txt)
        sc["pair_id"] = p["pair_id"]
        sc["source_id"] = p["source_id"]
        results_by_axis.setdefault(p["axis"], []).append(sc)

    summary: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "n_pairs": len(pairs),
        "elapsed_seconds": round(elapsed, 2),
        "axes": {},
    }
    print(f"\n=== 11-AXIS COUNTERFACTUAL SENSITIVITY REPORT ({elapsed:.1f}s) ===")
    print(
        f"{'Axis':30s} | {'Pairs':>5s} | {'Parse':>5s} | "
        f"{'A_ok':>5s} | {'B_ok':>5s} | {'BOTH_PASS':>9s}"
    )
    for ax, rows in results_by_axis.items():
        n = len(rows)
        n_parse = sum(1 for x in rows if x["both_parse"])
        n_a = sum(1 for x in rows if x["a_ok"])
        n_b = sum(1 for x in rows if x["b_ok"])
        n_pass = sum(1 for x in rows if x["pair_pass"])
        summary["axes"][ax] = {
            "n_pairs": n,
            "both_parse": n_parse,
            "a_ok": n_a,
            "b_ok": n_b,
            "pair_pass": n_pass,
            "pair_pass_rate": round(n_pass / max(1, n), 4),
            "details": rows,
        }
        pct = 100 * n_pass / max(1, n)
        print(
            f"{ax:30s} | {n:5d} | {n_parse:5d} | {n_a:5d} | {n_b:5d} | "
            f"{n_pass:4d}/{n:<4d} ({pct:4.1f}%)"
        )
        for x in rows[:2]:
            print(f"    ex {x['pair_id']}: pass={x['pair_pass']} | {x['note']}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
