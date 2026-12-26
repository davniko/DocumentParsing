"""Visible cover controls: positive witnesses, counterexamples and scope gates."""

from copy import deepcopy
from types import SimpleNamespace

import cv2
import pytest
from test_r38_allocation_controls import _case
from test_r38_allocation_rotation import _sample

from scripts.r38_refine import visible_identity as vi
from scripts.r38_supervision.store import encode, sha


def _synthetic(tmp_path, monkeypatch, *, title=None, erased=False, master=False):
    """Nested PDF object, genuine raster knockout. Scope is tested separately."""
    text = title or "SIGNED FOR THE CARRIER MAERSK A/S"
    stream = f"BT /F1 6 Tf 1 0 0 1 8 55 Tm ({text}) Tj ET"
    if master:
        extra = ["CARRIER: MAERSK A/S", "BILL OF LADING", "DRAFT"]
        for line, y in zip(extra, (72, 90, 106), strict=True):
            stream += f" BT /F1 6 Tf 1 0 0 1 8 {y} Tm ({line}) Tj ET"
    if erased:
        stream += " 1 1 1 rg 0 0 180 120 re f"
    args, kw = _sample(tmp_path, stream.encode("ascii"))
    kw["selected"]["raster_path"] = tmp_path / "raster.png"
    assert cv2.imwrite(str(kw["selected"]["raster_path"]), kw["image"])
    p, m, o, row, d, _pf, _r, page = args
    kw["vector"].update(width_raw=400, height_raw=500)

    p["primitive_sha256"] = sha(encode(kw["vector"]))
    line = page["ocr_lines"][0]
    line["text"] = text
    line["box_deskewed"] = line["box_raw"]
    row["attribute_call_id"] = None
    identity = dict(
        carrier_tier=None if title else "large_carrier", doc_type="SWB" if title else None
    )
    cc = dict.fromkeys(identity)
    d.update(conditioning={"values": cc.copy()})
    o["local"].update(controls={"controls": cc.copy()}, principal=cc.copy())
    o["local"]["owners"]["spans"] = []
    claims = dict(carrier_tier=[0, 1], doc_type=[0], transport=[], negotiability=[0])
    p.update(
        identity,
        page_index=0,
        regions=[],
        negotiability="non_negotiable",
        transport="ocean",
        masks=dict(controls=dict.fromkeys(claims, "proposed")),
        reader_evidence={h: dict(line_ids=ids, observation="visible") for h, ids in claims.items()},
    )
    m["semantic"]["spans"] = []
    m["typography"]["lines"] = []
    rows = {}
    unsafe = set()

    def atom(i, start, end, kind, role):
        src = dict(kind="entry" if kind == "entry" else "fixed", mask="proposed", region_id=role)
        dest = dict(kind=kind, region_id=role)
        idx = len(m["semantic"]["spans"])
        m["semantic"]["spans"].append(
            dict(
                native_idx=i,
                start=start,
                end=end,
                first=src,
                second=dest,
                placement_status="matched_proposal",
                status="candidate",
                ownership_status="candidate",
                reasons=["different_boundaries"]
                if start or end < len(page["ocr_lines"][i]["text"])
                else [],
                proof_indices=[],
            )
        )
        o["local"]["owners"]["spans"].append(
            dict(
                dest,
                native_idx=i,
                semantic_index=idx,
                start=start,
                end=end,
                layout_supported=True,
                reasons=[],
                proof_indices=[],
            )
        )

    def region(role, kind, natives, entries=()):
        rid = f"R{len(p['regions']) + 1:02d}"
        shape = dict(semantic_role=role, region_kind=kind, orientation="horizontal")
        rows[rid] = dict(values=shape.copy())
        ids = [*natives, *entries]
        p["regions"].append(
            dict(
                id=rid,
                **shape,
                static_line_ids=list(natives),
                clerk_line_ids=list(entries),
                mixed_line_ids=[],
                unresolved_line_ids=[],
                ownership_confidence_mask=dict.fromkeys(map(str, ids), "proposed"),
            )
        )
        for i in ids:
            end = len(page["ocr_lines"][i]["text"])
            if role == "signature":
                atom(i, 0, 22, "fixed", rid)
                atom(i, 23, end, "issuer", rid)
            elif role == "carrier_header_info":
                atom(i, 0, 8, "fixed", rid)
                atom(i, 9, end, "issuer", rid)
            else:
                atom(
                    i,
                    0,
                    end,
                    "issuer" if role == "brand_logo" else "entry" if i in entries else "fixed",
                    rid,
                )
            m["typography"]["lines"].append(
                dict(
                    native_idx=i,
                    id=rid,
                    pdf_status="exact_sequence",
                    axis_status="pdf_direction",
                    pdf_direction="horizontal",
                    runs=[dict(span=[0, end])],
                    pieces=[dict(kind="fixed", pdf_box_status="observed", span=[0, end])],
                )
            )

    def add(text):
        i = len(page["ocr_lines"])
        a = 15 + 20 * i
        page["ocr_lines"].append(
            dict(
                text=text,
                native_idx=i,
                box_raw=[15, a, 99, a + 10],
                box_deskewed=[15, a, 99, a + 10],
                polygon_raw=[[15, a], [99, a], [99, a + 10], [15, a + 10]],
            )
        )
        return i

    if master:
        for label, obj in zip(
            extra, [v for v in kw["vector"]["objects"] if v["kind"] == "text"][1:], strict=True
        ):
            idx = add(label)
            xs, ys = zip(*obj["quad_raster"], strict=True)
            a, b = int(min(xs)) - 3, int(min(ys)) - 3
            u, v = int(max(xs)) + 3, int(max(ys)) + 3
            page["ocr_lines"][idx].update(
                box_raw=[a, b, u, v],
                box_deskewed=[a, b, u, v],
                polygon_raw=[[a, b], [u, b], [u, v], [a, v]],
            )
        p["doc_type"] = "MBL"
        claims["doc_type"][:] = [0, 2]
        region("signature", "execution_box", [0])
        region("carrier_header_info", "brand_header", [1])
        region("document_title", "brand_header", [2], [3])
        m["semantic"]["spans"][-1]["second"]["kind"] = "status"
        o["local"]["owners"]["spans"][-1]["kind"] = "status"
        row["attribute_call_id"] = 2
        review = dict(
            call_id=2,
            training_approved=False,
            errors=[],
            binding=dict(sha256=row["sha256"], page_index=0, proposal_sha256=p["proposal_sha256"]),
            decisions=dict(
                doc_type="MBL",
                doc_basis="bill_and_ocean_issuer",
                doc_ids=[2, 0],
                carrier_tier="large_carrier",
                carrier_basis="line_and_scale",
                carrier_ids=[0, 1],
                has_freight_table=None,
                tables={
                    k: dict(present=None, groups=None) for k in vi.attribute_targets.masks.TABLES
                },
                regions=[
                    dict(id="R01", basis="mixed", line_ids=[0]),
                    dict(id="R02", basis="issuer", line_ids=[1]),
                    dict(id="R03", basis="mixed", line_ids=[2, 3]),
                ],
                missing=[],
            ),
        )
        args = (*args[:6], review, page)
        monkeypatch.setattr(
            vi.attribute_identity,
            "_bound",
            lambda page, p, d: ({}, {r["id"]: r for r in d["regions"]}),
        )
    elif title:
        region("document_title", "brand_header", [0])
        for role, caption in [
            ("port_loading", "PORT OF LOADING"),
            ("port_discharge", "PORT OF DISCHARGE"),
            ("vessel_only", "VESSEL"),
        ]:
            i = add(caption)
            claims["transport"].append(i)
            region(role, "route_box", [i], [add("Value")])
    else:
        region("signature", "execution_box", [0])
        region("brand_logo", "brand_header", [add("MAERSK")])
    clean = set(range(len(page["ocr_lines"])))
    monkeypatch.setattr(vi.reader_identity, "_bound", lambda *a: (rows, unsafe, clean))
    options = dict(merged=d, controls={}, selected=kw["selected"], vector=lambda: kw["vector"])

    def invoke(override=None):
        return vi.analyze(*args, **(options | (override or {})))

    return SimpleNamespace(
        p=p,
        m=m,
        o=o,
        row=row,
        page=page,
        rows=rows,
        unsafe=unsafe,
        clean=clean,
        args=args,
        options=options,
        invoke=invoke,
        add=add,
        point=kw,
    )


def test_pdf_execution_whole_split_witness_without_promoting_span_labels(tmp_path, monkeypatch):
    x = _synthetic(tmp_path, monkeypatch)
    before = deepcopy(x.args)
    out = x.invoke()
    assert vi in vi.modules()
    assert out == x.invoke() and x.args == before
    assert list(out) == ["carrier_tier"]
    grant = out["carrier_tier"]
    assert grant["value"] == "large_carrier" and grant["source"] == "visible_declaration"
    assert grant["evidence"]["lines"][0]["changed_pixels"] > 0
    assert grant["evidence"]["other_line"] == 1
    assert b"MAERSK" not in encode(out)


@pytest.mark.parametrize(
    "event",
    [
        "unsupported",
        "disputed",
        "entry",
        "unresolved",
        "foreign",
        "unknown",
        "masked",
        "evidence",
        "overlap",
        "gap",
        "ordinal",
        "prior",
        "not_live",
        "contradiction",
        "cited",
        "house",
        "competing_sign",
        "forwarder",
        "other_carrier",
        "other_name",
        "issuer_alone",
        "signature_only",
        "not_fixed",
        "displaced",
        "wrong_pdf",
        "occluded",
        "forged_ocr",
        "bad_principal",
        "signature_title",
        "other_placement",
        "proof_conflict",
    ],
)
def test_no_entry_competing_issuer_repeated_or_invisible_claim(tmp_path, monkeypatch, event):
    x = _synthetic(tmp_path, monkeypatch, erased=event == "occluded")
    span = x.m["semantic"]["spans"][1]
    atom = x.o["local"]["owners"]["spans"][1]
    if event == "unsupported":
        atom["layout_supported"] = False
    if event == "disputed":
        span["ownership_status"] = "disputed"
    if event == "entry":
        atom["kind"] = span["second"]["kind"] = "entry"
    if event == "unresolved":
        span["reasons"] = ["unresolved"]
    if event == "foreign":
        span["second"]["region_id"] = "R02"
    if event == "unknown":
        span["second"] = None
    if event == "masked":
        span["first"]["mask"] = "unresolved"
    if event == "evidence":
        atom["proof_indices"] = [0]
    if event == "overlap":
        span["start"] = atom["start"] = 21
    if event == "gap":
        span["start"] = atom["start"] = 24
    if event == "ordinal":
        atom["semantic_index"] = 0
    if event == "prior":
        x.options["controls"]["carrier_tier"] = dict(value="large_carrier")
    if event == "not_live":
        x.unsafe.add("R01")
    if event == "contradiction":
        x.o["local"]["principal"]["carrier_tier"] = "nvocc_forwarder"
    if event == "cited":
        x.p["masks"]["controls"]["carrier_tier"] = "unknown"
    if event == "house":
        x.p["doc_type"] = "HBL"
    if event == "competing_sign":
        x.add("SIGNED FOR THE CARRIER OTHER")
    if event == "forwarder":
        x.add("FREIGHT FORWARDER")
    if event == "other_carrier":
        x.add("CARRIER: OTHER")
    if event == "other_name":
        x.page["ocr_lines"][1]["text"] = "GENERIC"
    if event == "issuer_alone":
        x.p["reader_evidence"]["carrier_tier"]["line_ids"] = [1]
    if event == "signature_only":
        x.p["reader_evidence"]["carrier_tier"]["line_ids"] = [0]
    if event == "not_fixed":
        x.m["typography"]["lines"][0]["pieces"][0]["kind"] = "entered"
    if event == "displaced":
        x.page["ocr_lines"][0]["box_raw"] = [2, 2, 43, 14]
    if event == "wrong_pdf":
        x.m["typography"]["lines"][0]["pdf_status"] = "text_disagrees"
    if event == "forged_ocr":
        x.page["ocr_lines"][0]["text"] = "Signed for the Carrier Maersk A/S"
    if event == "bad_principal":
        x.page["ocr_lines"][0]["text"] = "SIGNED FOR THE CARRIER COMPANY A/S"
    if event == "signature_title":
        x.p["regions"][0]["semantic_role"] = "document_title"
    if event == "other_placement":
        span["placement_status"] = "disputed"
    if event == "proof_conflict":
        x.p["diagnostics"]["conflicting_native_ids"] = [0]
    assert x.invoke() == {}


@pytest.mark.parametrize(
    "title,expected",
    [
        ("NON-NEGOTIABLE WAYBILL", "SWB"),
        ("SEA WAYBILL", "SWB"),
        ("COMBINED TRANSPORT BILL OF LADING", "MTD"),
        ("MULTIMODAL BILL OF LADING", "MTD"),
        ("WAYBILL", None),
        ("BILL OF LADING", None),
        ("ORIGINAL", None),
        ("OCEAN OR COMBINED TRANSPORT BILL OF LADING", None),
    ],
)
def test_literal_title_only(tmp_path, monkeypatch, title, expected):
    x = _synthetic(tmp_path, monkeypatch, title=title)
    if expected == "MTD":
        x.p["doc_type"] = expected
    out = x.invoke()
    assert {k: v["value"] for k, v in out.items()} == ({"doc_type": expected} if expected else {})


@pytest.mark.parametrize(
    "event",
    [
        "unknown_entry",
        "occluded",
        "other_title",
        "competing",
        "not_cited",
        "ambiguous",
        "missing_port",
        "missing_vessel",
        "extra_title",
        "negotiable",
        "no_route",
        "actor",
    ],
)
def test_mode_option_or_bare_waybill_does_not_authorize_swb(tmp_path, monkeypatch, event):
    x = _synthetic(
        tmp_path, monkeypatch, title="NON-NEGOTIABLE WAYBILL", erased=event == "occluded"
    )
    if event == "unknown_entry":
        x.m["semantic"]["spans"][2]["second"]["kind"] = "fixed"
    if event == "other_title":
        x.add("TO BE USED ALSO AS PORT TO PORT B/L")
    if event == "competing":
        x.add("MULTIMODAL BILL OF LADING")
    if event == "not_cited":
        x.p["reader_evidence"]["doc_type"]["line_ids"] = [1]
    if event == "ambiguous":
        x.p["regions"][0]["unresolved_line_ids"] = [2]
    if event == "missing_port":
        x.p["regions"][2]["clerk_line_ids"] = []
    if event == "missing_vessel":
        x.p["regions"][3]["semantic_role"] = "other"
    if event == "extra_title":
        x.p["regions"][1]["semantic_role"] = "document_title"
    if event == "negotiable":
        x.p["negotiability"] = "negotiable"
    if event == "no_route":
        x.p["reader_evidence"]["transport"]["line_ids"] = []
    if event == "actor":
        x.unsafe.add("R03")
    assert x.invoke() == {}


def test_no_asset_load_for_ineligible_scope_and_bindings_checked(tmp_path, monkeypatch):
    x = _synthetic(tmp_path, monkeypatch)
    opt = dict(x.options, vector=lambda: pytest.fail("Unexpected asset acquisition"))
    for issue in ("page_objections", "localized_objections"):
        assert vi.analyze(*x.args[:5], dict(cells={issue: ["hold"]}), *x.args[6:], **opt) == {}
    assert x.invoke(dict(opt, controls=dict(carrier_tier=dict(value="large_carrier")))) == {}
    x.row["attribute_call_id"] = 1
    with pytest.raises(ValueError, match="Detached attribute"):
        x.invoke()
    x.row["attribute_call_id"] = None
    x.p["primitive_sha256"] = "different"
    with pytest.raises(ValueError, match="Changed declaration"):
        x.invoke()
    args = _case()
    args[1]["typography"]["pdf_source"] = "scan"
    assert vi.analyze(*args, **opt) == {}


def test_matching_visible_header_and_signed_principal_need_consistent_citations():
    words = {0: "SIGNED FOR THE CARRIER MAERSK A/S", 1: "CARRIER: MAERSK A/S"}

    def cell(role, i, box, bases):
        assert (role, box) == [
            ("signature", "execution_box"),
            ("carrier_header_info", "brand_header"),
        ][i]
        return dict(id=f"R{i + 1:02d}")

    def check(texts, citation, attr, failed=()):
        def witness(r, i, kinds, printed):
            return printed and "issuer" in kinds and i not in failed

        return vi._issuer(
            texts, citation, cell, witness, dict(carrier_tier="large_carrier", carrier_ids=attr)
        )

    ids, evidence = check(words, {1}, [1])
    assert (
        ids == [0]
        and evidence["other_line"] == 1
        and evidence["corroboration"] == "declared_principal"
    )
    assert check(words, {1}, [0]) is None
    assert check(words, {0}, [0]) is None
    assert check(words, {1}, [1], {1}) is None
    assert check(words | {1: "CARRIER: CMA CGM S.A."}, {1}, [1]) is None
    assert check(words | {2: words[1]}, {1}, [1]) is None


def test_other_control_and_higher_review_are_vetoes(tmp_path, monkeypatch):
    x = _synthetic(tmp_path, monkeypatch)
    assert x.invoke({"controls": {"doc_type": dict(value="HBL")}}) == {}
    monkeypatch.setattr(
        vi.attribute_targets,
        "decide",
        lambda *args: (
            dict(missing=[], carrier_tier="nvocc_forwarder", doc_type=None),
            set(),
            set(),
        ),
    )
    assert x.invoke() == {}


def test_master_joint_claim_needs_two_knockouts_and_registered_header(tmp_path, monkeypatch):
    x = _synthetic(tmp_path, monkeypatch, master=True)
    before = deepcopy(x.args)
    out = x.invoke()
    assert x.args == before
    assert set(out) == {"doc_type", "carrier_tier"}
    w = out["doc_type"]
    ev = w["evidence"]
    assert (w["value"], w["reason"]) == ("MBL", "visible_bill_and_ocean_issuer")
    assert ev["paired_doc_ids"] == [2, 0]
    assert ev["paired_tier_ids"] == [1]
    assert ev["status_ids"] == [3]
    assert [(e["native_idx"], e["changed_pixels"] > 0) for e in ev["lines"]] == [
        (2, True),
        (0, True),
    ]
    assert b"MAERSK" not in encode(out)
    assert x.invoke({"controls": {"carrier_tier": dict(value="large_carrier")}}) == {"doc_type": w}
    x.args[4]["conditioning"]["values"]["carrier_tier"] = "large_carrier"
    assert x.invoke() == {"doc_type": w}
    x.args[4]["conditioning"]["values"]["doc_type"] = "MBL"
    assert not x.invoke()


@pytest.mark.parametrize(
    "event",
    [
        "missing",
        "extra",
        "unknown_inventory",
        "none",
        "label",
        "tier",
        "basis",
        "carrier_basis",
        "doc_primary",
        "doc_review",
        "tier_primary",
        "tier_review",
        "prior",
        "prior_tier",
        "inactive_title",
        "inactive_header",
        "inactive_signature",
        "blank",
        "conflict",
        "unknown_status",
        "status_fixed",
        "status_disputed",
        "title_entry",
        "double_status",
        "other_title",
        "other_mode",
        "house",
        "logo",
        "foreign_header",
        "wrong_tier",
        "title_hidden",
        "signature_hidden",
        "title_occupied",
        "wrong_signature",
        "ambiguous_header",
        "signature_scope",
        "missing_mark",
        "erasure",
        "wrong_brand",
        "scope",
        "other_page",
        "held",
        "limited",
        "approval",
        "unreadable",
        "missing_parent",
        "missing_data",
        "forwarder",
        "combined",
        "house_ref",
    ],
)
def test_master_excludes_weak_sources_or_any_control_dispute(tmp_path, monkeypatch, event):
    x = _synthetic(tmp_path, monkeypatch, master=True)
    p, m, o, row, t, pf, r, page = x.args
    opt = dict(x.options)
    d = r["decisions"]
    ls = page["ocr_lines"]
    if event == "missing":
        d["missing"] = [{}]
    if event == "extra":
        d["regions"][1]["basis"] = "extra"
    if event == "unknown_inventory":
        d["missing"] = None
    if event == "none":
        r = row["attribute_call_id"] = None
    if event == "label":
        d["doc_type"] = "HBL"
    if event == "tier":
        d["carrier_tier"] = None
    if event == "basis":
        d["doc_basis"] = "master_title"
    if event == "carrier_basis":
        d["carrier_basis"] = "issuer_forwarder"
    if event == "doc_primary":
        p["reader_evidence"]["doc_type"]["line_ids"] = [1, 2]
    if event == "doc_review":
        d["doc_ids"] = [1, 2]
    if event == "tier_primary":
        p["masks"]["controls"]["carrier_tier"] = "unknown"
    if event == "tier_review":
        d["carrier_ids"] = [0, 3]
    if event == "prior":
        opt["controls"] = {"doc_type": dict(value="MBL")}
    if event == "prior_tier":
        opt["controls"] = {"carrier_tier": dict(value="nvocc_forwarder")}
    if event.startswith("inactive_"):
        x.unsafe.add(
            {"inactive_signature": "R01", "inactive_header": "R02", "inactive_title": "R03"}[event]
        )
    if event == "blank":
        x.rows["R03"]["values"]["semantic_role"] = None
    if event == "conflict":
        p["diagnostics"]["conflicting_native_ids"] = [2]
    if event == "unknown_status":
        ls[3]["text"] = "WAYBILL"
    if event == "status_fixed":
        d["regions"][2]["basis"] = "fixed"
    if event == "status_disputed":
        x.clean.remove(3)
    if event == "title_entry":
        m["semantic"]["spans"][-2]["second"]["kind"] = "entry"
    if event == "double_status":
        p["regions"][2]["clerk_line_ids"].append(3)
    if event == "other_title":
        x.add("MULTIMODAL BILL OF LADING")
    if event == "other_mode":
        x.add("FOR COMBINED TRANSPORT")
    if event == "house":
        x.add("HOUSE BILL OF LADING")
    if event == "logo":
        p["regions"][1]["semantic_role"] = "brand_logo"
        ls[1]["text"] = "MAERSK"
    if event == "foreign_header":
        ls[1]["text"] = "CARRIER: HAPAG-LLOYD AG"
    if event == "wrong_tier":
        p["carrier_tier"] = "nvocc_forwarder"
    if event == "title_hidden":
        ls[2]["text"] = "Bill of Lading"
    if event == "signature_hidden":
        ls[0]["text"] = "Signed for the carrier Maersk A/S"
    if event == "title_occupied":
        ls[3]["box_raw"] = ls[2]["box_raw"]
    if event == "wrong_signature":
        ls[0]["text"] = "FORWARDING AGENT"
    if event == "ambiguous_header":
        p["regions"].append(
            dict(id="R04", semantic_role="carrier_header_info", ownership_confidence_mask={})
        )
        d["regions"].append(dict(id="R04", basis="mixed", line_ids=[]))
    if event == "signature_scope":
        d["regions"][0]["basis"] = "dynamic"
    if event == "missing_mark":
        d["regions"][2]["line_ids"] = [2]
    if event == "erasure":
        pf = dict(cells={"localized_objections": ["hold"]})
    if event == "wrong_brand":
        x.add("CARRIER: OTHER")
    if event == "scope":
        pf = dict(cells={}, maritime={})
    if event == "other_page":
        p["page_index"] = 1
    if event == "held":
        pf = dict(cells={"page_objections": ["hold"]})
    if event == "limited":
        pf = dict(cells={}, function={})
    if event == "approval":
        row["attribute_call_id"] = 3
        with pytest.raises(ValueError, match="Detached"):
            x.invoke()
        return
    if event == "unreadable":
        r.update(errors=["format"], decisions=None)
    if event == "missing_parent":
        opt["merged"] = None
    if event == "missing_data":
        t = None
    if event == "forwarder":
        x.add("ACTING AS A FREIGHT FORWARDER")
    if event == "combined":
        x.add("FOR MARITIME OR COMBINED TRANSPORT")
    if event == "house_ref":
        x.add("HOUSE BILL OF LADING NO.")
    out = vi.analyze(p, m, o, row, t, pf, r, page, **opt)
    assert "doc_type" not in out
