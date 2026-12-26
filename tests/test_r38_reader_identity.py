"""Synthetic identity challenges. No source text or path is used."""

import json
from copy import deepcopy

import pytest
from test_r38_allocation_controls import _case
from test_r38_attribute_identity import _fixture

from scripts.r38_refine import reader_identity as ri


def _positive(*, forwarder=False, title="BILL OF LADING", stamp=False, mode=None):
    if mode is None:
        mode = ("MTD", "multimodal_title") if forwarder else ("MBL", "bill_and_ocean_issuer")
    p, m, o, d, page = _fixture(title, *mode)
    lines = {r["native_idx"]: r for r in page["ocr_lines"]}
    d.update(carrier_ids=[0, 2], carrier_basis="line_and_scale", carrier_tier="large_carrier")
    cells = {r["id"]: r for r in d["regions"]}
    if mode[1] == "bill_and_ocean_issuer":
        d["doc_ids"] = [1, 0]
    if forwarder:
        lines[0]["text"] = "SAMPLE LOGISTICS"
        lines[2]["text"] = "FREIGHT FORWARDER"
        d.update(carrier_basis="issuer_forwarder", carrier_tier="nvocc_forwarder")
        p["regions"][0]["static_line_ids"] = [0, 2]
        cells["R01"]["line_ids"] = [0, 2]
    elif stamp:
        lines[2]["text"] = "ORIGINAL"
        p["regions"][1]["clerk_line_ids"] = [2]
        cells["R02"].update(line_ids=[1, 2], basis="mixed")
    p["carrier_tier"] = d["carrier_tier"]
    p["reader_evidence"].update(
        carrier_tier=dict(observation="Issuer", line_ids=[0, 2]),
        doc_type=dict(observation="Title", line_ids=d["doc_ids"].copy()),
    )
    for v in (o["local"]["controls"]["controls"], o["local"]["principal"]):
        v.update(doc_type=None, carrier_tier=None)
    rows = {}
    for c in p["regions"]:
        c.update(orientation="horizontal", region_kind="brand_header")
        rid = c["id"]
        rows[rid] = dict(values=dict(c))
        for i in c["static_line_ids"] + c["clerk_line_ids"]:
            entry = i in c["clerk_line_ids"]
            kind = "status" if entry else "fixed" if rid == "R02" else "issuer"
            z = m["semantic"]["spans"][i]
            z.update(
                first=dict(kind="entry" if entry else "fixed", mask="proposed", region_id=rid),
                second=dict(kind=kind, region_id=rid),
                placement_status="matched_proposal",
                end=len(lines[i]["text"]),
                ownership_status="matched_proposal",
            )
            o["local"]["owners"]["spans"][i].update(
                kind=kind, region_id=rid, end=z["end"], layout_supported=True, reasons=[]
            )
    return dict(
        p=p,
        m=m,
        o=o,
        data=dict(conditioning=dict(values=dict(carrier_tier=None, doc_type=None))),
        d=d,
        call_id=4,
        lines=lines,
        cells=cells,
        controls={},
        rows=rows,
        unsafe=set(),
        clean=set(lines),
    )


@pytest.mark.parametrize("local", [False, True])
def test_authenticated_routes_and_holds(local):
    args = _case(local=local)
    p, m, o, row, t, pf, _, page = args
    assert ri in ri.modules()
    assert ri.analyze(*args, controls={}) == {}
    assert ri._bound(p, m, o, row, t, pf, page)
    if local:
        assert ri._bound(p, m, o, row, t, dict(pf, masked_role=True), page) is None
        with pytest.raises(ValueError, match="Detached local exclusions"):
            ri._bound(p, m, o, row, t, dict(pf, target_sha256="changed"), page)
    row["attribute_call_id"] = 7
    assert not ri.analyze(
        p,
        m,
        o,
        row,
        t,
        dict(cells=dict(localized_objections=[])),
        dict(call_id=7),
        page,
        controls={},
    )
    with pytest.raises(ValueError, match="Detached attribute source"):
        ri.analyze(*args, controls={})
    row["attribute_call_id"] = None
    row["annotation_holds"] = ["held"]
    with pytest.raises(ValueError, match="Restricted or detached"):
        ri._bound(p, m, o, row, t, pf, page)


def test_paired_legal_declaration_and_generic_bill_no_override_or_literal():
    args = _positive(stamp=True)
    before = deepcopy(args)
    out = ri._corroborate(**args)
    assert args == before
    assert {h: x["value"] for h, x in out.items()} == dict(
        carrier_tier="large_carrier", doc_type="MBL"
    )
    assert all(x["source"] == "reader_corroborated" for x in out.values())
    assert out["doc_type"]["evidence"]["issuer"]["line_ids"] == [0]
    assert out["doc_type"]["evidence"]["status_ids"] == [2]
    assert "MAERSK" not in json.dumps(out).upper()
    args["controls"]["carrier_tier"] = dict(value="large_carrier")
    assert list(ri._corroborate(**args)) == ["doc_type"]
    args["data"]["conditioning"]["values"]["doc_type"] = "MBL"
    assert ri._corroborate(**args) == {}


@pytest.mark.parametrize(
    "problem",
    [
        "missing_supplier",
        "moved",
        "split",
        "clipped",
        "role",
        "declared",
        "agent",
        "tier",
        "unsafe",
        "name",
        "clean",
        "logo",
        "status",
        "primary_unknown",
        "other_class",
    ],
)
def test_joint_proof_or_abstention(problem):
    a = _positive(stamp=problem == "status")
    s = a["m"]["semantic"]["spans"][0]
    if problem == "missing_supplier":
        a["d"]["carrier_ids"] = [2, 1]
    elif problem == "moved":
        s["placement_status"] = "disputed"
    elif problem == "split":
        s["second"]["region_id"] = "R02"
    elif problem == "clipped":
        s["end"] -= 1
    elif problem == "role":
        a["rows"]["R01"]["values"]["semantic_role"] = None
    elif problem == "declared":
        a["lines"][2]["text"] = "CARRIER: SAMPLE"
    elif problem == "agent":
        a["lines"][0]["text"] = "AGENT FOR CARRIER: MAERSK A/S"
    elif problem == "tier":
        a["d"]["carrier_tier"] = "nvocc_forwarder"
    elif problem == "unsafe":
        a["unsafe"].add("R01")
    elif problem == "name":
        a["lines"][0]["text"] = "CARRIER: MAERSK A/S AGENCY"
    elif problem == "clean":
        a["clean"].remove(0)
    elif problem == "logo":
        a["cells"]["R01"]["basis"] = "graphic"
    elif problem == "status":
        a["lines"][2]["text"] = "CHARTER"
    elif problem == "primary_unknown":
        a["p"]["carrier_tier"] = None
    elif problem == "other_class":
        a["d"]["doc_type"] = "HBL"
    out = ri._corroborate(**a)
    assert out.keys() == ({"carrier_tier"} if problem == "status" else set())


@pytest.mark.parametrize(
    "title,expected",
    [
        ("COMBINED TRANSPORT BILL OF LADING", "MTD"),
        ("MULTIMODAL TRANSPORT DOCUMENT", "MTD"),
        ("COMBINED TRANSPORT BILL OF LADING OR PORT TO PORT", None),
        ("OCEAN / MULTIMODAL TRANSPORT BILL OF LADING", None),
        ("BILL OF LADING", None),
    ],
)
def test_explicit_forwarder_does_not_make_an_optional_form_unconditional(title, expected):
    a = _positive(forwarder=True, title=title)
    out = ri._corroborate(**a)
    assert out["carrier_tier"]["value"] == "nvocc_forwarder"
    assert out.get("doc_type", {}).get("value") == expected
    a["p"]["reader_evidence"]["carrier_tier"]["line_ids"] = [2]
    assert "carrier_tier" not in ri._corroborate(**a)


def test_full_header_and_title_are_separate():
    a = _positive(forwarder=True, title="HOUSE BILL OF LADING", mode=("HBL", "house_title"))
    assert ri._corroborate(**a)["doc_type"]["value"] == "HBL"
    a["cells"]["R01"]["line_ids"] = [2]
    assert list(ri._corroborate(**a)) == ["doc_type"]
    a["cells"]["R02"]["line_ids"] = []
    assert not ri._corroborate(**a)


def test_signed_role_requires_an_execution_cell_and_a_whole_line():
    a = _positive()
    c = a["p"]["regions"][0]
    a["lines"][0]["text"] = "SIGNED FOR THE CARRIER MAERSK A/S"
    a["o"]["local"]["owners"]["spans"][0].update(kind="fixed", end=len(a["lines"][0]["text"]))
    s = a["m"]["semantic"]["spans"][0]
    s.update(second=dict(kind="fixed", region_id="R01"), end=len(a["lines"][0]["text"]))
    assert not ri._corroborate(**a)
    c.update(semantic_role="signature", region_kind="execution_box")
    a["rows"]["R01"]["values"] = dict(c)
    a["cells"]["R01"]["basis"] = "mixed"
    assert ri._corroborate(**a)["carrier_tier"]["value"] == "large_carrier"
    c["unresolved_line_ids"] = [2]
    assert not ri._corroborate(**a)


def test_ocean_route_required_for_unqualified_waybill():
    a = _positive(title="NON-NEGOTIABLE WAYBILL", mode=("SWB", "waybill_title"))
    assert "doc_type" not in ri._corroborate(**a)
    for i, role in enumerate(("vessel_voyage", "port_loading", "port_discharge"), 10):
        rid = f"R{i}"
        r = dict(
            id=rid,
            semantic_role=role,
            region_kind="route_box",
            orientation="horizontal",
            static_line_ids=[i],
            clerk_line_ids=[i + 10],
        )
        a["p"]["regions"].append(r)
        a["p"]["reader_evidence"]["transport"]["line_ids"].append(i)
        a["m"]["semantic"]["regions"].append(
            dict(
                region_id=rid,
                first=dict(semantic_role=role),
                fields=dict(semantic_role="matched_proposal"),
            )
        )
        a["rows"][rid] = dict(values=dict(r))
        a["cells"][rid] = dict(id=rid, basis="mixed", line_ids=[i, i + 10])
        a["clean"].update((i, i + 10))
    assert ri._corroborate(**a)["doc_type"]["value"] == "SWB"
    a["clean"].remove(20)
    assert "doc_type" not in ri._corroborate(**a)
