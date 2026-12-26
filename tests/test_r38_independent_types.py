"""ML role/kind controls on independent XY events, with no approval or text transfer."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_r38_local_targets import _records

from scripts.r38_refine import independent_types as it
from scripts.r38_refine import masks
from scripts.r38_supervision.store import encode


@pytest.fixture
def case():
    p, m, o, row = _records()
    r = p["regions"][4]
    sem = m["semantic"]
    q = sem["regions"][4]
    for obj in (r, q["first"], q["second"]):
        obj["region_kind"] = "party_box"
    r.update(
        clerk_line_ids=[81],
        ownership_confidence_mask={"80": "proposed", "81": "proposed"},
        static_chrome_kind="caption_only",
        caption_placement="top_left",
    )
    q.update(
        canonical_mask="proposed",
        status="matched_proposal",
        first_same_role=[],
        second_same_role=[],
        reasons=[],
    )
    page = dict(
        source_sha256=p["source_sha256"],
        source_page_index=0,
        ocr_lines=[dict(text="") for _ in range(80)] + [dict(text="Shipper:"), dict(text="A")],
    )
    sem["page_role"] = dict(status="matched_proposal")
    sem["refs"]["call_id"] = "pair"
    sem["spans"] = [s for s in sem["spans"] if s["native_idx"] != 80]
    atoms = o["local"]["owners"]["spans"] = []
    for i, kind in ((80, "fixed"), (81, "entry")):
        span = dict(region_id="R05", kind=kind)
        info = dict(start=0, end=len(page["ocr_lines"][i]["text"]), native_idx=i, reasons=[])
        atoms.append(dict(**info, **span, layout_supported=True))
        sem["spans"].append(
            dict(
                **info,
                first=span.copy(),
                second=span.copy(),
                placement_status="matched_proposal",
                ownership_status="matched_proposal",
            )
        )
    m["typography"] = dict(lines=[dict(native_idx=80, pdf_status="supported")])
    row.update(
        p["native_ref"],
        role="F",
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        transfer_approved=False,
        annotation_holds=[],
        annotation_lane=m["annotation_lane"],
        review_call_id="pair",
        attribute_call_id=None,
    )
    data = dict(
        region_order=[r["id"] for r in p["regions"]],
        regions=[masks.token(dict.fromkeys(masks.REGION), masks.REGION) for _ in p["regions"]],
    )
    proof = dict(cells={}, erased=["R05"])
    independent = dict(
        R05=dict(
            source="independent_geometry",
            coordinates=dict(zip(masks.XY, r["box_norm_canonical"], strict=True)),
            evidence=dict(native_ids=[80, 81]),
        )
    )
    args = p, m, o, row, data, proof
    return SimpleNamespace(
        p=p,
        m=m,
        o=o,
        r=r,
        row=row,
        q=q,
        proof=proof,
        data=data,
        sem=sem,
        atoms=atoms,
        page=page,
        independent=independent,
        args=args,
        call=lambda review=None: it.analyze(*args, review, page, independent=independent),
    )


@pytest.mark.parametrize("field", ["region_kind", "semantic_role", "orientation"])
def test_prior_veto_blocks_only_the_type_pair(case, field):
    baseline = case.call()
    before = encode(case.independent)
    case.o["cell_history"] = dict(withheld_fields={"R05": [field]})
    if field == "orientation":
        assert case.call() == baseline
    else:
        assert case.call() == ({}, {"R05": ["prior_type_veto"]})
    assert encode(case.independent) == before


def test_whole_literal_consistent_with_two_typed_reads(case):
    before = encode((case.args, case.independent, case.page))
    got = case.call()
    assert (
        got
        == case.call()
        == (
            dict(
                R05=dict(
                    semantic_role="shipper",
                    region_kind="party_box",
                    source="paired_role_kind",
                    reason="matched_native_title",
                    evidence=dict(
                        region_index=4,
                        title_native_id=80,
                        native_ids=[80, 81],
                        attribute_basis=None,
                    ),
                )
            ),
            {},
        )
    )
    assert b"Shipper:" not in encode(got)
    assert before == encode((case.args, case.independent, case.page))
    case.independent.clear()
    assert case.call() == ({}, {})


@pytest.mark.parametrize("text", ["Shipper: ", "SHIPPER", "   ShipPEr  "])
def test_exact_case_and_punctuation_insensitive_caption(case, text):
    case.page["ocr_lines"][80]["text"] = text
    for part in (case.atoms[0], case.sem["spans"][-2]):
        part["end"] = len(text)
    assert set(case.call()[0]) == {"R05"}


@pytest.mark.parametrize(
    "change",
    [
        "peer",
        "duplicate",
        "unresolved",
        "unknown",
        "kind",
        "role",
        "disputed",
        "orientation",
        "joint",
        "table",
        "heading",
        "substring",
        "duplicate_title",
        "unknown_cell",
        "mixed",
        "entry_conflict",
        "ownership",
        "atom",
        "unreliable",
        "different_pdf",
        "cardinality",
        "scope",
    ],
)
def test_any_semantic_or_title_conflict_retains_xy_only(case, change):
    q, r = case.q, case.r
    if change == "peer":
        q["second"]["peer"] = "R01"
    if change == "duplicate":
        q["first_same_role"].append("R07")
    if change == "unresolved":
        q["status"] = "unresolved"
    if change == "unknown":
        q["canonical_mask"] = "unresolved"
    if change == "kind":
        q["second"]["region_kind"] = "ref_box"
    if change == "role":
        q["second"]["semantic_role"] = "consignee"
    if change == "disputed":
        q["fields"]["semantic_role"] = "disputed"
    if change == "orientation":
        q["reasons"].append("orientation:disputed")
    if change == "joint":
        for z in (q["first"], q["second"], r):
            z["semantic_role"] = "vessel_only"
            z["region_kind"] = "route_box"
        case.page["ocr_lines"][80]["text"] = "Vessel: "
    if change == "table":
        for z in (q["first"], q["second"], r):
            z["region_kind"] = "freight_table"
    if change in ("heading", "substring"):
        text = "Port of Loading" if change == "heading" else "Other Shipper"
        case.page["ocr_lines"][80]["text"] = text
        for atom in (case.atoms[0], case.sem["spans"][-2]):
            atom["end"] = len(text)
    if change == "duplicate_title":
        case.page["ocr_lines"][0]["text"] = "SHIPPER"
    if change == "unknown_cell":
        r["unresolved_line_ids"] = [81]
    if change == "mixed":
        r["mixed_line_ids"] = [80]
    if change == "entry_conflict":
        case.sem["spans"][-1]["second"]["kind"] = "fixed"
    if change == "ownership":
        case.sem["spans"][-2]["ownership_status"] = "disputed"
    if change == "atom":
        case.atoms[1]["layout_supported"] = False
    if change == "unreliable":
        case.atoms[0]["reasons"].append("unreliable_transcription")
    if change == "different_pdf":
        case.m["typography"]["lines"][0]["pdf_status"] = "text_disagrees"
    if change == "cardinality":
        case.o["screen"]["cardinality"]["disputed_roles"] = ["R05"]
    if change == "scope":
        case.sem["page_role"]["status"] = "disputed"
    accepted, veto = case.call()
    assert not accepted and veto["R05"] == sorted(set(veto["R05"])) and veto["R05"]


def _review(case):
    case.row["attribute_call_id"] = "attributes"
    return dict(
        binding=dict(case.row),
        call_id="attributes",
        training_approved=False,
        errors=[],
        decisions=dict(
            has_freight_table=False,
            missing=[],
            tables={n: dict(groups=[], present=False) for n in masks.TABLES},
            regions=[
                dict(
                    id=r["id"],
                    basis="mixed",
                    line_ids=[80],
                    caption_placement="top_left",
                    static_chrome_kind="caption_only",
                )
                for r in case.p["regions"]
            ],
        ),
    )


@pytest.mark.parametrize(
    "issue",
    ["blank", "compound", "unknown", "placement", "table", "unlocated", "failed", "missing"],
)
def test_optional_independent_reader_can_veto_not_supply(case, issue):
    review = _review(case)
    positive = case.call(review)
    assert positive[0]["R05"]["evidence"]["attribute_basis"] == "mixed"
    cell = review["decisions"]["regions"][4]
    if issue in {"blank", "compound"}:
        cell["basis"] = issue
    if issue == "unknown":
        cell["basis"] = None
    if issue == "placement":
        cell["caption_placement"] = "inline_left"
    if issue == "table":
        cell["static_chrome_kind"] = "freight_col_hdrs"
    if issue == "unlocated":
        cell["line_ids"] = [81]
    if issue == "failed":
        review["errors"] = ["unknown"]
        review["decisions"] = None
    if issue == "missing":
        review["decisions"]["missing"] = [{}]
    accepted, veto = case.call(review)
    assert not accepted and veto["R05"]


@pytest.mark.parametrize(
    "change",
    [
        "address",
        "proposal",
        "call",
        "held",
        "limited",
        "function",
        "targeted",
        "live",
        "move",
        "native",
        "repeated_interval",
        "missing_interval",
        "suffix",
        "wrong_source",
    ],
)
def test_invalid_identity_binding_or_provenance_never_retyped(case, change):
    if change == "address":
        case.row["page_index"] = 1
    if change == "proposal":
        case.row["proposal_sha256"] = "other"
    if change == "call":
        case.row["review_call_id"] = "other"
    if change == "held":
        case.row["annotation_holds"].append("scope")
    if change == "limited":
        case.proof["cells"]["localized_objections"] = ["instance_fragment"]
    if change == "function":
        case.proof["function"] = {}
    if change == "targeted":
        case.m["targeted"] = {"regions": []}
    if change == "live":
        case.data["regions"][4]["mask"]["orientation"] = True
    if change == "move":
        case.independent["R05"]["coordinates"]["y1"] = 0
    if change == "native":
        case.independent["R05"]["evidence"]["native_ids"] = [80]
    if change == "repeated_interval":
        case.atoms.append(deepcopy(case.atoms[1]))
    if change == "missing_interval":
        case.atoms.pop()
    if change == "suffix":
        case.atoms[0]["end"] -= 1
    if change == "wrong_source":
        case.independent["R05"]["source"] = "allocated_region"
    with pytest.raises(ValueError):
        case.call()
