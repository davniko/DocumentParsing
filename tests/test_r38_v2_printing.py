"""Coarse V2 print relations on fabricated OCR and masks, no corpus or API."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.r38_v2 import printing
from scripts.r38_v2.printing_geometry import _relation


def _line(i, box):
    a, b, u, v = box
    corners = [[a, b], [u, b], [u, v], [a, v]]
    return dict(
        native_idx=i,
        detection_index=i,
        box_deskewed=box,
        box_raw=box,
        raw_box_corners_deskewed=corners,
        polygon_raw=corners,
        text="synthetic",
    )


def _page(*, panel=False, inline=False):
    addr = dict(sha256="source", page_index=0, proposal_sha256="digest")
    role = "legal_prose" if panel else "final_dest"
    kind = "legal_clause" if panel else "route_box"
    chrome = "legal_prose" if panel else "caption_only"
    count = "2" if panel else "1"
    ids = [0, 1] if panel else [0]
    fields = dict(semantic_role=role, region_kind=kind, orientation="horizontal")
    first = dict(
        id="R01",
        **fields,
        static_chrome_kind=chrome,
        caption_placement="full_cell_prose" if panel else "top_left",
        static_line_ids=ids,
        clerk_line_ids=[] if panel else [1],
        mixed_line_ids=[],
        unresolved_line_ids=[],
    )
    read = dict(
        region_id="R01",
        first=fields,
        second=dict(fields, instance="primary", peer=None),
        first_same_role=[],
        second_same_role=[],
    )
    attribute = dict(
        id="R01",
        basis="fixed" if panel else "mixed",
        line_ids=[0, 1],
        static_chrome_kind=chrome,
        caption_placement="full_cell_prose" if panel else "top_center",
    )
    v = dict(
        x1=0.0,
        y1=0.0,
        x2=1.0,
        y2=1.0,
        **fields,
        caption_placement=None,
        static_chrome_kind=None if panel else chrome,
        n_static_lines_bucket=count,
    )
    slot = dict(values=v, mask={k: x is not None for k, x in v.items()})
    cap = dict(
        region_id="R01",
        masks=dict(n_static_lines_bucket=True),
        n_static_lines_bucket=count,
        stationery_line_ids=ids,
    )
    spans, atoms = [], []
    for i in range(2):
        state = "fixed" if i in ids else "entry"
        assigned = dict(region_id="R01", kind=state)
        loc = dict(native_idx=i, start=0, end=9)
        atoms.append(dict(assigned, **loc, semantic_index=i, layout_supported=True, reasons=[]))
        spans.append(
            dict(first=assigned, second=assigned.copy(), placement_status="matched_proposal", **loc)
        )
    boxes = [[5, 10, 40, 20], [50, 10, 90, 20]] if inline else [[5, 10, 70, 20], [5, 60, 90, 75]]
    identity = [[1, 0, 0], [0, 1, 0]]
    native = dict(
        source_sha256="source",
        source_page_index=0,
        deskew_wh=[100, 100],
        deskew_M_fwd=identity,
        deskew_M_inv=identity,
        inverse_error_px=0,
        width_raw=100,
        height_raw=100,
        ocr_lines=[_line(i, box) for i, box in enumerate(boxes)],
    )
    typed = [
        dict(native_idx=i, pdf_status="no_candidates", polygon_box_px=box)
        for i, box in enumerate(boxes)
    ]
    return SimpleNamespace(
        key=("source", 0),
        native=native,
        manifest=dict(attribute_call_id=5),
        proposal=dict(addr, regions=[first]),
        measurement=dict(
            addr,
            semantic=dict(regions=[read], spans=spans),
            style=dict(deskew_wh=[100, 100]),
            targeted=None,
            typography=dict(lines=typed),
            allocation=dict(allocation_px={}),
        ),
        observation=dict(
            addr,
            scope=dict(blocks=[]),
            local=dict(owners=dict(spans=atoms, captions=[cap])),
            screen=dict(boxes=dict(R01=[0, 0, 1, 1])),
        ),
        attribute=dict(call_id=5, errors=[], binding=addr, decisions=dict(regions=[attribute])),
        local_index=dict(scope="base"),
        ml=dict(
            addr,
            field_supervision_approved=True,
            training_approved=False,
            targets=dict(region_order=["R01"], regions=[slot]),
        ),
    )


def _set(p, **changes):
    slot = p.ml["targets"]["regions"][0]
    slot["values"].update(changes)
    slot["mask"].update({k: v is not None for k, v in changes.items()})


def _claims(p):
    rows = list(printing.claims(p))
    assert len({c.path for c in rows}) == len(rows)
    return {c.path[2]: c.value for c in rows}


def test_ordinal_upper_with_fine_disagreement_no_mutation_and_no_claim_on_empty_field():
    p = _page()
    before = deepcopy(p)
    assert _claims(p) == dict(print_present=True, caption_placement="above")
    assert p == before
    assert "synthetic" not in repr(list(printing.claims(p)))
    assert _relation((0, 0, 100, 100), [[0, 20, 50, 45]], []) is None
    assert _claims(_page(inline=True)) == dict(print_present=True)


@pytest.mark.parametrize("event", ["scope", "crop", "cite", "pdf", "mixed", "boxed", "center"])
def test_no_interpolation_through_unresolved_or_adverse_evidence(event):
    p = _page()
    if event == "scope":
        p.observation["scope"]["blocks"].append("untested")
    elif event == "crop":
        p.measurement["targeted"] = {"unresolved": True}
    elif event == "cite":
        p.attribute["decisions"]["regions"][0]["line_ids"] = [1]
    elif event == "pdf":
        p.measurement["typography"]["lines"][1]["pdf_status"] = "text_disagrees"
    elif event == "mixed":
        p.proposal["regions"][0]["mixed_line_ids"] = [0]
    elif event == "boxed":
        _set(p, x2=0.89)
    else:
        p.observation["attribute_history"] = dict(
            blocked_regions=[], attempts=[dict(center_objections={"R01": [1]})]
        )
    assert _claims(p) == dict(print_present=True)


def test_panel_requires_both_halves_and_exclusively_fixed_print():
    p = _page(panel=True)
    _set(p, semantic_role=None)
    p.measurement["semantic"]["regions"][0]["second"]["semantic_role"] = "carrier_receipt"
    assert _claims(p) == dict(print_present=True, caption_placement="full_panel")
    p.observation["screen"]["boxes"]["R01"][0] = 0.06
    assert _claims(p) == dict(print_present=True)
    p.observation["local"]["owners"]["spans"][1]["reasons"] = ["contradiction"]
    assert _claims(p) == {}
    assert _relation((0, 0, 100, 100), [[0, 5, 70, 45], [5, 46, 80, 60]], []) is None
    assert _relation((0, 0, 100, 100), [[0, 5, 70, 45], [5, 65, 50, 80]], []) is None


@pytest.mark.parametrize("inline,label", [(True, "top_left"), (False, "inline_left")])
def test_opposing_geometry_withdraws_only_the_existing_placement(inline, label):
    p = _page(inline=inline)
    _set(p, caption_placement=label)
    assert _claims(p) == dict(print_present=True, caption_placement=None)
    _set(p, caption_placement="inline_left" if inline else "top_center")
    assert _claims(p) == dict(print_present=True)
    p = _page(panel=True)
    _set(p, caption_placement="full_cell_prose")
    box = [0, 25, 80, 35]
    p.native["ocr_lines"][1] = _line(1, box)
    p.measurement["typography"]["lines"][1]["polygon_box_px"] = box
    assert _claims(p) == dict(print_present=True, caption_placement=None)


def test_stationery_needs_a_supported_positive_or_explicit_negative():
    p = _page()
    _set(p, static_chrome_kind=None)
    assert _claims(p) == dict(print_present=True)
    for basis in ("entry_only", "dynamic", "graphic", "fragment", None):
        p.attribute["decisions"]["regions"][0]["basis"] = basis
        assert _claims(p) == {}
    p.attribute["decisions"]["regions"][0]["basis"] = "mixed"
    p.proposal["regions"][0]["static_chrome_kind"] = "none"
    assert _claims(p) == {}
    _set(p, n_static_lines_bucket="0")
    assert _claims(p) == {}
    _set(p, static_chrome_kind="none", n_static_lines_bucket=None)
    assert _claims(p) == dict(print_present=False)
    _set(p, n_static_lines_bucket="1")
    with pytest.raises(ValueError, match="Conflicting print count"):
        list(printing.claims(p))


@pytest.mark.parametrize(
    "child,other,field,family",
    [
        ("semantic_role", "place_delivery", "role_family", "destination"),
        ("region_kind", "ref_box", "kind_family", "field_box"),
    ],
)
def test_parent_needs_two_same_parent_placements_and_no_repeat(child, other, field, family):
    p = _page()
    _set(p, **{child: None})
    read = p.measurement["semantic"]["regions"][0]
    read["second"][child] = other
    assert _claims(p) == {"print_present": True, field: family}
    read["first_same_role"] = ["R02"]
    assert _claims(p) == dict(print_present=True)
    read["first_same_role"] = []
    read["second"][child] = None
    assert _claims(p) == dict(print_present=True)
    read["second"][child] = "port_loading" if child == "semantic_role" else "freight_table"
    assert _claims(p) == dict(print_present=True)
    read["second"][child] = other
    p.observation["cell_history"] = dict(
        blocked_regions=[], attempts=[], withheld_fields={"R01": ["semantic_role"]}
    )
    assert _claims(p) == dict(print_present=True)
    del p.observation["cell_history"]
    p.measurement["semantic"]["spans"][1]["second"]["region_id"] = "R02"
    assert _claims(p) == dict(print_present=True)


def test_join_by_id_with_unrelated_erased_cell_and_unobserved_suffix():
    p = _page()
    target = p.ml["targets"]
    erased = deepcopy(target["regions"][0])
    for k in erased["mask"]:
        erased["mask"][k], erased["values"][k] = False, None
    target["region_order"].insert(0, "R02")
    target["regions"] = [erased, target["regions"][0], erased]
    for rows, field in (
        (p.proposal["regions"], "id"),
        (p.measurement["semantic"]["regions"], "region_id"),
        (p.observation["local"]["owners"]["captions"], "region_id"),
        (p.attribute["decisions"]["regions"], "id"),
    ):
        rows.append(dict(rows[0], **{field: "R02"}))
    assert _claims(p) == dict(print_present=True, caption_placement="above")
    assert all(c.path[1] == "R01" for c in printing.claims(p))
    target["region_order"][0] = "R01"
    with pytest.raises(ValueError, match=r"Detached print citations|Incomplete print evidence"):
        list(printing.claims(p))


def test_fail_closed_on_stale_polygon_or_changed_attribute_identity():
    p = _page()
    p.measurement["typography"]["lines"][0]["polygon_box_px"] = [1, 2, 3, 4]
    with pytest.raises(ValueError, match="Detached print polygon"):
        list(printing.claims(p))
    p.attribute["binding"]["proposal_sha256"] = "another"
    with pytest.raises(ValueError, match="Detached print citations"):
        list(printing.claims(p))
