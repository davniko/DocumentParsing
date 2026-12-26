"""Blinded band proofs only. No private ledger, raster or native OCR required."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.r38_supervision.store import encode, sha
from scripts.r38_v2 import band_review as band
from scripts.r38_v2.claims import Claim


def _pair(freight=False):
    role = "F" if freight else "C"
    family = "freight" if freight else "cargo"
    h = dict(
        id="H",
        table_column_headers=[[1, 2], [3]],
        static_line_ids=[1, 2, 3],
        clerk_line_ids=[],
        region_kind="freight_table" if freight else "cargo_header",
        semantic_role="freight_charges" if freight else "cargo_header",
        static_chrome_kind="freight_col_hdrs" if freight else "cargo_col_hdrs",
        orientation="horizontal",
    )
    row = dict(
        family=family,
        rid="H",
        sha256="s",
        page_index=0,
        raster_sha256="r",
        proposal_sha256="p",
        case="x",
        blind=dict(role=role, width=2, caveat=None),
        answers=dict(
            band3=dict(
                answer=dict(
                    complete=True, tables=[dict(columns=[[1, 2], [3]], spans=[], fused=False)]
                )
            )
        ),
    )
    if freight:
        h["clerk_line_ids"] = [4]
        row["answers"] = dict(
            band4=dict(
                answer=dict(
                    complete=True, kind="grid", columns=[[1, 2], [3]], entries=[4], spans=[]
                )
            )
        )
    return h, row


def test_column_votes_require_an_exact_read_even_when_history_is_explained():
    h, row = _pair()
    assert band._votes(row, h, {1, 2, 3}, lambda i: False)
    prior = deepcopy(row["answers"]["band3"])
    prior["answer"]["tables"][0]["columns"][0].append(4)
    row["answers"]["band2"] = prior
    assert band._votes(row, h, {1, 2, 3}, lambda i: i == 4)
    assert not band._votes(row, h, {1, 2, 3}, lambda i: False)
    del row["answers"]["band3"]
    assert not band._votes(row, h, {1, 2, 3}, lambda i: True)


@pytest.mark.parametrize(
    "defect",
    [
        "split",
        "joined",
        "stack_order",
        "title",
        "fused",
        "incomplete",
        "missing",
        "body",
        "duplicate",
        "ordered",
        "empty",
        "family",
        "width",
        "caveat",
        "wrong_question",
    ],
)
def test_historic_objections_win_over_fresh_concordance(defect):
    h, row = _pair()
    prior = deepcopy(row["answers"]["band3"])
    row["answers"]["band2"] = prior
    a = prior["answer"]
    t = a["tables"][0]
    if defect == "split":
        t["columns"] = [[1], [2], [3]]
    elif defect == "joined":
        t["columns"] = [[1, 2, 3]]
    elif defect == "stack_order":
        t["columns"] = [[2, 1], [3]]
    elif defect == "title":
        t["spans"] = [4]
    elif defect == "fused":
        t["fused"] = True
    elif defect == "incomplete":
        a["complete"] = False
    elif defect == "missing":
        prior["answer"] = None
    elif defect == "body":
        a["tables"].append(t)
    elif defect == "duplicate":
        t["columns"] = [[1, 2, 4], [3, 4]]
    elif defect == "ordered":
        t["columns"].reverse()
    elif defect == "empty":
        t["columns"].append([])
    elif defect == "family":
        row["blind"]["role"] = "F"
    elif defect == "width":
        row["blind"]["width"] = 3
    elif defect == "caveat":
        row["blind"]["caveat"] = "crop_limit"
    elif defect == "wrong_question":
        row["answers"]["band"] = row["answers"].pop("band2")
        t["columns"] = [[1, 2], [3, 4]]
    assert not band._votes(row, h, {1, 2, 3}, lambda i: i == 4)


@pytest.mark.parametrize(
    "defect",
    [
        "panel",
        "extra",
        "missing",
        "duplicate",
        "title",
        "wrong_column",
        "body",
        "tall",
        "incomplete",
    ],
)
def test_combined_actor_requires_complete_grid_and_independent_entries(defect):
    h, row = _pair(True)
    a = row["answers"]["band4"]["answer"]
    prior = dict(complete=True, tables=[dict(columns=[[1, 2], [3, 4]], spans=[], fused=False)])
    row["answers"]["band2"] = dict(answer=prior)
    assert band._votes(row, h, {1, 2, 3}, lambda i: i == 4)
    if defect == "panel":
        a["kind"] = "options"
    elif defect == "extra":
        a["entries"].append(5)
    elif defect == "missing":
        a["entries"].clear()
    elif defect == "duplicate":
        a["entries"].append(4)
    elif defect == "title":
        a["spans"].append(1)
    elif defect == "wrong_column":
        a["columns"] = [[1], [2, 3]]
    elif defect == "body":
        row["answers"].pop("band4")
    elif defect == "tall":
        prior["tables"][0]["columns"] = [[1, 2], [3, 5]]
    elif defect == "incomplete":
        a["complete"] = False
    assert not band._votes(row, h, {1, 2, 3}, lambda i: i == 4)


@pytest.mark.parametrize(
    "defect",
    ["foreign", "unresolved", "cross", "uncertain", "no_span", "fixed", "inside_header", "spill"],
)
def test_lower_body_evidence_must_be_contained_and_assigned(defect):
    body = dict(id="B", clerk_line_ids=[0], box_norm_canonical=[0, 0.5, 1, 1])
    atoms = {0: [0]}
    line = dict(box_deskewed=[31, 51, 90, 64])
    semantic = dict(ownership_status="matched_proposal", placement_status="matched_proposal")
    atom = dict(region_id="B", kind="entry", layout_supported=True, reasons=[], semantic_index=0)
    page = SimpleNamespace(
        measurement=dict(semantic=dict(spans=[semantic]), allocation=dict(allocation_px={})),
        native=dict(ocr_lines=[line], deskew_wh=[100, 100]),
        observation=dict(local=dict(owners=dict(spans=[atom]))),
    )
    assert band._entry(page, body, 0, atoms, 50)
    if defect == "foreign":
        atom["region_id"] = "other"
    elif defect == "unresolved":
        atom["layout_supported"] = False
    elif defect == "cross":
        semantic["placement_status"] = "disputed"
    elif defect == "uncertain":
        semantic["ownership_status"] = "unknown"
    elif defect == "no_span":
        atoms.clear()
    elif defect == "fixed":
        atom["kind"] = "fixed"
    elif defect == "inside_header":
        line["box_deskewed"][1] = 49
    elif defect == "spill":
        line["box_deskewed"][2] = 101
    assert not band._entry(page, body, 0, atoms, 50)


class _Page:
    key = ("s", 0)

    def __init__(self):
        self.manifest = {"raster_sha256": "r", "proposal_sha256": "p"}


def _packet(monkeypatch):
    page = _Page()
    h, row = _pair(True)
    page.proposal = dict(regions=[h])
    empty = dict.fromkeys(("used", "x_start", "header", "body"))
    slots = [
        dict(mask=dict.fromkeys(empty, False), values=empty.copy())
        for _ in range(band.masks.TRACK_COUNT)
    ]
    row["track_sha256"] = sha(encode(slots))
    targets = dict(
        tables=dict(freight=slots),
        conditioning=dict(values=dict(has_freight_table=None)),
        region_order=["H"],
        regions=[
            dict(
                values=dict(
                    region_kind=None,
                    semantic_role=None,
                    static_chrome_kind=None,
                    orientation=None,
                    print_present=None,
                )
            )
        ],
    )
    emit = [
        Claim(
            ("table", "freight", str(i), "used"), True, "positive_header_band", dict(header_id="H")
        )
        for i in [0, 1]
    ]
    monkeypatch.setattr(band, "_reviews", lambda: {page.key: {"H": row}})
    monkeypatch.setattr(band, "_scope", lambda page: {0: [1]})
    monkeypatch.setattr(band, "_positive", lambda *args: emit)
    return page, targets, row


def test_only_empty_track_and_bound_review_can_receive_claims(monkeypatch):
    page, t, row = _packet(monkeypatch)
    assert len(list(band.claims(page, t))) == 2
    t["conditioning"]["values"]["has_freight_table"] = False
    assert not list(band.claims(page, t))
    t["conditioning"]["values"]["has_freight_table"] = None
    t["regions"][0]["values"]["region_kind"] = "freight_panel"
    assert not list(band.claims(page, t))
    row["raster_sha256"] = "changed"
    with pytest.raises(ValueError, match="Detached heading panel"):
        list(band.claims(page, t))
    row["raster_sha256"] = "r"
    t["tables"]["freight"][0]["mask"]["used"] = True
    with pytest.raises(ValueError, match="masked track"):
        list(band.claims(page, t))


@pytest.mark.parametrize(
    "defect", ["wrong_value", "bad_ref", "lost_prefix", "terminal", "body", "condition", "label"]
)
def test_readback_vetoes_extra_rights(monkeypatch, defect):
    page, t, _ = _packet(monkeypatch)
    claims = list(band.claims(page, t))
    slots = t["tables"]["freight"]
    for s in slots[:2]:
        s["mask"]["used"] = s["values"]["used"] = True
    c = claims[0]
    event = dict(
        path=list(c.path),
        before=None,
        after=True,
        rule=c.rule,
        provider="band_review",
        witness=deepcopy(c.witness),
    )
    band.verify(page, t, event)
    if defect == "wrong_value":
        event["after"] = False
    elif defect == "bad_ref":
        event["witness"]["header_id"] = "A"
    elif defect == "lost_prefix":
        slots[1]["values"]["used"] = None
    elif defect == "terminal":
        slots[2]["values"]["used"] = False
    elif defect == "body":
        slots[1]["values"]["body"] = True
    elif defect == "condition":
        t["conditioning"]["values"]["has_freight_table"] = False
    elif defect == "label":
        t["regions"][0]["values"]["semantic_role"] = "freight_payable"
    with pytest.raises(ValueError, match="heading"):
        band.verify(page, t, event)


@pytest.mark.parametrize(
    "defect",
    [
        "offset_canvas",
        "narrow_canvas",
        "reaches_row",
        "physical",
        "anchor",
        "no_divider",
        "spurious_body",
        "confirmed",
    ],
)
def test_header_claims_require_a_real_compatible_interval(monkeypatch, defect):
    h, row = _pair()
    b = dict(id="B", box_norm_canonical=[0, 0.5, 1.0, 0.9])
    spans = [[10, 20, 30, 39], [65, 24, 80, 33]]
    lines = [
        dict(box_deskewed=box)
        for box in ([5, 5, 20, 10], [10, 20, 30, 29], [12, 30, 29, 39], [65, 24, 80, 33])
    ]
    src = dict(
        status="supported_groups",
        slots=[
            dict(used=True, x_start=0.1, box_px=spans[0]),
            dict(used=True, x_start=0.45, box_px=spans[1]),
        ],
    )
    page = SimpleNamespace(
        measurement=dict(allocation=dict(allocation_px={})),
        proposal=dict(
            cargo_columns=[dict(k=0, x_start=0.1), dict(k=1, x_start=0.45)],
            pixel_audit=dict(table_evidence=dict(cargo=[dict(k=1, header={})])),
        ),
        native=dict(ocr_lines=lines, deskew_wh=[100, 100]),
        observation=dict(
            local=dict(
                columns=dict(tables=dict(cargo=src)),
                rules=dict(tables=dict(cargo=dict(tracks=[{}, {}]))),
            )
        ),
    )
    if defect == "offset_canvas":
        b["box_norm_canonical"][0] = 0.25
    elif defect == "narrow_canvas":
        b["box_norm_canonical"][2] = 0.70
    elif defect == "reaches_row":
        b["box_norm_canonical"][1] = 0.38
    elif defect == "anchor":
        page.proposal["cargo_columns"][0]["x_start"] = 0.11

    def track(k, spans, p, name, old, scan, body, proof):
        assert body is None
        return dict(x_start=0.45)

    monkeypatch.setattr(band, "_anchor", lambda *_: (h, b, {}, {1, 2, 3}))
    monkeypatch.setattr(
        band,
        "_physical",
        lambda *_: (
            None if defect == "physical" else (SimpleNamespace(gray=None), [0, 12, 100, 45], spans)
        ),
    )
    monkeypatch.setattr(band.verified_columns, "_track", track)
    monkeypatch.setattr(
        band.ml_headings,
        "_stroke",
        lambda *_: (
            None
            if defect == "no_divider"
            else dict(measured_px=45, span_px=[15, 40], band_px=[44, 46], source="paired_raster")
        ),
    )
    monkeypatch.setattr(band.tables_physical, "matches", lambda *_: defect != "spurious_body")
    if defect == "anchor":
        with pytest.raises(ValueError, match="first text"):
            band._positive(page, row, {})
        return
    result = band._positive(page, row, {})
    if defect in ("physical", "offset_canvas", "narrow_canvas", "reaches_row"):
        assert not result
        return
    fields = {c.path[2:]: c.value for c in result}
    expected = {("0", "used"): True, ("1", "used"): True, ("0", "x_start"): 0.1}
    if defect == "confirmed":
        expected.update({("1", "x_start"): 0.45, ("1", "header"): True})
    assert fields == expected
