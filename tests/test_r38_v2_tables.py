"""Synthetic counterexamples for V2 tables. No ledger, private pages or API."""

from copy import deepcopy
from types import SimpleNamespace as Record

import numpy as np
import pytest

from scripts.r38_refine import masks, verified_columns, verified_rules
from scripts.r38_v2 import tables
from scripts.r38_v2 import tables_header as heading
from scripts.r38_v2 import tables_physical as physical


def _measured():
    # Header spans [10, 40), first candidate rule at x=60. Its local
    # measurement stays identical with and without a remote rule at x=112.
    img = np.full((100, 256), 255, np.uint8)
    img[10:40, 59:61] = 0
    e = dict(
        status="observed",
        measured_px=60.0,
        span_px=[10, 40],
        weight="thin",
        support_px=30,
        width_px=2,
        search_px=[23, 137],
    )
    band = dict(
        status="dark_band",
        band_px=[59, 61],
        center_px=60.0,
        span_px=[10, 40],
        paths=[],
        peak_samples=30,
        pdf_status="no_matching_declaration",
    )
    local = verified_rules._positive(band, {}, 256, 60.0, e)
    s = dict(status="paired_raster", band=band, weight=None, local=local)
    slot = verified_columns._slot(
        1, True, 60 / 256, segments=dict(header=s, body=dict(status="uncertain_gap"))
    )
    pair = slot, dict(k=1, header=e, body={}), (25, 135)
    flags = [{}, dict(hdr_left_divider=True, body_left_divider=None)]
    active = [{}, dict(values=dict(used=True, x_start=slot["x_start"], hdr_left_divider=None))]
    ml = dict(targets=dict(tables=dict(cargo=active)), divider_present=dict(cargo=flags))
    drawn = list(physical.ml_columns._paired(*pair, 256))
    page = Record(
        ml=ml,
        proposal=dict(deskew_wh=[256, 100]),
        ml_trace=dict(observations=dict(columns=dict(drawn=drawn))),
    )
    return Record(page=page, gray=img), pair


def test_competing_peak_withdraws_only_binary_and_start():
    sight, pair = _measured()
    parent = deepcopy(sight.page.ml)
    assert physical.challenge(sight, "cargo", [pair]) == []
    sight.gray[10:40, 111:113] = 0
    assert physical.profile(sight.gray, (25, 80), [10, 40])["band_px"] == [59, 61]
    changes = physical.challenge(sight, "cargo", [pair])
    assert {c.path for c in changes} == {
        ("table", "cargo", "1", "x_start"),
        ("table", "cargo", "1", "header"),
    }
    assert all(c.value is None for c in changes)
    assert parent == sight.page.ml
    parent_slot = sight.page.ml["targets"]["tables"]["cargo"][1]
    parent_slot["values"]["x_start"] = 0.4
    with pytest.raises(ValueError, match="Detached inherited"):
        physical.challenge(sight, "cargo", [pair])


def test_freight_whole_gap_span_and_partial_supervision():
    sight, pair = _measured()
    flags = [{}, dict(hdr_left_divider=None, body_left_divider=None)]
    bounds = [0, 5, 150, 90]
    got, competing = physical.freight(sight, [pair], flags, bounds)
    assert not competing
    assert [(c.path, c.value) for c in got] == [(("table", "freight", "1", "header"), True)]
    assert physical.freight(sight, [pair], flags, [0, 11, 150, 90]) == ([], False)
    assert physical.freight(sight, [pair], flags, [30, 5, 150, 90]) == ([], False)
    sight.gray[10:40, 111:113] = 0
    assert physical.freight(sight, [pair], flags, bounds) == ([], True)
    flags[1]["hdr_left_divider"] = False
    assert not physical.freight(sight, [pair], flags, bounds)[0]


def test_short_tick_needs_intervention_and_one_visible_matching_band(monkeypatch):
    sight, pair = _measured()
    page = sight.page
    page.image = None
    page.key = ("key", 1)
    page.native = {}
    page.source = Record(db=Record(selected={page.key: {}}), vec={})
    flags = [{}, dict(hdr_left_divider=None)]
    active = [{}, dict(values=dict(x_start=None))]
    monkeypatch.setattr(physical.ml_columns, "_tick", lambda *a: dict(k=1, gap=pair[-1]))

    def replay():
        return physical.ticks(sight, [pair], flags, active, [0, 5, 150, 90])

    monkeypatch.setattr(physical.ml_columns, "_starts", lambda *a: [])
    assert replay() == []
    event = dict(k=1, x_start=60 / 256, evidence=dict(span_px=[10, 40], band_px=[59, 61]))
    monkeypatch.setattr(physical.ml_columns, "_starts", lambda *a: [event])
    assert [(c.path[-1], c.value) for c in replay()] == [("x_start", 60 / 256), ("header", True)]
    sight.gray[10:40, 111:113] = 0
    assert replay() == []
    sight.gray[10:40, 111:113] = 255
    active[1]["values"]["x_start"] = 0.2
    assert replay() == []


def _inventory():
    role = "freight_charges"
    src = dict(
        status="supported_groups",
        header_id="h",
        body_id="h",
        slots=[
            verified_columns._slot(0, True, 0.15, "none", "none", native_ids=[0]),
            verified_columns._slot(1, True, native_ids=[1]),
            *(verified_columns._slot(k) for k in range(2, 7)),
        ],
    )
    h = dict(
        id="h",
        semantic_role=role,
        table_column_headers=[[0], [1]],
        table_columns_resolved=True,
        static_line_ids=[0, 1],
        mixed_line_ids=[],
        unresolved_line_ids=[],
        static_chrome_kind="freight_col_hdrs",
    )
    p = dict(
        regions=[h],
        has_freight_table=True,
        freight_columns=[
            dict(k=s["k"], **{a: s[a] for a in ("x_start", *masks.DIVIDERS)})
            for s in src["slots"][:2]
        ],
        pixel_audit=dict(internal_header_rules={}),
    )
    m = dict(
        targeted=None,
        semantic=dict(
            regions=[
                dict(region_id="h", second=dict(semantic_role=role, instance="primary", peer=None))
            ]
        ),
    )
    d = dict(
        tables=dict(
            freight=dict(
                region_id="h", present=True, headings=True, groups=[[0], [1]], line_ids=[0, 1]
            )
        )
    )
    cells = dict(h=dict(basis="fixed", static_chrome_kind="freight_col_hdrs", line_ids=[0, 1]))
    return masks.table(src), src, p, m, d, cells


def test_inventory_does_not_imply_start_width_or_body():
    args = _inventory()
    before = deepcopy(args)
    changes = tables._suffix("freight", *args)
    assert [c.path for c in changes] == [("table", "freight", str(i), "used") for i in range(2, 7)]
    assert all(c.value is False for c in changes)
    assert args == before


@pytest.mark.parametrize(
    "defect",
    [
        "extra_print",
        "wrong_order",
        "duplicate",
        "uncited",
        "overflow",
        "compound",
        "disputed",
        "no_headings",
    ],
)
def test_open_or_ambiguous_suffix_is_not_a_negative(defect):
    slots, src, p, m, d, cells = _inventory()
    h = p["regions"][0]
    t = d["tables"]["freight"]
    if defect == "extra_print":
        h["static_line_ids"].append(2)
    if defect == "wrong_order":
        t["groups"].reverse()
    if defect == "duplicate":
        p["regions"].append(dict(h, id="duplicate"))
    if defect == "uncited":
        cells["h"]["line_ids"] = [1]
    if defect == "overflow":
        t["groups"] = [[i] for i in range(8)]
    if defect == "compound":
        cells["h"]["basis"] = "compound"
    if defect == "disputed":
        src["status"] = "disputed_groups"
    if defect == "no_headings":
        t["headings"] = False
    assert tables._suffix("freight", slots, src, p, m, d, cells) == []


def test_stale_gap_is_not_replayed():
    _, src, p, m, _, _ = _inventory()
    src["slots"][0]["box_px"] = [0, 0, 25, 10]
    src["slots"][1]["box_px"] = [135, 0, 145, 10]
    raw = dict(k=1, header=dict(search_px=[23, 137]), body={})
    p["pixel_audit"]["table_evidence"] = dict(freight=[raw])
    assert next(physical.gaps(p, m, "freight", src))[2] == (25, 135)
    raw["header"]["search_px"][0] = 22
    with pytest.raises(ValueError, match="Detached physical"):
        list(physical.gaps(p, m, "freight", src))


def test_held_legal_or_excluded_page_is_ineligible_before_raster():
    assert not tables.claims(Record(ml=None))
    assert not tables.claims(Record(ml={}, manifest=dict(role="L")))
    k = ("address", 1)
    with pytest.raises(ValueError, match="Unauthorized"):
        tables.claims(
            Record(
                key=k,
                manifest=dict(
                    sha256=k[0],
                    page_index=k[1],
                    role="F",
                    use="bill",
                    annotation_holds=["boundary"],
                ),
                ml=dict(sha256=k[0], page_index=k[1]),
            )
        )


def test_typed_header_no_decision_without_two_surviving_types():
    page = Record(proposal={}, measurement={}, observation={})
    assert heading._candidate(page, {}, None, None) is None


def test_repeated_or_detached_divider_receipts_fail_closed():
    sight, pair = _measured()
    events = sight.page.ml_trace["observations"]["columns"]["drawn"]
    events.append(deepcopy(events[0]))
    with pytest.raises(ValueError, match="Duplicate inherited"):
        physical.challenge(sight, "cargo", [pair])
    events.pop()
    events[0]["k"] = 2
    with pytest.raises(ValueError, match="Unbound inherited"):
        physical.challenge(sight, "cargo", [pair])


def _interference():
    sight, (slot, raw, gap) = _measured()
    sight.page.ml["targets"]["tables"]["freight"] = sight.page.ml["targets"]["tables"]["cargo"]
    raw["body"] = dict(raw["header"], span_px=[50, 80])
    slot["segments"]["body"] = deepcopy(slot["segments"]["header"])
    slot["segments"]["body"]["band"]["span_px"] = [50, 80]
    flags = [{}, dict(hdr_left_divider=None, body_left_divider=None)]
    sight.gray[:, 59:61] = 0
    sight.gray[50:80, 111:113] = 0
    return sight, (slot, raw, gap), flags


def test_competing_body_and_full_page_streak_veto_same_start_and_header():
    sight, pair, flags = _interference()

    def replay():
        return physical.freight(sight, [pair], flags, [0, 0, 256, 100])

    got, competing = replay()
    assert competing
    assert [(c.path, c.value) for c in got] == [(("table", "freight", "1", "x_start"), None)]
    w = got[0].witness
    assert w["full_page"]["span_px"] == [0, 100]
    assert w["full_page"]["band_px"] == [59, 61]
    assert w["competing"][0]["segment"] == "body"
    assert w["competing"][0]["full_gap"]["status"] == "multiple_bands"
    # The same two observations on separate short rules do support a header.
    sight.gray[:10, 59:61] = 255
    sight.gray[40:50, 59:61] = 255
    sight.gray[80:, 59:61] = 255
    got, competing = replay()
    assert competing
    assert [(c.path[-1], c.value) for c in got] == [("header", True)]
    # A full-height rule alone cannot justify a withdrawal.
    sight.gray[:, 59:61] = 0
    sight.gray[:, 111:113] = 255
    got, competing = replay()
    assert not competing
    assert [(c.path[-1], c.value) for c in got] == [("header", True), ("body", True)]


def test_rejected_new_grants_cannot_hide_a_challenge(monkeypatch):
    sight, pair, flags = _interference()
    page = sight.page
    common = dict(sha256="key", page_index=1)
    page.key = ("key", 1)
    page.manifest = dict(
        common,
        role="R",
        use="bill",
        annotation_holds=[],
        annotation_lane="known_form",
        split="train",
        transfer_approved=False,
    )
    page.ml.update(common, field_supervision_approved=True, training_approved=False)
    page.ml["targets"]["tables"]["cargo"] = [dict(values=dict(used=None))]
    page.ml["targets"]["tables"]["freight"][0] = dict(values=dict(used=True))
    page.ml["divider_present"]["freight"] = flags
    page.local_trace = None
    page.local = dict(targets={})
    page.native = dict(deskew_wh=[256, 100], role="R")
    page.attribute = None
    page.proposal.update(
        role="R",
        stratum="known_form",
        proposal_sha256="hash",
        regions=[
            dict(id="r", semantic_role="freight_charges", box_norm_canonical=[0.0, 0.0, 1.0, 1.0])
        ],
    )
    page.measurement = dict(targeted=True, allocation=dict(allocation_px={}))
    page.observation = dict(
        local=dict(columns=dict(proposal_sha256="hash", tables=dict(freight={})))
    )
    monkeypatch.setattr(physical, "Sight", lambda _: sight)
    monkeypatch.setattr(physical, "gaps", lambda *a: [pair])
    monkeypatch.setattr(tables.allocation_captions, "_issued", lambda *a: None)
    assert [(c.path, c.value) for c in tables.claims(page)] == [
        (("table", "freight", "1", "x_start"), None)
    ]
    sight.gray[:, 111:113] = 255
    assert not tables.claims(page)


def test_prefix_separates_header_strokes_without_inventing_a_tail(monkeypatch):
    sight, (slot, raw, gap) = _measured()
    page = sight.page
    page.key = ("key", 0)
    page.native = dict(deskew_wh=[256, 100])
    page.image = None
    page.source = Record(vec={})
    page.manifest = page.cell = page.attribute = {}
    page.measurement = dict(allocation=dict(allocation_px={}))
    page.observation = dict(local=dict(owners={}))
    physical_record = dict(blocked_regions=["other"])
    proof = dict(erased=["other"], tables={}, cargo_components=dict(physical=physical_record))
    h = dict(
        id="h",
        static_line_ids=[1, 2],
        table_column_headers=[[1], [2]],
        box_norm_canonical=[0, 0, 1, 0.4],
    )
    spans = [[10, 10, 25, 40], [135, 10, 150, 40]]
    first = dict(k=0, used=True, x_start=10 / 256, box_px=spans[0])
    slot["box_px"] = spans[1]
    src = dict(slots=[first, slot], body_id="b")
    monkeypatch.setattr(heading, "_candidate", lambda *a: (h, {}, {1, 2}))
    monkeypatch.setattr(heading.header_bands, "_bound", lambda *a: {})
    monkeypatch.setattr(heading.extents, "_geometry", lambda *a: (None, None, None))
    monkeypatch.setattr(heading.ml_headings, "_fixed", lambda *a: True)
    monkeypatch.setattr(heading.local_isolation, "isolate", lambda *a: physical_record)
    monkeypatch.setattr(heading.verified_columns, "Inspection", lambda *a: Record(gray=sight.gray))
    monkeypatch.setattr(heading.verified_columns, "_groups", lambda *a: (spans, None, set(), []))
    monkeypatch.setattr(physical, "gaps", lambda *a: [(slot, raw, gap)])
    stroke = dict(band_px=[59, 61], span_px=[10, 40], measured_px=60.0, source="paired_raster")
    monkeypatch.setattr(heading.ml_headings, "_stroke", lambda *a: stroke)
    changes = heading.prefix(sight, proof, src, {})
    assert {(c.path[2:], c.value) for c in changes} == {
        (("0", "used"), True),
        (("0", "x_start"), 10 / 256),
        (("1", "used"), True),
        (("1", "x_start"), 60 / 256),
        (("1", "header"), True),
    }
    sight.gray[10:40, 111:113] = 0
    assert {c.path[2:] for c in heading.prefix(sight, proof, src, {})} == {
        ("0", "used"),
        ("0", "x_start"),
        ("1", "used"),
    }
    monkeypatch.setattr(heading.local_isolation, "isolate", lambda *a: dict(blocked_regions=["h"]))
    with pytest.raises(ValueError, match="Detached cargo component"):
        heading.prefix(sight, proof, src, {})


def test_scope_and_link_veto_is_per_track(monkeypatch):
    _, src, p, m, d, cells = _inventory()
    h = p["regions"][0]
    h.update(box_norm_canonical=[0, 0, 1, 1], region_kind="freight_table")
    m["allocation"] = dict(allocation_px={})
    data = dict(targets=dict(region_order=["h"], regions=[dict(values=h)]))
    page = Record(proposal=p, measurement=m, native=dict(deskew_wh=[200, 100]), local=data, ml=data)
    peers = {"h": {"h"}}
    assigned = {0: "h", 1: "h", 2: "neighbor"}
    actors = {"freight": {"h"}, "cargo": set()}
    frame = Record(eligible={"h"}, centers={"h": {}})
    proof = dict(erased_tracks=[], erased=[], tables=dict(tracks=dict(freight=dict(blocked=False))))
    monkeypatch.setattr(tables.track_scope, "_links", lambda *a: (actors, peers, assigned))

    def probe():
        return tables._anchors(page, "freight", src, proof, d, cells, frame)

    assert probe() == [0, 0, 200, 100]
    actors["cargo"].add("h")
    assert probe() is None
    actors["cargo"].clear()
    proof["erased_tracks"].append("freight")
    assert probe() is None
    proof["erased_tracks"].clear()
    peers["h"].add("neighbor")
    assert probe() is None
    peers["h"].remove("neighbor")
    d["tables"]["freight"]["line_ids"].append(2)
    assert probe() is None
    d["tables"]["freight"]["line_ids"].pop()
    assert probe() == [0, 0, 200, 100]
    frame.eligible.clear()
    assert probe() is None


@pytest.mark.parametrize("reason", ["alternate", "restricted", "cell_error", "attribute_error"])
def test_failed_raw_reviews_and_ambiguous_frames_never_add(reason):
    page = Record(
        proposal={},
        measurement=dict(targeted=None),
        observation=dict(alternate=None),
        allocation_trace={},
        cell=dict(errors=[]),
        attribute=dict(errors=[]),
    )
    if reason == "alternate":
        page.observation["alternate"] = dict(changes=["moved"])
    if reason == "restricted":
        page.allocation_trace["restricted"] = "partial"
    if reason == "cell_error":
        page.cell["errors"].append("bad")
    if reason == "attribute_error":
        page.attribute["errors"].append("bad")
    assert not tables._eligible(page, dict(alternate_sha256=None))
