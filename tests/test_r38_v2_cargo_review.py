"""Private-data-free checks of the occupied cargo pair exception."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from test_r38_local_isolation import _scene

from scripts.r38_refine import geometry_checks, masks
from scripts.r38_supervision.store import encode, sha
from scripts.r38_v2 import cargo_review as cr


def _receipt():
    return dict(
        case="sample",
        header="R01",
        body="R02",
        control=False,
        visual_check="clear",
        before={r: dict.fromkeys(cr._FIELDS) for r in ("R01", "R02")},
        A=dict(
            answer=dict(layout="single_pair", split="space", heading=[0], body=[1]),
            serial=1,
            request_sha256="1" * 64,
            digest="2" * 64,
        ),
        B=dict(
            answer=dict(
                orange="goods_writing_area",
                blue="goods_heading",
                allocation="both_complete",
                membership="both_exact",
                separator="space",
            ),
            serial=2,
            request_sha256="3" * 64,
            digest="4" * 64,
        ),
        sha256="0" * 64,
        page_index=0,
    )


@pytest.mark.parametrize(
    "key,val",
    [
        ("control", True),
        ("visual_check", "ambiguous_panel"),
        ("visual_check", "unchecked"),
        ("layout", "multiple"),
        ("split", "rule"),
        ("body", []),
        ("heading", [True]),
        ("orange", "compound"),
        ("blue", "unknown"),
        ("membership", "wrong_ids"),
        ("separator", "unknown"),
        ("allocation", "wrong_boundary"),
    ],
)
def test_two_reads_are_required(key, val):
    r = _receipt()
    assert cr._agreement(r) is r["A"]["answer"]
    dst = (
        r
        if key in ("control", "visual_check")
        else r["A"]["answer"]
        if key in r["A"]["answer"]
        else r["B"]["answer"]
    )
    dst[key] = val
    assert cr._agreement(r) is None


def test_sealed_receipt_and_distinct_reads(tmp_path, monkeypatch):
    r = _receipt()
    path = tmp_path / "cargo.jsonl"
    monkeypatch.setattr(cr.review_evidence, "DIRECTORY", tmp_path)
    for count, reuse in ((1, False), (2, False), (1, True)):
        if reuse:
            r["B"]["serial"] = 1
        raw = encode(r) * count
        path.write_bytes(raw)
        monkeypatch.setattr(cr, "DIGEST", sha(raw))
        if count == 1 and not reuse:
            assert cr._load.__wrapped__() == {("0" * 64, 0): r}
            path.write_bytes(raw + b" ")
        with pytest.raises(ValueError):
            cr._load.__wrapped__()


@pytest.fixture
def scene():
    p, m, o, native = _scene(
        [[50, 200, 950, 300], [50, 300, 950, 600], [50, 100, 300, 200]],
        [[420, 215, 570, 230], [160, 325, 360, 360], [90, 115, 200, 145]],
    )
    return geometry_checks.Baseline(native, p), m, o


def _test(scene, split="space"):
    return cr._physical(*scene, ("R01", "R02"), split)


def test_full_pair_or_only_types(scene):
    base, m, _ = scene
    prior = np.copy(base.rects)
    assert _test(scene) == {"grant": "allocation"}
    assert _test(scene, "rule") is None
    assert np.array_equal(prior, base.rects)
    m["rules"]["regions"][1]["edges"]["bottom"]["status"] = "multiple_bands"
    assert _test(scene) == {"grant": "types"}


def test_crop_cannot_override_foreign_ownership(scene):
    base, m, _ = scene
    # Another panel's polygon intrudes even though its center does not.
    base.poly[2, 3] = 210
    with pytest.raises(ValueError, match="Detached physical allocation"):
        _test(scene)
    m["allocation"].update(before=base.summary(base.rects), after=base.summary(base.rects))
    assert _test(scene) is None


def test_objection_at_the_join_is_fatal(scene):
    base, m, o = scene
    base.boxes[1, 1] = 299
    assert not cr._separator(base, [0, 1], m, o, "space")
    base.boxes[1, 1] = 325
    m["rules"]["regions"][0]["edges"]["bottom"]["paths"] = [{}]
    assert _test(scene) is None


def test_only_the_inner_pdf_rule_can_close_the_allocation():
    e = dict(
        status="observed",
        canonical_px=300,
        measured_px=300,
        span_px=[5, 955],
        corroborated_pt=0.5,
        vector_matches=[
            dict(object_id=[1], width_pt=0.5, clipped=False, dashed=False, offset_px=0.25)
        ],
    )
    paths = [
        dict(
            center_px=c, width_pt=0.5, width_px=2, witnesses=[dict(span_px=[5, 955], object_id=[n])]
        )
        for c, n in ((300.25, 1), (307, 2))
    ]
    band = dict(
        status="multiple_bands",
        pdf_status="multiple_declarations",
        paths=paths,
        span_px=[5, 955],
        peak_samples=950,
    )
    assert cr._inner_rule(e, band, 3)
    assert not cr._inner_rule(e, band, 1)
    assert not cr._inner_rule(e, band, 0)
    assert not cr._inner_rule(dict(e, measured_px=301), band, 3)
    assert not cr._inner_rule(e, dict(band, peak_samples=0), 3)
    paths[1]["center_px"] = 301.5
    assert not cr._inner_rule(e, band, 3)
    paths[1]["center_px"] = 307
    paths[1]["witnesses"][0]["object_id"] = [1]
    assert not cr._inner_rule(e, band, 3)
    paths[1]["witnesses"][0]["object_id"] = [2]
    paths[0]["witnesses"][0]["object_id"] = [7]
    assert not cr._inner_rule(e, band, 3)


def _reading(base):
    regions = []
    spans = []
    decisions = []
    for j, r in enumerate(base.regions):
        label = ("cargo_header", "cargo_canvas", "shipper")[j]
        key = r["id"]
        r.update(semantic_role=label, region_kind=label)
        r["table_column_headers"] = [[0]] if j == 0 else []
        r["table_columns_resolved"] = True
        regions.append(
            dict(
                region_id=key,
                first_same_role=[],
                second_same_role=[],
                canonical_slot=j,
                fields=dict.fromkeys(cr.cargo._FIELDS, "matched_proposal"),
                second=dict(instance="primary", peer=None, region_kind=label, semantic_role=label),
            )
        )
        atom = dict(region_id=key, kind="entry" if j == 1 else "fixed")
        spans.append(
            dict(
                native_idx=j,
                first=atom,
                second=atom.copy(),
                placement_status="matched_proposal",
                ownership_status="matched_proposal",
            )
        )
        decisions.append(
            dict(
                id=key,
                line_ids=[j],
                basis="compound" if j == 1 else "fixed",
                static_chrome_kind="cargo_col_hdrs" if j == 0 else None,
            )
        )
    p = dict(regions=base.regions, diagnostics=dict(nonblank_count=3, conflicting_native_ids=[]))
    m = dict(semantic=dict(regions=regions, spans=spans), targeted=None)
    tables = {
        name: dict(region_id=None, line_ids=[], groups=[], present=False) for name in masks.TABLES
    }
    tables["cargo"].update(
        present=True, region_id="R01", line_ids=[0, 1], headings=True, groups=[[0]]
    )
    return SimpleNamespace(
        proposal=p, measurement=m, attribute=dict(decisions=dict(regions=decisions, tables=tables))
    )


@pytest.mark.parametrize(
    "event",
    (
        "duplicate",
        "swapped",
        "foreign",
        "entry_in_header",
        "outside",
        "equipment",
        "uncited",
        "new_peer",
        "wrong_group",
        "another_primary",
        "no_entry",
    ),
)
def test_exact_native_partition_and_separate_actor_vetoes(scene, event):
    base, _, _ = scene
    page = _reading(base)
    a = _receipt()["A"]["answer"]
    pair = ("R01", "R02")
    assert cr._anchors(page, base, pair, a) == dict(heading_id=0, entry_id=1)
    d = page.attribute["decisions"]
    sem = page.measurement["semantic"]
    if event == "duplicate":
        a["body"] = [1, 1]
    elif event == "swapped":
        a.update(heading=[1], body=[0])
    elif event == "foreign":
        a["body"] = [1, 2]
    elif event == "entry_in_header":
        sem["spans"][0]["second"]["kind"] = "entry"
    elif event == "outside":
        d["regions"][2]["line_ids"] = [1]
    elif event == "equipment":
        d["tables"]["container"].update(region_id="R02", present=True, line_ids=[1])
    elif event == "uncited":
        d["tables"]["cargo"]["line_ids"] = [0]
        d["regions"][1]["line_ids"] = []
    elif event == "new_peer":
        sem["regions"][1]["second"]["peer"] = "R03"
    elif event == "wrong_group":
        d["tables"]["cargo"]["groups"] = [[1]]
    elif event == "another_primary":
        sem["regions"][2]["second"]["semantic_role"] = "cargo_canvas"
    elif event == "no_entry":
        sem["spans"][1]["ownership_status"] = "disputed"
    assert cr._anchors(page, base, pair, a) is None


class _Page:
    key = ("0" * 64, 0)


@pytest.mark.parametrize("tier", ("allocation", "types"))
def test_readback_binds_complete_pair_without_overwriting(scene, monkeypatch, tier):
    base, _, o = scene
    page = _Page()
    page.observation = o
    r = _receipt()
    order = list(base.index)
    page.ml = dict(targets=dict(region_order=order))
    targets = dict(
        region_order=order,
        regions=[dict(values=dict.fromkeys(cr._FIELDS)) for _ in order],
        tables=dict(cargo=[dict(values=dict(used=None, x_start=None))]),
        bounds={},
    )
    proof = dict(grant=tier, **cr.review_evidence.receipt(r))
    monkeypatch.setattr(cr, "_load", lambda: {page.key: r})
    monkeypatch.setattr(cr, "_proven", lambda page, row: proof)
    monkeypatch.setattr(cr, "_recheck", lambda page: proof)
    r["before"]["R01"]["region_kind"] = "cargo_header"
    targets["regions"][0]["values"]["region_kind"] = "cargo_header"
    before = deepcopy(targets)
    claims = cr.claims(page, targets)
    assert before == targets and len(claims) == (11 if tier == "allocation" else 3)
    if tier == "allocation":
        targets["bounds"]["R01"] = {"x1": 0}
        with pytest.raises(ValueError, match="bound"):
            cr.claims(page, targets)
        targets["bounds"].clear()
    else:
        assert all(q.path[-1] in cr.cargo._FIELDS for q in claims)
    changed = []
    for q in claims:
        _, rid, f = q.path
        targets["regions"][order.index(rid)]["values"][f] = q.value
        changed.append(
            dict(
                provider="cargo_review",
                path=list(q.path),
                before=None,
                after=q.value,
                witness=proof,
                rule=q.rule,
            )
        )
    for event in changed:
        cr.verify(page, targets, event)
    with pytest.raises(ValueError):
        cr.verify(page, targets, dict(changed[0], witness={}))
    targets["regions"][1]["values"]["semantic_role"] = None
    with pytest.raises(ValueError):
        cr.verify(page, targets, changed[0])


def test_prior_anchor_and_placement_objections_survive():
    pair = {"R01", "R02"}
    p = dict(
        page_role="cover_bl",
        transport="ocean",
        reader_errors=[],
        stratum="known_form",
        proposal_sha256="b" * 64,
    )
    cell = dict(
        status="answered",
        errors=[],
        decisions=dict(page_role="cover_bl"),
        binding=dict(sha256="c" * 64, page_index=0, proposal_sha256=p["proposal_sha256"]),
        call_id=7,
        previous_attempt=None,
    )
    attr = dict(cell, call_id=8, decisions=dict(missing=[]))
    track = dict(
        header_geometry="single_header",
        repetitions=[],
        region_ids=sorted(pair),
        source_warnings=[],
        diagnostics=[],
        source_reasons=[],
        observation_reasons=[],
        attribute_conflicts=["defective_anchor"],
    )
    cells = dict(
        blockers=[],
        unknown_slots=[],
        disputed_roles=[],
        disputed_kinds=[],
        reasons={"R02": ["compound", "dependent_role"]},
    )
    proof = dict(cells=cells, tables=dict(tracks=dict(cargo=track)), alternate_sha256=None)
    o = dict(
        scope=dict(blocks=[], page_role="cover_bl"),
        alternate=None,
        attribute_history=None,
        screen=dict(cardinality=dict(unresolved_instances=[])),
    )
    m = dict(
        semantic=dict(
            page_role=dict(status="matched_proposal"),
            refs=dict(review_sha256=sha(encode(cell)), call_id=7),
        ),
        targeted=None,
        comparison_derivation=None,
    )
    page = SimpleNamespace(
        proposal=p,
        measurement=m,
        observation=o,
        manifest={"warnings": []},
        local_trace=dict(proof=proof),
        cell=cell,
        attribute=attr,
        key=("c" * 64, 0),
    )
    assert cr._unopposed(page, pair)
    for field, warning in [
        ("attribute_conflicts", "reassigned_table_anchor"),
        ("observation_reasons", "entry_in_header"),
        ("diagnostics", "dependent_on_quarantined_anchor"),
    ]:
        track[field].append(warning)
        assert not cr._unopposed(page, pair)
        track[field].pop()
    cells["disputed_roles"] = ["R02"]
    assert not cr._unopposed(page, pair)
    cells["disputed_roles"].clear()
    attr["previous_attempt"] = {"status": "answered"}
    assert not cr._unopposed(page, pair)
