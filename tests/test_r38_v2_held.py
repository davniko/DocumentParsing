"""Verify type-only claims while leaving the original cover and every veto intact."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from test_r38_defect_scope import _sample
from test_r38_defect_scope import sample as sample

from scripts.r38_supervision.store import address, encode, sha
from scripts.r38_v2 import held


@pytest.fixture
def cover(sample, monkeypatch):
    p, m, o, row, _, native = sample
    for j, (r, q) in enumerate(zip(p["regions"], m["semantic"]["regions"], strict=True)):
        if r["semantic_role"] == "port_loading":
            r["region_kind"] = q["first"]["region_kind"] = q["second"]["region_kind"] = "route_box"
        r.update(
            ownership_confidence_mask={
                str(i): "proposed" for i in r["static_line_ids"] + r["clerk_line_ids"]
            },
            static_chrome_kind="caption_only",
            caption_placement="top_left",
        )
        q.update(unresolved=False, reasons=[])
        for field in ("fill", "chrome"):
            o["local"][field]["regions"][j]["proof"] = None
    args = _sample(sample, monkeypatch)
    m.update(comparison_derivation=None, rules={"rectangles": []})
    for a in m["semantic"]["spans"]:
        part = dict(kind="entry" if a["native_idx"] == 121 else "fixed", start=0, end=a["end"])
        a["first"] = dict(a["first"], **part, mask="proposed")
        a["second"] = dict(a["second"], **part)
    cell = dict(
        decisions=dict(
            page_role="cover_bl",
            regions=[dict(q["second"], id=q["region_id"]) for q in m["semantic"]["regions"]],
            ownership=[
                dict(native_idx=a["native_idx"], spans=[dict(a["second"])])
                for a in m["semantic"]["spans"]
            ],
        ),
        binding=dict(
            sha256=row["sha256"], page_index=0, proposal_sha256=p["proposal_sha256"], attempt=1
        ),
        call_id=2,
        errors=[],
        training_approved=False,
    )
    m["semantic"]["refs"]["review_sha256"] = sha(encode(cell))
    # Use the synthetic cover's measured rectangles. The actual all-pairs
    # intersection, polygon containment and vote checks still run here.
    own = [r["static_line_ids"] + r["clerk_line_ids"] for r in p["regions"]]
    ext = np.tile(p["deskew_wh"], 2)
    boxes = np.asarray([a.get("box_deskewed", [0] * 4) for a in native["ocr_lines"]])
    base = SimpleNamespace(
        index={r["id"]: j for j, r in enumerate(p["regions"])},
        own=own,
        ids=np.asarray([n for group in own for n in group]),
        owners=np.repeat(np.arange(len(own)), list(map(len, own))),
        extent=ext,
        rects=np.asarray(list(o["screen"]["boxes"].values())) * ext,
        boxes=boxes,
        poly=boxes.copy(),
        centers=(boxes[:, :2] + boxes[:, 2:]) / 2,
    )
    monkeypatch.setattr(held.local_isolation, "_bind", lambda *args: base)
    return SimpleNamespace(
        key=address(row),
        proposal=p,
        measurement=m,
        observation=o,
        manifest=row,
        cell=cell,
        attribute=None,
        native=native,
        index=dict(scope="held", target=None),
        local_index=dict(scope="held", target=None, remaining=sorted(args[-1])),
        local_trace=dict(
            remaining=sorted(args[-1]), proof=dict(cells=args[9]), training_approved=False
        ),
        base=base,
    )


def test_independent_pair_only(cover):
    before = encode((cover.manifest, cover.observation, cover.local_trace))
    result = list(held.claims(cover))
    assert result == list(held.claims(cover))
    assert [(r.path, r.value) for r in result] == [
        (("region", "R07", "semantic_role"), "port_loading"),
        (("region", "R07", "region_kind"), "route_box"),
    ]
    assert result[0].witness == result[1].witness
    proof = result[0].witness
    assert proof["objections"]["instance_fragment"] == ["R03", "R04"]
    assert proof["title_id"] == 120 and proof["entry_ids"] == [121]
    assert b"PRIVATE ENTRY" not in encode(proof) and b"PORT OF LOADING" not in encode(proof)
    assert encode((cover.manifest, cover.observation, cover.local_trace)) == before


@pytest.mark.parametrize(
    "change",
    [
        dict(role="R"),
        dict(use="fixed"),
        dict(split="val"),
        dict(annotation_lane="sparse_review"),
        dict(annotation_holds=["protected"]),
        dict(training_approved=True),
        dict(review_call_id=None),
        dict(logical_index=1),
        dict(target={"issued": True}),
    ],
)
def test_restricted_scope_before_decoding(cover, change):
    cover.manifest.update(change)
    del cover.proposal
    assert not list(held.claims(cover))


@pytest.mark.parametrize(
    "reason",
    ["cropped", "alternate", "retired", "non_ocean", "failed", "exposed", "competing_bill"],
)
def test_whole_page_veto(cover, reason):
    if reason == "cropped":
        cover.manifest["warnings"].append("visual:cropped")
    elif reason == "alternate":
        cover.observation["alternate"] = dict(changes=[{}])
    elif reason == "retired":
        cover.measurement["comparison_derivation"] = {}
    elif reason == "non_ocean":
        cover.proposal["transport"] = "unknown"
    elif reason == "failed":
        cover.cell.update(decisions=None, errors=["invalid"])
    elif reason == "exposed":
        cover.proposal["stratum"] = "exposed"
    else:
        cover.manifest["warnings"].append("packet_competing_bill_values")
    assert not list(held.claims(cover))


@pytest.mark.parametrize(
    "defect", ["wrong_heading", "duplicate", "cut", "pdf", "ocr", "prior", "ownership", "moved"]
)
def test_disputed_or_unlocated_cell_is_never_restored(cover, defect):
    lines = cover.native["ocr_lines"]
    if defect == "wrong_heading":
        lines[120]["text"] = "AMBIGUOUS TITLE"
    elif defect == "duplicate":
        lines[0]["text"] = "PORT OF LOADING"
        cover.measurement["semantic"]["spans"][0]["end"] = len(lines[0]["text"])
        cover.observation["local"]["owners"]["spans"][0]["end"] = len(lines[0]["text"])
    elif defect == "cut":
        cover.base.poly[121, 3] = 351
    elif defect == "pdf":
        cover.measurement["rules"]["rectangles"].append(
            dict(native_centers=[120, 121], all_pdf_corroborated=True, box_px=[40, 300, 360, 390])
        )
    elif defect == "ocr":
        cover.measurement["typography"]["lines"].append(
            dict(native_idx=121, pdf_status="text_disagrees")
        )
    elif defect == "prior":
        cover.cell["binding"]["attempt"] = 2
        digest = sha(encode(cover.cell))
        cover.measurement["semantic"]["refs"]["review_sha256"] = digest
        cover.observation["cell_history"] = dict(
            proposal_sha256=cover.proposal["proposal_sha256"],
            review_sha256=digest,
            attempts=[{}],
            training_approved=False,
            blocked_regions=[],
            blocked_tracks=[],
            withheld_fields={"R07": ["semantic_role"]},
            disputed_spans=[],
            withhold_page_role=False,
            page_role_conflict=False,
        )
        trace = cover.local_trace
        trace["proof"]["cells"]["local_only_reasons"] = sorted(
            trace["proof"]["cells"]["local_only_reasons"] + [held.cell_objections.BLOCK]
        )
        trace["remaining"] = cover.local_index["remaining"] = sorted(
            trace["remaining"] + [held.cell_objections.BLOCK]
        )
    elif defect == "ownership":
        cover.observation["local"]["owners"]["spans"][-1]["layout_supported"] = False
    else:
        cover.base.rects[-1, 0] += 1
    assert not list(held.claims(cover))


def test_closure_can_only_subtract(cover, monkeypatch):
    original = held.local_isolation.isolate

    def conflict(p, m, o, native, excluded):
        assert "R07" not in excluded
        result = original(p, m, o, native, excluded)
        result["blocked_regions"].append("R07")
        result["reasons"]["R07"] = [{"reason": "alignment_changed"}]
        return result

    monkeypatch.setattr(held.local_isolation, "isolate", conflict)
    assert not list(held.claims(cover))


def test_stale_review_and_receipt_rejected(cover):
    cover.local_index["remaining"] = []
    with pytest.raises(ValueError, match="objections"):
        list(held.claims(cover))
    cover.cell["call_id"] += 1
    with pytest.raises(ValueError, match="readings"):
        list(held.claims(cover))


@pytest.mark.parametrize("source", ["role", "ownership", "foreign", "scope"])
def test_original_reader_must_bind_the_same_cell(cover, source):
    decision = cover.cell["decisions"]
    if source == "role":
        decision["regions"][-1]["region_kind"] = "party_box"
    elif source == "ownership":
        decision["ownership"][-1]["spans"][0]["kind"] = "fixed"
    elif source == "foreign":
        decision["ownership"][-1]["native_idx"] = 99
    else:
        cover.proposal["split_binding"]["disposition"] = "protected"
    cover.measurement["semantic"]["refs"]["review_sha256"] = sha(encode(cover.cell))
    with pytest.raises(ValueError, match="held-cover"):
        list(held.claims(cover))


def test_unbounded_prior_omission(cover):
    failed = dict(
        binding=dict(attempt=1),
        call_id=4,
        status="answered",
        errors=["invalid"],
        decisions=None,
        response_sha256="b" * 64,
        previous_attempt=None,
    )
    latest = dict(binding=dict(attempt=2), call_id=5, previous_attempt=failed)
    prior = dict(
        call_id=4,
        response_sha256=failed["response_sha256"],
        missing_reports=1,
        invalid_missing=False,
    )
    o = dict(attribute_history=dict(review_sha256=sha(encode(latest)), attempts=[prior]))
    assert not held._history(o, cover.cell, latest)
    prior["missing_reports"] = 0
    assert held._history(o, cover.cell, latest)
    prior["invalid_missing"] = True
    assert not held._history(o, cover.cell, latest)
    prior["call_id"] += 1
    with pytest.raises(ValueError, match="attribute history"):
        held._history(o, cover.cell, latest)


def test_direct_observation_must_cite_whole_assignment(cover):
    r = cover.proposal["regions"][-1]
    q = cover.measurement["semantic"]["regions"][-1]
    local = cover.observation["local"]
    atoms = local["owners"]["spans"][-2:]
    claim = dict(
        id="R07",
        basis="mixed",
        line_ids=[120, 121],
        static_chrome_kind="caption_only",
        caption_placement="top_left",
    )
    args = r, q, local, -1, atoms, {120: "port_loading"}, {"port_loading": 1}
    decision = dict(regions=[claim])
    assert held._named(*args, decision)
    claim["line_ids"].pop()
    assert held._named(*args, decision) is None
    extra = deepcopy(r)
    extra["static_line_ids"] = []
    assert held._named(extra, *args[1:], None) is None


@pytest.fixture
def duplicate(cover):
    # The first reader named a second canvas at R04. The independent
    # reviewer assigned that panel to the same family as R03 instead.
    cover.observation["screen"]["blocks"] = ["disputed_core"]
    record = cover.measurement["semantic"]["regions"][3]
    record["first"]["semantic_role"] = "cargo_canvas"
    record["second"].update(instance="distinct", peer=None)
    cells = dict(
        page_objections=["unresolved_core/cargo_canvas"],
        independent_primaries=["R01", "R03", "R05", "R06", "R07"],
        blocked_regions=["R02", "R04"],
        unknown_slots=["R04"],
        blockers=[],
        disputed_roles=[],
        disputed_kinds=[],
    )
    return cover, cells


def test_second_canvas_never_grants_a_core_or_competing_role(duplicate):
    page, cells = duplicate
    assert held._duplicate_canvas(page, cells)
    _, seeds, veto = held._localize(page, None, cells)
    assert seeds == {"disputed_core": ["R02", "R04"]}
    assert {"R02", "R03", "R04", "R05", "R06"} <= veto
    assert "R07" not in veto


@pytest.mark.parametrize(
    "defect", ["scope", "different", "unblocked", "other_core", "mixed", "attribute", "agreed"]
)
def test_ambiguous_second_canvas_stays_out(duplicate, defect):
    page, cells = duplicate
    if defect == "scope":
        page.observation["scope"]["blocks"].append("ambiguous")
    elif defect == "different":
        page.manifest["warnings"].append("different_bill_citation")
    elif defect == "unblocked":
        cells["blocked_regions"].remove("R02")
    elif defect == "other_core":
        cells["unknown_slots"].append("R05")
    elif defect == "mixed":
        cells["blockers"].append("instance_fragment")
    elif defect == "attribute":
        page.attribute = {}
    else:
        page.measurement["semantic"]["regions"][3]["second"]["semantic_role"] = "cargo_canvas"
    assert not held._duplicate_canvas(page, cells)
