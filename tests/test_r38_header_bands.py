"""No private inputs. Full native heading, PDF, raster and chrome evidence."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
from test_r38_attribute_tables import _review
from test_r38_rule_audit import _sign
from test_r38_secondary_cells import _physical

from scripts.r38_refine import (
    component_scope,
    header_bands,
    local_certificate_audit,
    local_isolation,
    local_targets,
    masks,
    recheck,
    rule_audit,
    verified_columns,
    verified_rules,
)
from scripts.r38_supervision import controls
from scripts.r38_supervision.store import PARENT, address, encode, sha


def _case(name="cargo", *, mode="open", boundary=False, change=None):
    lane = "boundary_review" if boundary else "development"
    (p, m, o, d, page), assets = _review(name, prior=True, mode=mode, lane=lane)
    sem = m["semantic"]
    sem["page_role"]["status"] = "matched_proposal"
    loc = o["local"]
    owners = loc["owners"]
    h = p["regions"][0]
    h.update(
        mixed_line_splits=[],
        ownership_confidence_mask={str(i): "proposed" for i in h["static_line_ids"]},
    )
    sem["regions"][0]["second"]["instance"] = "compound"
    if name != "freight":
        b = p["regions"][1]
        b.update(
            mixed_line_splits=[], ownership_confidence_mask={"3": "proposed"}, clerk_line_ids=[3]
        )
        owner = dict(region_id="R02", kind="entry")
        sem["spans"].append(
            dict(native_idx=3, start=0, end=5, first=owner, second=owner, reasons=[])
        )
        owners["spans"].append(
            dict(owner, native_idx=3, start=0, end=5, semantic_index=3, layout_supported=True)
        )
        x, y, u, v = (510, 200, 590, 220)
        polygon = [[x, y], [u, y], [u, v], [x, v]]
        page["ocr_lines"].append(
            dict(
                native_idx=3,
                detection_index=3,
                text="ENTRY",
                conf=1.0,
                box_raw=[x, y, u, v],
                box_deskewed=[x, y, u, v],
                polygon_raw=polygon,
                raw_box_corners_deskewed=polygon,
            )
        )
        assets["image"][y + 3 : v - 3, x + 4 : u - 4 : 5] = 0
        d["regions"][1].update(basis="entry_only", line_ids=[3])
    for q in sem["regions"]:
        q["fields"] = dict.fromkeys(q["first"], "matched_proposal")
    for s, a in zip(sem["spans"], owners["spans"], strict=True):
        s.update(
            placement_status="matched_proposal",
            ownership_status="matched_proposal",
            proof_indices=[],
        )
        s["first"] = dict(s["first"], mask="proposed")
        a.update(reasons=[], proof_indices=[])
    p.update(diagnostics=dict(conflicting_native_ids=[]))
    if change:
        change(p, m, o, d)
    p["native_ref"]["record_sha256"] = sem["refs"]["native_record_sha256"] = controls._raw_hash(
        page
    )
    _sign(p)
    digest = p["proposal_sha256"]
    for r in (m, m["ink"], m["allocation"], sem["refs"], o):
        r["proposal_sha256"] = digest
    m["rules"] = rule_audit.analyze(page, p, assets["image"], assets["vector"], [])
    m["ink"]["deskewed_bgr_sha256"] = m["rules"]["deskewed_bgr_sha256"]
    m["allocation"]["ink_sha256"] = sha(encode(m["ink"]))
    loc["rules"] = verified_rules.analyze(m, p, page)
    loc["columns"] = verified_columns.analyze(m, p, page, loc["rules"], owners, **assets)
    o.update(
        scope=dict(page_role=p["page_role"]),
        screen=dict(boxes={r["id"]: r["box_norm_canonical"] for r in p["regions"]}),
        alternate=None,
    )
    k = address(o)
    binding = dict(
        sha256=k[0],
        page_index=k[1],
        selection=PARENT,
        raster=p["raster_sha256"],
        proposal_sha256=digest,
    )
    old = dict(
        binding=dict(binding, task="cell_review"),
        call_id=1,
        status="answered",
        errors=[],
        training_approved=False,
        decisions=dict(regions=[dict(r["second"], id=r["region_id"]) for r in sem["regions"]]),
    )
    review = dict(
        binding=dict(binding, task="attribute_review", region_units=recheck.UNITS),
        call_id=2,
        status="answered",
        errors=[],
        training_approved=False,
        decisions=d,
    )
    sem["refs"].update(arm=o["annotation_lane"], call_id=1, review_sha256=sha(encode(old)))
    row = dict(
        binding,
        annotation_lane=o["annotation_lane"],
        training_approved=False,
        route="review",
        source_decision="bill_measured",
        annotation_holds=[],
        review_call_id=1,
        attribute_call_id=2,
        raster_sha256=p["raster_sha256"],
        measurement=dict(sha256=sha(encode(m))),
        observation=dict(sha256=sha(encode(o))),
    )
    lost = set(o["screen"]["boxes"])
    reasons = {key: ["dependent_role"] for key in lost}
    reasons["R01"] = ["compound", "dependent_role", "not_confirmed_primary"]
    cells = dict(
        blockers=[],
        reasons=reasons,
        page_objections=["compound_table_anchor"],
        independent_primaries=[],
        blocked_regions=sorted(lost),
    )
    tracks = {
        n: dict(
            blocked=False,
            attribute_conflicts=[],
            observation_reasons=loc["columns"]["tables"][n]["reasons"],
            measured_fields=0,
        )
        for n in masks.TABLES
    }
    proof = dict(
        cells=cells,
        tables=dict(
            tracks=tracks,
            blocked_tracks=[],
            blocked_regions=[],
            attribute_sha256=sha(encode(review)),
        ),
    )
    sources = NS(
        checks={k: old},
        attributes={k: review},
        ev=NS(corpus=NS(image=lambda _: assets["image"]), vec=NS(get=lambda _: assets["vector"])),
    )
    return p, m, o, row, page, proof, lost, review, sources


@pytest.mark.parametrize(
    "errors,empty", [(["bad_citation"], True), ([], True), (["bad_citation"], False)]
)
def test_reconciled_semantics_do_not_substitute_for_original_direct_read(errors, empty):
    args = _case()
    _, _, _, row, _, proof, lost, _, sources = args
    before = encode(proof)
    cell = sources.checks[address(row)]
    cell["errors"] = errors
    if empty:
        cell["decisions"] = None
    assert header_bands.after(*args) == lost
    assert encode(proof) == before


@pytest.mark.parametrize("name,boundary", [("cargo", False), ("freight", True)])
def test_verified_unit_keeps_original_dispute_and_never_activates_a_track(
    monkeypatch, name, boundary
):
    monkeypatch.setattr(local_isolation, "isolate", _physical)
    args = _case(name, boundary=boundary)
    p, m, o, row, page, proof, lost, review, _ = args
    snapshot = encode([p, m, o, row, page, review])
    prior = proof["cells"]
    reduced = header_bands.after(*args)
    assert reduced == lost - {"R01"}
    assert prior["blocked_regions"] == sorted(lost)
    assert encode([p, m, o, row, page, review]) == snapshot
    assert proof["header_bands"]["prior"] == sorted(lost)
    cells = proof["cells"]
    witness = cells["independent_headings"]["R01"]
    assert witness["groups"] == [[0, 2], [1]]
    assert witness["owner_indices"] == [0, 1, 2]
    assert witness["prior_reasons"] == prior["reasons"]["R01"]
    assert cells["blocked_regions"] == sorted(reduced)
    assert header_bands in local_certificate_audit.modules()
    values = dict.fromkeys(masks.REGION)
    values.update(semantic_role=witness["role"], region_kind=witness["kind"])
    data = dict(
        region_order=sorted(lost),
        regions=[masks.token(values, masks.REGION)]
        + [local_targets.blank(masks.REGION) for _ in range(masks.REGION_COUNT - 1)],
        page=local_targets.blank(masks.PAGE),
        conditioning=local_targets.blank(masks.CONDITION),
        tables={
            name: [local_targets.blank(masks.COLUMN) for _ in range(masks.TRACK_COUNT)]
            for name in masks.TABLES
        },
    )
    before = deepcopy(data)
    header_bands.apply(cells, data)
    label = "cargo_col_hdrs" if name == "cargo" else "freight_col_hdrs"
    before["regions"][0]["values"]["static_chrome_kind"] = label
    before["regions"][0]["mask"]["static_chrome_kind"] = True
    assert before == data
    component_scope.validate(cells, data)
    for bad in (None, "caption_only", "none"):
        altered = deepcopy(data)
        altered["regions"][0]["values"]["static_chrome_kind"] = bad
        altered["regions"][0]["mask"]["static_chrome_kind"] = bad is not None
        with pytest.raises(ValueError):
            component_scope.validate(cells, altered)
    data["tables"][name][0]["mask"]["used"] = True
    with pytest.raises(ValueError):
        component_scope.validate(cells, data)


@pytest.mark.parametrize(
    "damage",
    [
        "earlier_units",
        "new_cell",
        "missing",
        "uncertain",
        "alternative",
        "physical",
        "coupled",
        "blocked",
        "other_placement",
        "group",
        "ownership",
        "variation",
        "peer",
        "kind",
        "unconfirmed_role",
        "chrome",
        "reason",
        "body_contact",
        "authority",
        "uniform",
        "counter",
        "collision",
        "position",
    ],
)
def test_no_release_on_conflicts_or_missing_evidence(monkeypatch, damage):
    def edit(p, m, o, d):
        h = p["regions"][0]
        if damage == "other_placement":
            m["semantic"]["spans"][3]["second"] = dict(region_id="R01", kind="entry")
        elif damage == "group":
            d["tables"]["cargo"]["groups"] = [[0], [1]]
        elif damage == "ownership":
            m["semantic"]["spans"][1]["ownership_status"] = "candidate"
        elif damage == "variation":
            m["variation"]["flags"] = [dict(native_idx=1)]
        elif damage == "peer":
            m["semantic"]["regions"][1]["second"]["peer"] = "R01"
        elif damage == "kind":
            d["regions"][0].update(
                basis="compound", static_chrome_kind=None, caption_placement=None
            )
        elif damage == "unconfirmed_role":
            m["semantic"]["regions"][0]["fields"]["semantic_role"] = "disputed"
        elif damage == "chrome":
            d["regions"][0]["static_chrome_kind"] = "caption_only"
        elif damage == "counter":
            m["variation"]["evidence"] = [dict(native_idx=1, counters=[1])]
        elif damage == "collision":
            p["diagnostics"]["conflicting_native_ids"] = [1]
        elif damage == "position":
            m["semantic"]["spans"][0]["placement_status"] = "candidate"
        elif damage == "authority":
            h["ownership_confidence_mask"]["0"] = "unresolved"

    mode = {"uniform": "blank", "body_contact": "narrow"}.get(damage, "open")
    args = _case(mode=mode, change=edit)
    _, _, o, row, _, proof, lost, review, sources = args
    if damage == "earlier_units":
        del review["binding"]["region_units"]
    elif damage == "new_cell":
        sources.checks[address(row)]["binding"]["region_units"] = recheck.UNITS
    elif damage == "missing":
        review["decisions"]["missing"] = [dict(box_1000=[1, 1, 2, 2], line_ids=[])]
    elif damage == "uncertain":
        review["decisions"]["missing"] = None
    elif damage == "alternative":
        o["alternate"] = dict(changes=[{}])
    elif damage == "blocked":
        proof["tables"]["tracks"]["cargo"]["blocked"] = True
    elif damage == "reason":
        proof["cells"]["reasons"]["R01"].append("foreign")

    def physical(p, m, o, page, excluded):
        assert damage in {"physical", "coupled"}
        return _physical(p, m, o, page, excluded | {"R01" if damage == "physical" else "R03"})

    monkeypatch.setattr(local_isolation, "isolate", physical)
    before = encode(proof)
    assert header_bands.after(*args) == lost and before == encode(proof)


@pytest.mark.parametrize(
    "damage",
    [
        "cell",
        "review",
        "proposal",
        "raster",
        "measurement",
        "observation",
        "pixels",
        "binding",
        "permission",
        "vector",
    ],
)
def test_detached_or_corrupt_evidence_fails_closed(damage):
    args = _case()
    _, _, _, row, _, proof, _, review, sources = args
    if damage == "cell":
        sources.checks[address(row)]["call_id"] += 5
    elif damage == "review":
        review["call_id"] += 5
    elif damage == "proposal":
        review["binding"]["proposal_sha256"] = "0" * 64
    elif damage == "raster":
        review["binding"]["raster"] = "0" * 64
    elif damage == "measurement":
        row["measurement"]["sha256"] = "0" * 64
    elif damage == "observation":
        row["observation"]["sha256"] = "0" * 64
    elif damage == "pixels":
        sources.ev.corpus.image(None)[0, 0] = 0
    elif damage == "binding":
        proof["tables"]["attribute_sha256"] = "0" * 64
    elif damage == "permission":
        row["training_approved"] = True
    elif damage == "vector":
        sources.ev.vec.get(None)["objects"].append({})
    with pytest.raises(ValueError):
        header_bands.after(*args)
