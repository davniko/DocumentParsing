"""Matched cargo types may support separate XY grants on disputed covers."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_r38_cargo_components import _cargo, _case
from test_r38_ml_postflight import _case as _postflight

from scripts.r38_refine import (
    allocation_support,
    local_isolation,
    local_targets,
    masks,
    ml_cargo_boxes,
    ml_postflight_fields,
    ml_projection,
    ml_projection_audit,
)
from scripts.r38_supervision.store import encode, sha


def _observed(p, m, o, d):
    _cargo(p, m, o, d)
    for r in p["regions"]:
        r["reader_id"] = r["id"]
    p["extent_audit"] = dict(polygon_spills=[], polygon_center_outside=[])
    m["typography"] = dict(lines=[])
    for q in m["semantic"]["regions"]:
        q.update(canonical_mask="proposed", first_same_role=[], second_same_role=[])
    for head in ("fill", "chrome"):
        o["local"][head] = dict(regions=[dict(proof={}), dict(proof={})])


@pytest.fixture(scope="module")
def signed():
    return _case(change=_observed)


@pytest.fixture
def packet(signed):
    # Local eligibility was decided by cargo_components. Start at its typed
    # projection with actual synthetic paired spans, pixels and rule readings.
    p, m, o, row, page, proof, lost, review, s = deepcopy(signed)
    row.update(role="F", transfer_approved=False, split=p["split"], use="bill")
    o["screen"]["cardinality"] = dict(unresolved_instances=[])
    row["observation"]["sha256"] = sha(encode(o))
    pair = dict(R01="cargo_header", R02="cargo_canvas")
    proof["cells"].update(cargo_types=pair, blocked_regions=[], reasons={})
    data = masks.validate(
        dict(
            region_order=list(pair),
            regions=[
                masks.token(
                    dict.fromkeys(masks.REGION) | dict(semantic_role=v, region_kind=v),
                    masks.REGION,
                )
                for v in pair.values()
            ]
            + [local_targets.blank(masks.REGION) for _ in range(masks.REGION_COUNT - len(pair))],
            page=local_targets.blank(masks.PAGE),
            conditioning=local_targets.blank(masks.CONDITION),
            tables={
                n: [local_targets.blank(masks.COLUMN) for _ in range(masks.TRACK_COUNT)]
                for n in masks.TABLES
            },
        )
    )
    proof.update(
        erased=[],
        erased_tracks=sorted(masks.TABLES),
        masked_role=True,
        target_sha256=sha(encode(data)),
        cargo_components=dict(
            header="R01",
            body="R02",
            prior=sorted(lost),
            physical=dict(blocked_regions=[], proposal_sha256=p["proposal_sha256"]),
            native_ids=dict(R01=[0, 1, 2], R02=[3]),
            cell_review_sha256=m["semantic"]["refs"]["review_sha256"],
            attribute_review_sha256=sha(encode(review)),
        ),
    )
    frame = allocation_support.Frame(
        deepcopy(o["screen"]["boxes"]), frozenset(), frozenset(), {}, frozenset()
    )
    args = (s, p, m, o, row, data, proof, review, page)
    return SimpleNamespace(
        p=p,
        m=m,
        o=o,
        row=row,
        data=data,
        proof=proof,
        frame=frame,
        s=s,
        review=review,
        call=lambda: ml_cargo_boxes.analyze(*args, frame=frame, merged=data),
    )


def _project(z):
    parent = dict(targets=z.data, bounds={}, drawn={})
    fixture = _postflight()
    e = fixture.extra
    e["boxes"], fixture.diag["box_veto"], fixture.diag["narrow_overlap"] = z.call()
    result = ml_projection.project(parent, e)
    args = (z.row, z.data, z.proof, parent, fixture.support, result, fixture.trace)
    return parent, e, result, args


def test_only_points_on_eligible_typed_components(packet):
    z = packet
    previous = encode((z.data, z.proof, z.m, z.o, z.frame.boxes))
    parent, e, result, args = _project(z)
    assert set(e["boxes"]) == {"R01", "R02"}
    assert not z.frame.centers and not z.frame.eligible
    assert ml_cargo_boxes in ml_projection.modules()
    ml_projection_audit.check_projection(parent, e, result, z.frame)
    totals, _ = ml_postflight_fields.validate(*args)
    assert totals["paired_boxes"] == 2 and totals["new_coordinates"] == 8
    assert previous == encode((z.data, z.proof, z.m, z.o, z.frame.boxes))
    assert not result["drawn"] and not result["bounds"]
    for i, rid in enumerate(z.data["region_order"]):
        ev = e["boxes"][rid]
        assert ev["coordinates"] == dict(zip(masks.XY, z.frame.boxes[rid], strict=True))
        token = result["targets"]["regions"][i]
        assert {k for k, live in token["mask"].items() if live} == {
            "semantic_role",
            "region_kind",
            *masks.XY,
        }
        assert all(v is None for v in result["border_present"][rid].values())


@pytest.mark.parametrize(
    "issue",
    [
        "category",
        "article",
        "ownership",
        "placement",
        "foreign",
        "incoming",
        "cardinality",
        "ambiguous",
        "group",
        "review",
        "unsafe",
        "shared",
        "shift",
        "compartment",
        "visible",
        "different_basis",
    ],
)
def test_no_cross_cell_authority(issue, packet):
    z = packet
    m, o = z.m, z.o
    atom = o["local"]["owners"]["spans"][3]
    span = m["semantic"]["spans"][3]
    q = m["semantic"]["regions"][1]
    if issue == "category":
        q["fields"]["region_kind"] = "disputed"
    if issue == "article":
        span["second"]["kind"] = "fixed"
    if issue == "ownership":
        span["ownership_status"] = "disputed"
    if issue == "placement":
        span["placement_status"] = "disputed"
    if issue == "foreign":
        span["second"]["region_id"] = "R01"
    if issue == "incoming":
        o["local"]["owners"]["captions"][1]["incoming_disputes"] = ["R01"]
    if issue == "cardinality":
        o["screen"]["cardinality"]["unresolved_instances"] = ["R02"]
    if issue == "ambiguous":
        q["canonical_mask"] = "unresolved"
    if issue == "group":
        o["local"]["chrome"]["regions"][1]["proof"]["distinct_group"] = {}
    if issue == "review":
        atom["reasons"] = ["ownership_disputed"]
    if issue == "unsafe":
        m["typography"]["lines"].append(dict(native_idx=3, pdf_status="text_disagrees"))
    if issue == "shared":
        o["local"]["rules"]["regions"][1]["edges"]["bottom"]["proof"]["shared_wall"] = {}
    if issue == "shift":
        z.frame.boxes["R02"][1] -= 0.000001
    if issue == "compartment":
        m["rules"]["rectangles"].append(
            dict(
                native_centers=[3],
                all_pdf_corroborated=True,
                box_px=[100, 170, 900, 600],
                edges={s: dict(status="weak_or_open") for s in masks.SIDES},
            )
        )
    if issue == "visible":
        atom["layout_supported"] = False
    if issue == "different_basis":
        z.review["decisions"]["regions"][1].update(
            basis="dynamic", static_chrome_kind=None, caption_placement=None
        )
        z.proof["tables"]["attribute_sha256"] = sha(encode(z.review))
        z.proof["cargo_components"]["attribute_review_sha256"] = sha(encode(z.review))
    z.row["observation"]["sha256"] = sha(encode(o))
    z.row["measurement"]["sha256"] = sha(encode(m))
    boxes, veto, _ = z.call()
    assert "R02" not in boxes and "R02" in veto
    assert ("R01" in boxes) == (issue not in {"foreign", "shift"})


def test_caption_disagreement_masks_only_header(packet):
    z = packet
    z.review["decisions"]["regions"][0]["caption_placement"] = "top_center"
    z.proof["tables"]["attribute_sha256"] = sha(encode(z.review))
    z.proof["cargo_components"]["attribute_review_sha256"] = sha(encode(z.review))
    assert set(z.call()[0]) == {"R02"}


def test_independent_replay_drops_a_dependency(packet, monkeypatch):
    def replay(base, omitted):
        if omitted == {"R01"}:
            yield "R02", dict(side="top", without_blocked_px=200)

    monkeypatch.setattr(local_isolation, "_alignment", replay)
    assert set(packet.call()[0]) == {"R01"}


@pytest.mark.parametrize(
    "change", ["exposed", "held", "missing_peer", "native", "wrong_hash", "changed_target"]
)
def test_scope_and_detached_inputs_rejected(packet, change):
    z = packet
    if change == "exposed":
        z.p["stratum"] = "exposed"
    if change == "held":
        z.row["annotation_holds"].append("protected")
    if change == "missing_peer":
        z.proof["cells"]["cargo_types"].pop("R02")
    if change == "native":
        z.proof["cargo_components"]["native_ids"]["R01"].pop()
    if change == "wrong_hash":
        z.review["call_id"] += 1
    if change == "changed_target":
        z.data["region_order"].reverse()
    with pytest.raises(ValueError):
        z.call()


@pytest.mark.parametrize("change", ["extra_right", "role", "membership", "receipt", "removed"])
def test_independent_field_audits(packet, change):
    parent, e, result, args = _project(packet)
    ev = e["boxes"]["R01"]["evidence"]
    if change == "extra_right":
        result["targets"]["regions"][0]["values"]["orientation"] = "horizontal"
        result["targets"]["regions"][0]["mask"]["orientation"] = True
    if change == "role":
        ev["cargo_component"]["role"] = "cargo_canvas"
    if change == "membership":
        ev["native_ids"].pop()
    if change == "receipt":
        ev["cargo_component"]["cell_review_sha256"] = "f" * 64
    if change == "removed":
        del ev["cargo_component"]
    if change in {"extra_right", "role"}:
        with pytest.raises(ValueError):
            ml_projection_audit.check_projection(parent, e, result, packet.frame)
    with pytest.raises(ValueError):
        ml_postflight_fields.validate(*args)
