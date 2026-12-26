"""Form-style tests use synthetic imagery and no model, document or network."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest
from test_r38_allocation_controls import _grid
from test_r38_attribute_style import _scene
from test_r38_rule_audit import _sign

from scripts.r38_refine import allocation_style as style
from scripts.r38_refine import masks, verified_rules
from scripts.r38_supervision.store import encode, sha


def _case(label=style._SEMI, *, reviewed=True, paper=True, local=False):
    p, m, o, decision, page = _scene(label, paper=paper)
    p["split_binding"].update(split_group_id="s", isolation_group_id="g")
    _sign(p)
    digest = p["proposal_sha256"]
    for row in (m, m["allocation"], m["ink"], m["rules"], o, *o["local"].values()):
        row["proposal_sha256"] = digest
    m["allocation"]["ink_sha256"] = sha(encode(m["ink"]))
    o["local"]["rules"] = verified_rules.analyze(m, p, page)
    o["local"]["controls"]["blocks"] = []
    binding = p["split_binding"]
    boxes = {r["id"]: r["box_norm_canonical"] for r in p["regions"]}
    anchor = dict(
        sha256=m["sha256"],
        page_index=m["page_index"],
        proposal_sha256=digest,
        annotation_lane=m["annotation_lane"],
        training_approved=False,
    )
    o.update(
        logical_index=p["page_index"],
        pdf_id=p["pdf_id"],
        font=anchor,
        packet=anchor,
        screen=dict(anchor, boxes=boxes, cardinality=dict(unresolved_instances=[])),
        scope=dict(anchor, blocks=[]),
    )
    row = dict(
        anchor,
        **{k: binding[k] for k in ("use", "role", "split", "split_group_id", "isolation_group_id")},
        source_decision="bill_measured",
        raster_sha256=p["raster_sha256"],
        native_record_sha256=p["native_ref"]["record_sha256"],
        alternate_sha256=None,
        annotation_holds=[],
        attribute_call_id=17 if reviewed else None,
        route="review" if local else "measurements",
        blocks=["unknown_types"] if local else [],
        target=None if local else {"file": "base"},
        transfer_approved=False,
    )
    regions = []
    for r in p["regions"]:
        v = dict.fromkeys(masks.REGION)
        v.update(dict(zip(masks.XY, boxes[r["id"]], strict=True)))
        if paper:
            v.update({"border_" + s: "none" for s in masks.SIDES if r["borders"][s] == "none"})
        regions.append(masks.token(v, masks.REGION))
    data = dict(
        region_order=list(boxes),
        regions=regions,
        conditioning=masks.token(dict.fromkeys(masks.CONDITION), masks.CONDITION),
    )
    proof = (
        dict(target_sha256=sha(encode(data)), erased=[], alternate_sha256=None, cells={})
        if local
        else None
    )
    review = None
    if reviewed:
        decision.update(
            has_freight_table=False,
            tables={k: dict(present=False, groups=[]) for k in masks.TABLES},
        )
        review = dict(
            binding=dict(anchor, task="attribute_review"),
            call_id=17,
            errors=[],
            training_approved=False,
            decisions=decision,
        )
    frame = style.allocation_support.Frame(
        boxes=boxes, eligible=frozenset(boxes), requested=frozenset(), centers={}, moved=frozenset()
    )
    return (p, m, o, row, data, proof, review, page), frame


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("reviewed", [False, True])
@pytest.mark.parametrize("label", [style._SEMI, style._OPEN])
def test_direct_and_measured_channels_are_distinct(label, reviewed, local):
    args, frame = _case(label, reviewed=reviewed, local=local)
    before = deepcopy(args)
    out = style.analyze(*args, frame=frame)
    assert args == before
    assert out == json.loads(encode(out)) == style.analyze(*args, frame=frame)
    assert style in style.modules()
    assert out.keys() == {"form_style"}
    answer = out["form_style"]
    assert answer["value"] == label
    assert answer["source"] == ("reader_corroborated" if reviewed else "measured_geometry")
    assert answer["evidence"]["quiet"] == ([8, 5] if label == style._SEMI else [8, 8])
    assert answer["evidence"]["measured"] == ([0, 3] if label == style._SEMI else [0, 0])


def test_nonuniform_open_requires_direct_confirmation_of_all_quiet_geometry():
    args, frame = _case(style._OPEN, paper=False)
    assert style.analyze(*args, frame=frame)["form_style"]["reason"].endswith("blind_open_reading")
    args, frame = _case(style._OPEN, paper=False, reviewed=False)
    assert not style.analyze(*args, frame=frame)


@pytest.mark.parametrize(
    "issue",
    [
        "failed",
        "missing",
        "unknown",
        "direct",
        "cited_other",
        "masked",
        "scope",
        "screen",
        "targeted",
        "alternate",
        "joint",
        "pinned",
        "already",
        "score",
        "uncertain",
        "exclusion",
        "mode",
        "alarm",
        "divider",
        "unknown_track",
        "internal",
        "body_only",
        "column_open_unknown",
        "empty_proof",
        "restricted",
    ],
)
def test_no_unsupported_or_conflicting_style(issue):
    label = style._OPEN if issue in {"score", "mode", "column_open_unknown"} else style._SEMI
    args, frame = _case(label, local=True)
    p, m, o, row, data, proof, review, _ = args
    d = review["decisions"]
    if issue == "failed":
        review.update(decisions=None, errors=["failed"])
    elif issue == "missing":
        d["missing"] = None
    elif issue == "unknown":
        d.update(form_style=None, form_cells=[])
    elif issue == "direct":
        d["form_style"] = style._GRID
    elif issue == "cited_other":
        d["form_cells"] = ["R04"]
    elif issue == "masked":
        p["masks"]["controls"]["form_style"] = "unresolved"
    elif issue == "scope":
        o["scope"]["blocks"] = ["unresolved_transport"]
    elif issue == "screen":
        o["local"]["controls"]["blocks"] = ["borderless_conflict"]
    elif issue == "targeted":
        m["targeted"] = {"regions": [{}]}
    elif issue == "alternate":
        frame = replace(frame, moved=frozenset({"R02"}))
    elif issue == "joint":
        proof["alternate_sha256"] = "pending"
    elif issue == "pinned":
        row["alternate_sha256"] = "prior"
    elif issue == "already":
        data["conditioning"]["values"]["form_style"] = style._GRID
        proof["target_sha256"] = sha(encode(data))
    elif issue == "score":
        m["rules"]["eligible_paths"] = 1
    elif issue == "uncertain":
        d["regions"][1]["basis"] = "compound"
    elif issue == "exclusion":
        frame = replace(frame, eligible=frame.eligible - {"R03"})
    elif issue == "mode":
        m["rules"]["regions"][0]["edges"]["left"]["status"] = "dark_band"
    elif issue == "alarm":
        p["review_reasons"] = ["form_style:borderless_with_measured_rules"]
    elif issue == "divider":
        p["cargo_columns"] = [{"hdr_left_divider": "none", "body_left_divider": "thin"}]
    elif issue == "unknown_track":
        p["cargo_columns"] = None
    elif issue == "internal":
        p["pixel_audit"]["internal_header_rules"] = {"cargo": [1]}
    elif issue == "body_only":
        o["local"]["controls"]["evidence"]["form_style"]["confirmed_dividers"] = [
            ["cargo", 1, "body"]
        ]
    elif issue == "column_open_unknown":
        o["local"]["controls"]["evidence"]["form_style"]["no_divider"] = False
    elif issue == "restricted":
        proof["cells"]["localized_objections"] = ["compound"]
    elif issue == "empty_proof":
        p["reader_evidence"]["form_style"]["observation"] = "   "
    assert not style.analyze(*args, frame=frame)


@pytest.mark.parametrize(
    "fault",
    [
        "split",
        "transfer",
        "hold",
        "source",
        "task",
        "stale",
        "moved",
        "altered",
        "frame",
        "silent",
    ],
)
def test_detached_inputs_raise(fault):
    args, frame = _case(local=True)
    p, _, o, row, data, proof, review, page = args
    if fault == "split":
        row["split"] = "val"
    elif fault == "transfer":
        row["transfer_approved"] = True
    elif fault == "hold":
        row["annotation_holds"] = ["protected"]
    elif fault == "source":
        page["raster_sha256"] = "changed"
    elif fault == "task":
        review["binding"]["task"] = "cell_review"
    elif fault == "stale":
        proof["target_sha256"] = "wrong"
    elif fault == "moved":
        data["regions"][0]["values"]["y2"] = 0.7
        proof["target_sha256"] = sha(encode(data))
    elif fault == "altered":
        o["local"]["rules"]["regions"][0]["edges"]["left"]["status"] = "tampered"
    elif fault == "frame":
        frame = replace(frame, boxes={})
    elif fault == "silent":
        p["regions"][0]["borders"]["bottom"] = "none"
    with pytest.raises(ValueError):
        style.analyze(*args, frame=frame)


def test_open_requires_every_side_and_unerased_coverage():
    args, frame = _case(style._OPEN, reviewed=False)
    frame = replace(frame, eligible=frame.eligible - {"R03"})
    assert not style.analyze(*args, frame=frame)


def test_count_unknown_vertical_edges_against_horizontal_claim():
    args, frame = _case(reviewed=False)
    # Three observed horizontal sides. One uncertain vertical side can
    # only reduce this to 3:1, but a second could reduce it to 3:2.
    p, m, o, _, data, *_ = args
    for j in [0, 1]:
        m["rules"]["regions"][j]["edges"]["left"]["status"] = "insufficient_support"
        profile = style._profile(p, m, o, data, frame.eligible)
        result = style._classify(p, m, o["local"], profile)
        assert bool(result) is (j == 0)


def test_grid_requires_repeated_opposition_each_way(monkeypatch):
    other, _ = _case()
    p, m, o, _, rows = _grid(monkeypatch)
    for i, r in enumerate(p["regions"]):
        m["rules"]["regions"][i]["id"] = r["id"]
        r["borders"] = dict.fromkeys(masks.SIDES, "thin")
        rows[r["id"]]["values"].update({"border_" + s: None for s in masks.SIDES})
    data = dict(region_order=list(rows), regions=list(rows.values()))
    profile = style._profile(p, m, o, data, rows.keys())
    assert profile["shared_x_px"] == profile["shared_y_px"] == [300, 500]
    assert style._classify(p, m, o["local"], profile)[0] == style._GRID
    frame = rows.keys() - set(list(rows)[:5])
    profile = style._profile(p, m, o, data, frame)
    assert not style._classify(other[0], other[1], other[2]["local"], profile)
