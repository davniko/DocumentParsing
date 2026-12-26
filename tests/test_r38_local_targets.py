"""Synthetic local witnesses through conditional assembly, isolation and read-back."""

from collections import Counter
from copy import deepcopy

import pytest
from test_r38_attribute_chrome import _case as _attribute
from test_r38_layout_targets import evidence, put
from test_r38_track_scope import _case as _source

from scripts.r38_refine import cell_scope, layout_targets, masks, track_scope
from scripts.r38_refine import local_targets as lt
from scripts.r38_supervision.store import encode, sha


def _witness(**values):
    return dict(values, masks={k: v is not None for k, v in values.items()})


def _records(**kwargs):
    p, m, o = _source(**kwargs)
    # Bind the physical frame and all upstream receipts to the expanded fixture.
    p["aspect_ratio"] = 0.8
    p["transport"] = "ocean"
    # This fixture demonstrates cell evidence in the absence of a local
    # control citation. Direct control witnesses have a separate fixture.
    p["reader_evidence"]["transport"] = None
    p["masks"]["controls"] = {"transport": "unresolved"}
    del p["proposal_sha256"]
    p["proposal_sha256"] = sha(encode(p))
    local = o["local"]
    for entry in (
        o,
        m,
        o["screen"],
        o["inventory"],
        o["absence"],
        m["semantic"]["refs"],
        m["allocation"],
        local["columns"],
        local["controls"],
    ):
        entry["proposal_sha256"] = p["proposal_sha256"]
    o["font"] = dict(
        base_font_family="Helvetica",
        family_mask=True,
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
    )
    controls = dict(
        aspect_ratio=0.8,
        default_border_weight="thin",
        page_role="cover_bl",
        form_style="full_ruled",
        has_freight_table=True,
    )
    local["controls"].update(controls=controls, masks=dict.fromkeys(controls, True))
    anchors = dict(
        regions=[],
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
    )
    for k in ("rules", "opens", "more", "ends", "paths", "chrome", "fill", "zeros"):
        local.setdefault(k, {})["regions"] = []
    local["owners"] = dict(captions=[])
    for r, q in zip(p["regions"], m["semantic"]["regions"], strict=True):
        rid = r["id"]
        q["fields"] = {
            k: "matched_proposal" if value == q["second"][k] else "disputed"
            for k, value in q["first"].items()
        }
        anchors["regions"].append(dict(id=rid, supported_role=None))
        box = o["screen"]["boxes"][rid]
        for j, k in enumerate(("rules", "opens", "more", "ends", "paths")):
            edges = {
                name: evidence(box[i], "thin") if i == j else evidence()
                for i, name in enumerate(masks.SIDES)
            }
            local[k]["regions"].append(dict(id=rid, edges=edges))
        local["chrome"]["regions"].append(
            dict(
                id=rid, **_witness(static_chrome_kind="caption_only", caption_placement="top_left")
            )
        )
        local["fill"]["regions"].append(dict(id=rid, fill_style="none", mask=True))
        local["zeros"]["regions"].append(
            dict(
                region_id=rid,
                source=None,
                **_witness(n_static_lines_bucket=None, caption_h_norm=None),
            )
        )
        local["owners"]["captions"].append(
            dict(
                region_id=rid,
                source="native",
                **_witness(
                    orientation="horizontal", n_static_lines_bucket="1", caption_h_norm=0.01
                ),
            )
        )
    for span in m["semantic"]["spans"]:
        same = span["first"]["region_id"] == span["second"]["region_id"]
        span["placement_status"] = "matched_proposal" if same else "disputed"
    return p, m, o, dict(role_anchor=anchors)


def _assemble(records, role="cover_bl", alternate=None):
    return lt.assemble(*records, None, None, role, alternate=alternate)


@pytest.mark.parametrize("lane", ["development", "boundary_review"])
@pytest.mark.parametrize("assigned", [False, True])
def test_local_cells_keep_only_independent_heads(lane, assigned):
    p, m, o, _ = records = _records(lane=lane, assigned=assigned)
    before = encode(records)
    cells = cell_scope.analyze(p, m, o, None)
    tracks = track_scope.analyze(p, m, o)
    data = _assemble(records)
    assert data["page"] == masks.token(
        dict(dict.fromkeys(masks.PAGE), aspect_ratio=0.8, base_font_family="Helvetica"), masks.PAGE
    )
    assert data["conditioning"] == masks.token(
        dict(dict.fromkeys(masks.CONDITION), page_role="cover_bl"), masks.CONDITION
    )
    assert set(tracks["blocked_regions"]) == ({"R03", "R04", "R07"} if assigned else {"R03", "R04"})
    assert tracks["blocked_tracks"] == ["freight"]
    assert assigned == ("page_role" in tracks["withheld_conditioning"])
    args = dict(excluded=tracks["blocked_regions"], tracks=tracks["blocked_tracks"])
    output = lt.restrict(data, **args, mask_role=assigned)
    assert output is data
    assert not output["conditioning"]["mask"]["form_style"]
    assert output["region_order"] == [r["id"] for r in p["regions"]]
    for i, slot in enumerate(output["regions"]):
        retained = i < 7 and f"R{i + 1:02d}" not in args["excluded"]
        assert set(slot["mask"].values()) == {retained}
        if not retained:
            assert not any(v is not None for v in slot["values"].values())
    assert len({id(t["values"]) for t in output["regions"]}) == masks.REGION_COUNT
    assert len({id(t["mask"]) for t in output["tables"]["freight"]}) == masks.TRACK_COUNT
    assert "open_region_inventory" in layout_targets.gaps(output)
    track_scope.validate(p, m, o, tracks, output)
    result = lt.validate(
        output, o["screen"]["boxes"], cells, **args, role=None if assigned else "cover_bl"
    )
    n = 4 if assigned else 5
    expected = Counter(
        cells=n,
        known_heads=n * len(masks.REGION),
        typed=n,
        box=n,
        typed_box=n,
        typed_box_print=n,
        complete=n,
    )
    expected.update({"head/" + name: n for name in masks.REGION})
    expected.update(
        {
            "positioned/shipper": 1,
            "positioned/consignee": 1,
            "positioned/cargo_canvas": 1,
            "cargo/starts": 3,
            "cargo/active": 3,
        }
    )
    assert result == expected
    assert encode(records) == before


@pytest.mark.parametrize(
    "change",
    [
        lambda f, c: f.update(family_mask=False),
        lambda f, c: f.update(family_mask=1),
        lambda f, c: f.update(base_font_family=None),
        lambda f, c: f.update(proposal_sha256="stale"),
        lambda f, c: f.update(training_approved=True),
        lambda f, c: c.update(proposal_sha256="stale"),
        lambda f, c: c.update(training_approved=True),
        lambda f, c: c.update(reuse_approved=True),
        lambda f, c: c["masks"].update(aspect_ratio=False),
        lambda f, c: c["masks"].update(aspect_ratio=1),
        lambda f, c: c["controls"].update(aspect_ratio=0.7),
    ],
)
def test_detached_positive_frame_or_font_is_invalid(change):
    records = _records()
    o = records[2]
    change(o["font"], o["local"]["controls"])
    with pytest.raises(ValueError, match="Detached local font or source frame"):
        _assemble(records)


def test_absent_font_and_uncertain_role_are_withheld_without_reader_defaults():
    records = _records()
    records[2]["font"].update(family_mask=False, base_font_family=None)
    data = _assemble(records, role=None)
    assert not any(data["conditioning"]["mask"].values())
    assert data["page"]["mask"] == {k: k == "aspect_ratio" for k in masks.PAGE}


@pytest.mark.parametrize(
    "change",
    [
        lambda m, o, a: a["regions"].pop(),
        lambda m, o, a: a["regions"][1].update(supported_role="shipper"),
        lambda m, o, a: o["screen"]["boxes"].update(R08=[0, 0, 1, 1]),
        lambda m, o, a: o["local"]["rules"]["regions"][0]["edges"]["left"].update(
            coordinate_norm=0.5
        ),
        lambda m, o, a: o["local"]["fill"]["regions"][0].update(mask=False),
        lambda m, o, a: o["local"]["chrome"]["regions"][1]["masks"].update(
            static_chrome_kind=False
        ),
        lambda m, o, a: o["local"]["zeros"]["regions"][0].update(source="measured"),
        lambda m, o, a: m["semantic"]["regions"][1].update(region_id="R01"),
        lambda m, o, a: m["semantic"]["regions"][1]["first"].update(semantic_role="shipper"),
        lambda m, o, a: o["inventory"].update(proposal_sha256="different"),
    ],
)
def test_cell_and_table_bindings_apply_even_before_known_exclusions(change):
    records = _records()
    change(records[1], records[2], records[3]["role_anchor"])
    with pytest.raises(ValueError):
        _assemble(records)


def test_unknown_kinds_roles_and_incomplete_locations_stay_independent():
    _, m, o, _ = records = _records(second="review")
    local = o["local"]
    m["semantic"]["regions"][6]["second"]["region_kind"] = None
    o["screen"]["cardinality"] = lt.cardinality.analyze(m["semantic"])
    local["rules"]["regions"][0]["edges"]["left"] = evidence()
    local["chrome"]["regions"][4].update(_witness(static_chrome_kind=None, caption_placement=None))
    local["fill"]["regions"][5].update(fill_style=None, mask=False)
    m["semantic"]["regions"][1]["fields"]["orientation"] = "disputed"
    d = _assemble(records)
    v = [s["values"] for s in d["regions"]]
    assert v[0]["x1"] is v[0]["border_left"] is None
    assert (
        v[1]["caption_h_norm"] is v[1]["orientation"] is None
        and v[1]["n_static_lines_bucket"] == "1"
    )
    assert v[3]["semantic_role"] is None and v[3]["region_kind"] == "ref_box"
    assert v[6]["semantic_role"] == "document_title" and v[6]["region_kind"] is None
    c = lt.count(d)
    assert (
        c["cells"],
        c["typed"],
        c["box"],
        c["typed_box"],
        c["typed_box_print"],
        c["complete"],
    ) == (7, 5, 6, 4, 3, 1)
    assert c["known_heads"] == 7 * 16 - 9
    assert c["positioned/cargo_canvas"] == 1


def test_verified_unused_tail_and_positive_start_counts_disappear_together():
    records = _records()
    inventory = records[2]["inventory"]["tables"]["cargo"]
    inventory.update(
        candidate_unused=list(range(3, masks.TRACK_COUNT)),
        status="closed_header",
        proof=dict(header_id="R01", cells=[{}, {}, {}]),
    )
    d = _assemble(records)
    counts = lt.count(d)
    assert counts["cargo/active"] == counts["cargo/starts"] == 3
    assert counts["cargo/unused"] == 4 and not counts["container/unused"]
    assert d["tables"]["cargo"][3]["values"]["used"] is False
    assert d["tables"]["container"][3]["values"]["used"] is None
    lt.restrict(d, excluded=[], tracks=["cargo"], mask_role=False)
    assert not any(v for k, v in lt.count(d).items() if k.startswith("cargo/"))
    assert all(t == lt.blank(masks.COLUMN) for t in d["tables"]["cargo"])


@pytest.mark.parametrize(
    ("answer", "existing", "expected"),
    [
        (("mixed", "caption_only", "inline_left"), (None, None), ("caption_only", "inline_left")),
        (
            ("mixed", "caption_only", "top_left"),
            ("caption_only", "inline_left"),
            ("caption_only", None),
        ),
        (("mixed", None, None), ("caption_only", "inline_left"), ("caption_only", "inline_left")),
        (("mixed", None, None), (None, None), (None, None)),
        (("dynamic", None, "inline_left"), ("caption_only", "inline_left"), (None, "inline_left")),
        (("compound", None, None), ("caption_only", "inline_left"), (None, None)),
        (("entry_only", "none", "none"), ("caption_only", "inline_left"), (None, None)),
        (("entry_only", "none", "none"), (None, None), (None, None)),
        (
            ("mixed", "caption_only", "inline_left"),
            ("legal_prose", "inline_left"),
            (None, "inline_left"),
        ),
    ],
)
def test_independent_blind_evidence_and_per_head_veto(answer, existing, expected):
    p, m, o, decision, page = args = _attribute()
    d = decision["regions"][0]
    d.update(basis=answer[0], static_chrome_kind=answer[1], caption_placement=answer[2])
    before = encode(args)
    token = lt.blank(masks.REGION)
    put(
        token,
        static_chrome_kind=existing[0],
        caption_placement=existing[1],
        fill_style="light_tint",
    )
    lt._chrome({"R01": token}, p, m, o, decision, page)
    assert tuple(token["values"][key] for key in lt.PRINT) == expected
    assert {k for k, v in token["mask"].items() if v} == {
        "fill_style",
        *(k for k, v in zip(lt.PRINT, expected, strict=True) if v is not None),
    }
    assert token["values"]["fill_style"] == "light_tint"
    assert encode(args) == before and b"EXAMPLE" not in encode(token)


def _alternate(records):
    p, _, o, _ = records
    boxes = o["screen"]["boxes"]
    revised = deepcopy(boxes)
    revised["R01"][0] = 0.11
    alt = dict(
        geometry=dict(original_boxes=deepcopy(boxes), alternate_boxes=revised, order=list(boxes)),
        changes=[dict(region_id="R01", side="left", edge=evidence(0.11, "hairline"))],
        scope="conditional_physical_alternate",
        training_approved=False,
        reuse_approved=False,
        proposal_sha256=p["proposal_sha256"],
        invalidations=dict(
            regions={"R01": list(lt.PRINT)},
            unless_fill_reconfirmed=["fill_style"],
            if_zero_caption=["n_static_lines_bucket", "caption_h_norm"],
            tables=["cargo"],
            conditioning=["form_style"],
        ),
        fill_recheck=dict(regions=dict(R01=dict(mask=False, fill_style=None))),
    )
    alt["observation_sha256"] = sha(encode(alt))
    return alt


def test_alternate_keeps_independent_source_frame_and_never_introduces_page_summaries():
    p, m, o, _ = records = _records()
    alt = _alternate(records)
    assert _assemble(records, alternate=alt) is None
    local = o["local"]
    local["rules"]["regions"][0]["edges"]["left"] = evidence()
    before = encode([records, alt])
    data = _assemble(records, alternate=alt)
    assert data["page"] == _assemble(records)["page"]
    assert data["region_order"] == list(o["screen"]["boxes"])
    changed = data["regions"][0]["values"]
    assert (changed["x1"], changed["border_left"]) == (0.11, "hairline")
    assert all(changed[k] is None for k in (*lt.PRINT, "fill_style"))
    assert changed["caption_h_norm"] == 0.01
    assert data["regions"][1]["values"]["caption_placement"] == "top_left"
    assert all(t == lt.blank(masks.COLUMN) for t in data["tables"]["cargo"])
    scopes = cell_scope.analyze(p, m, o, None)
    track = track_scope.analyze(p, m, o)
    limits = dict(excluded=track["blocked_regions"], tracks=track["blocked_tracks"] + ["cargo"])
    lt.restrict(data, **limits, mask_role=False)
    track_scope.validate(p, m, o, track, data)
    lt.validate(data, alt["geometry"]["alternate_boxes"], scopes, **limits, role="cover_bl")
    with pytest.raises(ValueError, match="Wrong local geometry"):
        lt.validate(data, o["screen"]["boxes"], scopes, **limits, role="cover_bl")
    assert encode([records, alt]) == before


@pytest.mark.parametrize("event", ["detached", "empty", "wrong_frame", "order"])
def test_unbound_or_reordered_alternate_cannot_silently_replace_a_frame(event):
    rec = _records()
    rec[2]["local"]["rules"]["regions"][0]["edges"]["left"] = evidence()
    alt = _alternate(rec)
    if event == "order":
        alt["geometry"]["order"].reverse()
        del alt["observation_sha256"]
        alt["observation_sha256"] = sha(encode(alt))
        assert _assemble(rec, alternate=alt) is None
        return
    if event == "empty":
        alt["changes"].clear()
    elif event == "wrong_frame":
        alt["geometry"]["original_boxes"]["R01"][0] = 0.15
    else:
        alt["training_approved"] = True
    with pytest.raises(ValueError, match="alternate"):
        _assemble(rec, alternate=alt)


@pytest.mark.parametrize(
    "change",
    [
        lambda d, q: put(d["page"], margin_left=0.1),
        lambda d, q: put(d["page"], default_border_weight="thin"),
        lambda d, q: put(d["conditioning"], has_freight_table=False),
        lambda d, q: put(d["conditioning"], form_style="full_ruled"),
        lambda d, q: put(d["conditioning"], page_role="legal_terms"),
        lambda d, q: put(d["regions"][1], x1=0.12),
        lambda d, q: put(d["regions"][2], fill_style="none"),
        lambda d, q: put(d["tables"]["cargo"][0], used=True),
        lambda d, q: d["region_order"].reverse(),
        lambda d, q: q.update(disputed_kinds=["R01"]),
        lambda d, q: q.update(disputed_roles=["R01"]),
        lambda d, q: q.update(blocked_regions=["R01"]),
        lambda d, q: q.update(blockers=["mis_staged_page"]),
        lambda d, q: q.update(training_approved=True),
        lambda d, q: q.update(reuse_approved=True),
    ],
)
def test_read_back_rejects_reenabled_heads_regions_and_tracks(change):
    p, m, o, _ = records = _records()
    checks = cell_scope.analyze(p, m, o, None)
    limits = dict(excluded=["R03", "R04"], tracks=["cargo", "freight"])
    d = lt.restrict(_assemble(records), **limits, mask_role=True)
    lt.validate(d, o["screen"]["boxes"], checks, **limits, role=None)
    change(d, checks)
    with pytest.raises(ValueError):
        lt.validate(d, o["screen"]["boxes"], checks, **limits, role=None)


@pytest.mark.parametrize(("rid", "name"), [("R08", "cargo"), ("R01", "unregistered")])
def test_invalid_exclusion_is_not_ignored(rid, name):
    p, m, o, _ = records = _records()
    d = _assemble(records)
    original = deepcopy(d)
    args = dict(excluded=[rid], tracks=[name])
    with pytest.raises(ValueError, match="Nonexistent exclusion"):
        lt.restrict(d, **args, mask_role=False)
    assert d == original
    with pytest.raises(ValueError, match="Unsupported page summary"):
        lt.validate(
            d, o["screen"]["boxes"], cell_scope.analyze(p, m, o, None), **args, role="cover_bl"
        )


@pytest.mark.parametrize("reactivate", ["region", "table"])
def test_one_pass_dependencies_survive_the_existence_check(reactivate):
    p, m, o, _ = records = _records()
    d = _assemble(records)
    held = cell_scope.analyze(p, m, o, None)

    def limits():
        return dict(excluded=iter(["R03", "R04"]), tracks=iter(["cargo", "freight"]))

    lt.restrict(d, **limits(), mask_role=False)
    result = lt.validate(d, o["screen"]["boxes"], held, **limits(), role="cover_bl")
    assert result["cells"] == 5 and not result["cargo/active"]
    if reactivate == "region":
        put(d["regions"][3], fill_style="none")
    else:
        put(d["tables"]["cargo"][0], used=True)
    with pytest.raises(ValueError, match=r"Unmasked local exclusion|Reactivated table"):
        lt.validate(d, o["screen"]["boxes"], held, **limits(), role="cover_bl")


def test_runtime_dependencies_and_inventory_order():
    assert {
        lt,
        cell_scope,
        lt.cardinality,
        layout_targets,
        masks,
        lt.attribute_chrome,
        lt.local_certificate,
        lt.relocalized,
    } <= set(lt.modules())
    boxes = dict(
        R01=[0, 0.2, 0.4, 0.5],
        R02=[0.6, 0.1, 1, 1],
        R03=[0, 0.2, 0.3, 0.5],
        R04=[0, 0.2, 0.3, 0.4],
        R05=[0, 0.2, 0.4, 0.5],
    )
    assert lt._order(boxes) == ["R02", "R04", "R03", "R01", "R05"]
