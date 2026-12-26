"""Cross-provider, readback and consumer regressions using no private assets."""

import json
from io import BytesIO

import pytest

from scripts.r38_refine import masks, verified_chrome
from scripts.r38_supervision.store import encode, sha
from scripts.r38_v2 import contract as c
from scripts.r38_v2 import coverage, project, readback, reader, release, source
from scripts.r38_v2.claims import Claim


def field():
    out = project.base(None, ["R03"])
    out["region"]["R03"].update(semantic_role="vessel_only", region_kind="route_box")
    return out


def base_target():
    out = field()
    project.apply(out, [], "types_only")
    return project.pack(out, "types_only")


def test_coarse_vocabulary_and_renderer_exclusions():
    assert set(c.KIND_FAMILY) == verified_chrome._FIELD_BOXES
    assert set(c.PLACEMENT) == masks.REGION["caption_placement"]
    assert c.PLACEMENT["top_left"] == c.PLACEMENT["top_center"] == "above"
    assert c.PLACEMENT["inline_left"] == "beside"
    assert set(c.PAGE) == {"aspect_ratio"}
    assert "fill_style" not in c.REGION
    assert not {"carrier_tier", "doc_type"}.intersection(c.CONTROL)
    assert c.TABLES == ("cargo", "freight")


def test_original_boolean_border_is_not_a_weight():
    region = dict.fromkeys(masks.REGION)
    region.update(border_left="dashed", border_right="none")
    edges = dict(left=True, top=None, right=False, bottom=True)
    r = project._region(region, edges)
    assert [r[b] for b in c.BORDERS] == [True, None, False, True]
    with pytest.raises(ValueError, match="Border changed"):
        project._region(region, dict(edges, left=False))


def test_held_scope_and_conservative_reader():
    target = base_target()
    assert target["region_order"] == ["R03"]
    v = target["regions"][0]["values"]
    assert v["role_family"] == "transport" and v["kind_family"] == "field_box"
    assert v["caption_placement"] is None
    assert not list(reader.placement_pairs(dict(scope="types_only", targets=target)))
    assert not any(t["mask"]["used"] for t in target["tables"]["freight"])
    assert coverage.metrics(target)["typed_box"] == 0


@pytest.mark.parametrize("field_to_add", ["x2", "caption_placement", "border_top", "orientation"])
def test_no_implicit_type_to_geometry_grant(field_to_add):
    out = field()
    project.apply(out, [], "types_only")
    out["region"]["R03"][field_to_add] = {
        "x2": 0.9,
        "caption_placement": "above",
        "border_top": True,
        "orientation": "horizontal",
    }[field_to_add]
    with pytest.raises(ValueError):
        project.pack(out, "types_only")


@pytest.mark.parametrize(
    "kind", ["hole", "hidden", "extra", "missing", "permission", "type", "duplicate"]
)
def test_inconsistent_records_fail(kind):
    t = base_target()
    slot = t["regions"][0]
    if kind == "hole":
        slot["values"]["semantic_role"] = "[EMPTY]"
    if kind == "hidden":
        slot["mask"]["region_kind"] = False
    if kind == "extra":
        slot["values"]["banned"] = None
    if kind == "missing":
        t["tables"]["cargo"].pop()
    if kind == "permission":
        t["page"] = masks.token(dict(aspect_ratio=0.8), c.PAGE)
    if kind == "type":
        slot["values"]["role_family"] = "issue"
    if kind == "duplicate":
        t["region_order"] *= 2
        t["regions"] *= 2
    with pytest.raises(ValueError):
        c.validate(t, "types_only")


def change(field, value, rule="witness"):
    return Claim(("region", "R03", field), value, rule, dict(physical=True))


@pytest.mark.parametrize(
    ("h", "value", "accepted"),
    [("x1", 0.2, True), ("x2", 0.7, True), ("y1", 0.6, False), ("y2", 0.2, False)],
)
def test_retire_bounds_only_with_consistent_witness(h, value, accepted):
    out = field()
    out["bounds"]["R03"] = {h: 0.5}
    log = [("geometry", change(h, value, "shared_compartment_wall"))]
    if accepted:
        events = project.apply(out, log, "conditional")
        assert out["bounds"] == {}
        assert events[0]["retired_bound"] == 0.5
        readback._verify_claim(events[0], "conditional")
    else:
        with pytest.raises(ValueError, match="contradicts"):
            project.apply(out, log, "conditional")


@pytest.mark.parametrize(
    ("provider", "key", "value", "scope"),
    [
        ("held", "x1", 0.2, "types_only"),
        ("held", "region_kind", "party_box", "conditional"),
        ("cargo", "semantic_role", "cargo_canvas", "conditional"),
        ("geometry", "x2", None, "conditional"),
        ("printing", "print_present", True, "localized"),
        ("printing", "role_family", "transport", "types_only"),
    ],
)
def test_no_compounding_grants(provider, key, value, scope):
    with pytest.raises(ValueError):
        project.apply(field(), [(provider, change(key, value))], scope)


def test_no_witness_can_support_itself():
    item = ("geometry", change("x1", 0.2))
    with pytest.raises(ValueError, match="Duplicate"):
        project.apply(field(), [item, item], "conditional")
    q = Claim(("control", "has_freight_table"), True, "local_printed_charges_grid", dict(grid=True))
    with pytest.raises(ValueError, match="Detached freight"):
        project.apply(field(), [("controls", q)], "conditional")


def test_placement_mask_and_order():
    out = project.base(None, ["R02", "R01", "R03"])
    for rid, v in (("R01", 0.2), ("R03", 0.6)):
        out["region"][rid].update(
            semantic_role="shipper" if rid == "R01" else "consignee",
            region_kind="party_box",
            x1=0.1,
            y1=v,
            x2=0.6,
            y2=v + 0.2,
        )
    project.apply(out, [], "conditional")
    t = project.pack(out, "conditional")
    assert not any(t["regions"][0]["mask"].values())
    assert len(list(reader.placement_pairs(dict(scope="conditional", targets=t)))) == 2
    assert coverage.metrics(t)["distinct_role_pairs"] == 1


def test_retraction_requires_exact_proof():
    o = field()
    o["table"]["cargo"][2]["x_start"] = 0.4
    q = Claim(
        ("table", "cargo", "2", "x_start"),
        None,
        "competing_column_rules",
        dict(bands=[dict(full_gap=dict(status="multiple_bands"))]),
    )
    event = project.apply(o, [("tables", q)], "conditional")[0]
    assert event["before"] == 0.4 and event["after"] is None
    assert readback._verify_claim(event, "conditional") == q.path
    event["witness"]["bands"][0]["full_gap"]["status"] = "dark_band"
    with pytest.raises(ValueError):
        readback._verify_claim(event, "conditional")


@pytest.mark.parametrize("bad", ["first", "unseen", "end", "reopen", "order"])
def test_no_divider_or_termination_from_missing(bad):
    out = field()
    cols = out["table"]["cargo"]
    cols[0].update(used=True, x_start=0.1)
    if bad == "first":
        cols[0]["header"] = False
    if bad == "unseen":
        cols[1]["body"] = True
    if bad == "end":
        cols[-1]["used"] = False
    if bad == "reopen":
        cols[1]["used"] = False
        cols[2]["used"] = True
    if bad == "order":
        cols[1].update(used=True, x_start=0.08)
    project.apply(out, [], "conditional")
    with pytest.raises(ValueError):
        project.pack(out, "conditional")


def test_stale_payload_and_offsets():
    stream = BytesIO()
    ref = release._append(stream, encode({"x": 1}))
    stream.seek(0)
    assert release._take(stream, ref) == {"x": 1}
    with pytest.raises(ValueError, match="offsets"):
        release._take(stream, ref)
    with pytest.raises(ValueError, match="hash"):
        release._take(BytesIO(encode({"x": 2})), ref)


def test_reader_rejects_mixed_lane_or_unsealed_files(tmp_path):
    record = dict.fromkeys(c.INDEX_FIELDS, "test")
    record.update(
        sha256="0" * 64, page_index=0, logical_index=0, split="train", annotation_lane="development"
    )
    permit = dict(
        protocol=c.PROTOCOL, field_supervision_approved=True, **dict.fromkeys(c.DENIED, False)
    )
    row = dict(
        **record,
        **permit,
        scope="types_only",
        targets=base_target(),
        scope_sha256="b" * 64,
        component_context=None,
        loss_weight=1,
        missing_state="[UNLABELED]",
    )
    payload = encode(row)
    index = encode(
        dict(
            **record,
            training_approved=False,
            trace=dict(sha256=row["scope_sha256"]),
            target=dict(offset=0, length=len(payload), sha256=sha(payload)),
        )
    )
    files = {"index.jsonl": sha(index), "fields.jsonl": sha(payload)}
    summary = encode(dict(**permit, files=files, use="observed_fields_only", counts=dict(pages=1)))
    (tmp_path / "summary.json").write_bytes(summary)
    (tmp_path / "index.jsonl").write_bytes(index)
    (tmp_path / "fields.jsonl").write_bytes(payload)

    def read(lane):
        return list(reader.records(tmp_path, sha(summary), lanes=frozenset({lane})))

    assert read("development") == [row] and read("known_form") == []
    with pytest.raises(ValueError):
        read("validation")
    (tmp_path / "fields.jsonl").write_bytes(payload + b" ")
    with pytest.raises(ValueError):
        read("development")
    (tmp_path / "summary.json").write_bytes(json.dumps({}).encode())
    with pytest.raises(ValueError):
        read("development")


def test_no_overwrite(tmp_path):
    with pytest.raises(ValueError, match="Existing release"):
        release._publish(tmp_path, "build", 1)


@pytest.mark.parametrize(
    "change",
    [
        {"split": "val"},
        {"use": "local"},
        {"annotation_holds": ["hold"]},
        {"annotation_lane": "transfer_reserve"},
        {"measurement": None},
    ],
)
def test_refinement_stays_inside_training_pool(change):
    row = dict(
        split="train",
        use="bill",
        role="F",
        annotation_holds=[],
        annotation_lane="development",
        measurement={},
    )
    assert source.eligible(row)
    assert not source.eligible(row | change)
