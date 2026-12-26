"""Synthetic pages, local files and no external side effects."""

from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from scripts.r38_refine import allocation_audit as aa
from scripts.r38_refine import allocation_release as writer
from scripts.r38_refine import masks
from scripts.r38_supervision.store import PARENT, address, code, encode, save, sha


def _token(schema, **values):
    return masks.token({**dict.fromkeys(schema), **values}, schema)


def _records(monkeypatch, *, final=False, has_fill=True):
    key = ("a" * 64, 0)
    row = dict(
        sha256=key[0],
        page_index=key[1],
        logical_index=0,
        pdf_id="P",
        prior_reader_block=False,
        benchmark24_block=False,
        split_group_id="g",
        split="train",
        annotation_lane="development",
        role="F",
        isolation_group_id="h",
        proposal_sha256="b" * 64,
        alternate_sha256=None,
    )
    box = [0.1, 0.2, 0.4, 0.3]
    side = dict(status="observed", weight="thin", span_px=[200, 300], width_px=1, measured_px=100.0)
    other = dict(status="no_supported_rule", weight="none", span_px=[100, 400], peak_continuity=0)
    r = dict(
        id="R01",
        orientation="horizontal",
        region_kind="box",
        semantic_role="shipper",
        box_norm_canonical=box,
        box_norm_raw_vlm=list(box),
        borders=dict(left="thin", top="none"),
        vlm_borders=dict(left=True, top=False),
        ownership_confidence_mask={"0": True},
        edge_details=dict(left=side, top=other),
    )
    p = dict(
        proposal_sha256=row["proposal_sha256"],
        primitive_sha256="c" * 64,
        diagnostics=dict(conflicting_native_ids=[]),
        form_style="full_ruled",
        deskew_wh=[1000, 1000],
        regions=[r],
    )
    page = dict(
        deskew_wh=[1000, 1000],
        raster_sha256="d" * 64,
        effective_dpi=150,
        ocr_lines=[dict(box_deskewed=[101, 202, 399, 299])],
    )
    band = dict(
        query_px=100.0,
        source_status="observed",
        source_weight="thin",
        span_source="original_search",
        span_px=side["span_px"],
        paths=[],
        center_px=100.0,
        status="dark_band",
    )
    space = dict(
        source_status=other["status"],
        source_weight="none",
        span_source="original_search",
        span_px=other["span_px"],
        paths=[],
        center_px=None,
        status="weak_or_open",
        peak_samples=1,
    )
    m = dict(
        ink=dict(probe_height_px=10),
        rules=dict(
            rectangles=[],
            deskewed_bgr_sha256="e" * 64,
            regions=[dict(id="R01", edges=dict(left=band, top=space))],
        ),
        typography=dict(lines=[dict(id="R01", native_idx=0, runs=[dict(object_index=3)])]),
    )
    frame = aa.allocation_support.Frame(
        boxes=dict(R01=box, R02=[0.2, 0.5, 0.8, 0.9], R03=[0.81, 0.5, 0.99, 0.9]),
        eligible=frozenset({"R01"}),
        moved=frozenset({"R02"}),
        requested=frozenset({("R01", "left"), ("R01", "top")}),
        centers=dict(R01=[0.12, 0.24, 0.25, 0.26], R02=[0.3, 0.6, 0.4, 0.7]),
    )
    prior = dict(id="R01", proof=dict(interior_px=[120, 225, 370, 275]))
    o = dict(
        screen=dict(boxes=deepcopy(frame.boxes)),
        local=dict(
            fill=dict(regions=[prior], deskewed_bgr_sha256=m["rules"]["deskewed_bgr_sha256"])
        ),
    )
    data = dict(
        region_order=list(frame.boxes),
        regions=[_token(masks.REGION, x2=0.4, y2=0.3), _token(masks.REGION, x1=0.2)]
        + [_token(masks.REGION) for _ in range(masks.REGION_COUNT - 2)],
        conditioning=_token(masks.CONDITION, has_freight_table=True),
        page=_token(masks.PAGE, aspect_ratio=1.0),
        tables={
            name: [_token(masks.COLUMN) for _ in range(masks.TRACK_COUNT)] for name in masks.TABLES
        },
    )
    data["tables"]["freight"][0] = _token(masks.COLUMN, used=True, x_start=0.2)
    masks.validate(data)
    ds = sha(encode(data))
    t = dict(
        sha256=key[0],
        page_index=key[1],
        parent_target_sha256=ds,
        positions=[
            dict(
                id="R01",
                side="left",
                source="ruled",
                evidence=dict(
                    accepted=True,
                    reason="inverse_band_center",
                    length_px=100,
                    supported_px=95,
                    closed_px=98,
                    profile_center_px=100.0,
                    run_center_px=100.0,
                    source_status="observed",
                    canonical_px=100.0,
                    spread_px=0.0,
                    path_count=0,
                    matching_rectangles=0,
                    reader_shift_px=0.0,
                ),
            ),
            dict(
                id="R01",
                side="top",
                source="open",
                evidence=dict(
                    accepted=True,
                    reason="bounded_whitespace",
                    proof=dict(
                        reader_border=False,
                        line_height_px=10,
                        outermost_owned_px=202.0,
                        margin_px=2.0,
                        peak_samples=0,
                        margin_test_px=[199, 202],
                        span_px=[100, 400],
                        anchor=dict(
                            region_id="R01",
                            native_idx=0,
                            ink_distance_px=2.0,
                            limit_px=10.0,
                            kind="tight_text",
                        ),
                    ),
                ),
            ),
        ],
        controls=dict(
            doc_type=dict(value="SWB", reason="positive", evidence={"printed": True}),
            carrier_tier=dict(value="large_carrier", reason="positive", evidence={"printed": True}),
        ),
        freight=dict(mask_track=True, mask_presence=True, reason="veto"),
        diagnostics={
            "open/bounded_whitespace": 1,
            "ruled/inverse_band_center": 1,
            "open/not_open_proposal": 1,
            "ruled/no_drawn_claim": 1,
        },
        inventory=dict(lower_bound=1, reviewed_count=None),
        fill=None,
    )
    if has_fill:
        f = dict(
            sha256=key[0],
            page_index=key[1],
            proposal_sha256=p["proposal_sha256"],
            issued_sha256=ds,
            alternate_sha256=None,
            primitive_sha256=p["primitive_sha256"],
            raster_sha256=page["raster_sha256"],
            training_approved=False,
            reuse_approved=False,
            scope="conditional_fill_only",
            reason="confirmed",
            counts=dict(candidates=1, confirmed=1, no_opaque_runs=0),
            intervention=dict(
                dpi=150,
                object_indices=[3],
                paper_bgr=[255, 255, 255],
                before_sha256=m["rules"]["deskewed_bgr_sha256"],
                restored_equal=True,
                suppressed_sha256="f" * 64,
            ),
            regions=[
                dict(
                    id="R01",
                    index=0,
                    mask=True,
                    fill_style="none",
                    prior_sha256=sha(encode(prior)),
                    proof=dict(
                        interior_px=[120, 225, 370, 275],
                        pixels=12500,
                        changed_pixels=25,
                        object_indices=[3],
                        native_indices=[0],
                    ),
                )
            ],
        )
        f["observation_sha256"] = sha(encode(f))
        t["fill"] = f
    t.update(
        tint=None,
        strokes=None,
        captions={},
        caption_veto={},
        absence=dict(
            tables={
                name: dict(start=None, reason="unresolved", evidence={}) for name in masks.TABLES
            },
            has_freight_table=None,
        ),
    )
    o["local"]["rules"] = dict(
        regions=[
            dict(id=rid, edges={side: dict(status="unresolved") for side in masks.SIDES})
            for rid in frame.boxes
        ]
    )
    original = deepcopy(t)
    monkeypatch.setattr(
        aa.lanes.allocation_absence, "analyze", lambda *a: deepcopy(original["absence"])
    )
    monkeypatch.setattr(aa.lanes.allocation_captions, "_candidates", lambda *a: [])
    monkeypatch.setattr(aa.lanes.allocation_tint, "_plan", lambda *a: {})
    monkeypatch.setattr(aa.lanes.allocation_strokes, "_plan", lambda *a: [])
    monkeypatch.setattr(
        aa.allocation_inventory, "analyze", lambda *a: deepcopy(original["inventory"])
    )
    monkeypatch.setattr(
        aa.allocation_controls, "analyze", lambda *a: deepcopy(original["controls"])
    )
    monkeypatch.setattr(aa.freight_single, "analyze", lambda *a: deepcopy(original["freight"]))
    monkeypatch.setattr(
        aa.allocation_fill, "_plan", lambda *a: ("scope", {"R01": 0} if has_fill else {})
    )
    monkeypatch.setattr(aa.allocation_support, "prepare", lambda *a: frame)
    s = NS(
        plan=NS(guard=lambda k: None),
        ev=NS(corpus=NS(page=lambda k: page)),
        proposals={key: p},
        attributes={},
    )
    merged = writer.merge(data, frame, t)
    t["drawn"] = aa.allocation_support.drawn(merged, frame, o, t["positions"])
    t["page"] = aa.allocation_page.analyze(merged, frame, None)
    merged["page"] = deepcopy(data["page"])
    for head, value in t["page"]["values"].items():
        writer._add(merged["page"], head, value)
    payload = writer.package(
        row, t, merged, aa.allocation_support.inequalities(merged, frame), final
    )
    return NS(
        s=s,
        row=row,
        p=p,
        m=m,
        o=o,
        data=data,
        trace=t,
        frame=frame,
        payload=payload,
        check=lambda: aa._compare(s, row, m, o, None, data, t, payload, final),
    )


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("fill", [False, True])
def test_conditional_only_and_nonoverlapping_bounds(monkeypatch, final, fill):
    c = _records(monkeypatch, final=final, has_fill=fill)
    before = encode(c.data)
    out = c.check()
    assert encode(c.data) == before
    assert out["regions"][0]["values"]["x1"] == 0.1
    assert out["regions"][0]["mask"]["fill_style"] is fill
    assert out["regions"][0]["mask"]["border_left"] is False
    assert out["conditioning"]["values"]["doc_type"] == "SWB"
    assert out["conditioning"]["values"]["carrier_tier"] == "large_carrier"
    assert out["conditioning"]["values"]["has_freight_table"] is None
    assert all(not any(s["mask"].values()) for s in out["tables"]["freight"])
    assert c.payload["bounds"] == {"R02": {"x2": 0.4, "y1": 0.6, "y2": 0.7}}
    assert c.payload["field_supervision_approved"] is final


@pytest.mark.parametrize(
    "change",
    [
        lambda x: x.update(training_approved=True),
        lambda x: x["drawn"].clear(),
        lambda x: x["drawn"]["R01"].update(top=False),
        lambda x: x["drawn"]["R01"].update(left=1),
        lambda x: x.update(field_supervision_approved=True),
        lambda x: x.update(loss_weight=1),
        lambda x: x.update(transfer_approved=True),
        lambda x: x.update(inventory_approved=True),
        lambda x: x.update(packet_inheritance_approved=True),
        lambda x: x.update(missing_state="[EMPTY]"),
        lambda x: x.update(prior_reader_block=0),
        lambda x: x["bounds"].update(R01={"x1": 0.12}),
        lambda x: x["bounds"]["R02"].update(y1=0.599),
        lambda x: x["targets"]["regions"][0]["values"].update(x1=0.101),
        lambda x: x["targets"]["regions"][0]["mask"].update(border_left=True),
        lambda x: x["targets"]["regions"][1]["mask"].update(x1=1),
        lambda x: x["targets"]["regions"][2].update(_token(masks.REGION, y1=0.5)),
        lambda x: x["targets"]["regions"][-1].update(_token(masks.REGION, semantic_role="[EMPTY]")),
        lambda x: x["targets"]["tables"]["freight"][-1].update(_token(masks.COLUMN, used=True)),
        lambda x: x["targets"]["conditioning"]["values"].update(has_freight_table=True),
        lambda x: x["targets"]["page"]["values"].update(aspect_ratio=1.1),
    ],
)
def test_reject_unexplained_payload_edits(monkeypatch, change):
    c = _records(monkeypatch)
    c.payload = deepcopy(c.payload)
    change(c.payload)
    with pytest.raises(ValueError):
        aa._compare(c.s, c.row, c.m, c.o, None, c.data, c.trace, c.payload, False)


@pytest.mark.parametrize(
    "change",
    [
        lambda t: t["drawn"]["R01"].update(top="open"),
        lambda t: t["drawn"]["R01"].update(left="paired_raster"),
        lambda t: t["absence"]["tables"]["cargo"].update(start=0),
        lambda t: t["absence"].update(has_freight_table=False),
        lambda t: t.update(captions={"R01": {}}),
        lambda t: t.update(caption_veto={"R01": {}}),
        lambda t: t.update(tint={"regions": []}),
        lambda t: t.update(strokes={"regions": []}),
        lambda t: t["positions"].reverse(),
        lambda t: t["positions"].pop(),
        lambda t: t["positions"].append(deepcopy(t["positions"][0])),
        lambda t: t["positions"][0].update(id="R02"),
        lambda t: t["positions"][0].update(id="R03"),
        lambda t: t["positions"][0]["evidence"].update(accepted=1),
        lambda t: t["positions"][0]["evidence"].update(profile_center_px=101.2),
        lambda t: t["positions"][0]["evidence"].update(reader_shift_px=3.0),
        lambda t: t["positions"][0]["evidence"].update(matching_rectangles=1),
        lambda t: t["positions"][1]["evidence"]["proof"]["anchor"].update(native_idx=1),
        lambda t: t["positions"][1]["evidence"]["proof"].update(margin_px=4),
        lambda t: t["positions"][1]["evidence"]["proof"].update(isolated_samples=-1),
        lambda t: t["positions"][1]["evidence"]["proof"].update(transverse_bands=["top"]),
        lambda t: t["diagnostics"].update({"open/bounded_whitespace": 2}),
        lambda t: t["inventory"].update(reviewed_count=3),
        lambda t: t["controls"].update(carrier_tier=dict(value="major")),
        lambda t: t["freight"].update(mask_track=False),
        lambda t: t["fill"].update(training_approved=True),
        lambda t: t["fill"]["regions"][0]["proof"].update(changed_pixels=0),
        lambda t: t["fill"]["regions"][0].update(mask=False),
        lambda t: t["fill"]["intervention"].update(restored_equal=False),
        lambda t: t["fill"]["intervention"].update(object_indices=[6]),
        lambda t: t.update(fill=None),
        lambda t: t.update(parent_target_sha256="f" * 64),
        lambda t: t.update(extra=True),
        lambda t: t["page"]["values"].update(margin_right=0.1),
        lambda t: t["page"]["upper_bounds"].update(margin_bottom=0.1),
        lambda t: t["page"].update(inventory_approved=True),
        lambda t: t["positions"][1]["evidence"]["proof"]["anchor"].update(kind="opposing_text"),
        lambda t: t["positions"][1]["evidence"]["proof"]["anchor"].update(
            facing={"region_id": "R03"}
        ),
    ],
)
def test_reject_resealed_false_evidence(monkeypatch, change):
    c = _records(monkeypatch)
    change(c.trace)
    f = c.trace["fill"]
    if f:
        del f["observation_sha256"]
        f["observation_sha256"] = sha(encode(f))
    c.payload.update(scope_sha256=sha(encode(c.trace)))
    with pytest.raises(ValueError):
        c.check()


def test_large_displacement_needs_independent_rectangle(monkeypatch):
    c = _records(monkeypatch)
    c.p["regions"][0]["box_norm_raw_vlm"][0] = 0.05
    e = c.trace["positions"][0]["evidence"]
    e.update(reader_shift_px=50.0)
    c.payload["scope_sha256"] = sha(encode(c.trace))
    with pytest.raises(ValueError, match="displacement"):
        c.check()
    c.m["rules"]["rectangles"].append(dict(native_centers=[0], box_px=[100.0, 200.0, 400.0, 300.0]))
    e.update(matching_rectangles=1)
    c.payload["scope_sha256"] = sha(encode(c.trace))
    with pytest.raises(ValueError, match="Competing"):
        c.check()
    event = c.trace["positions"][0]
    aa._ruled(
        c.p,
        c.p["regions"][0],
        c.m["rules"]["regions"][0]["edges"]["left"],
        0,
        c.m["rules"]["rectangles"],
        event["evidence"],
    )


class _Report:
    def __init__(self, s):
        self.done = []

    def observe(self, k, p, row, merged, scope):
        self.done.append((k, scope, merged is not None))

    def export(self):
        issued = sum(1 for _, _, active in self.done if active)
        tiers = dict(issued=dict(pages=issued))
        return dict(
            breakdown=dict(eligible=dict(combined=dict(tiers=tiers))), observations=self.done
        )


def _archive(monkeypatch, path, *, final=False, count=1):
    """Run the actual shard writer on a fictitious set, including a held address."""
    c = _records(monkeypatch, final=final, has_fill=False)
    monkeypatch.setattr(aa, "ROOT", path)
    monkeypatch.setattr(writer, "ROOT", path)
    monkeypatch.setattr(aa.audit, "ROOT", path)
    monkeypatch.setattr(aa.bill_coverage, "Report", _Report)
    c.row.update(blocks=[], joint_gaps=[], review_call_id=None, attribute_call_id=None)
    rows = []
    for i in range(count):
        row = dict(c.row, page_index=i)
        c.s.proposals[address(row)] = c.p
        rows.append((row, dict(scope="base"), c.m, c.o, None, c.data))
    rows.insert(1, (dict(c.row, page_index=count), dict(scope="held"), None, None, None, None))
    obs = NS(inputs=NS(s=c.s, pages={address(row): row for row, *_ in rows}))
    root = writer.directory(3, final)

    def observe(s, row, m, o, proof, data):
        t = dict(c.trace, page_index=row["page_index"])
        return t, c.payload["targets"], c.payload["bounds"]

    monkeypatch.setattr(writer, "observe", observe)
    files, counts, routes = writer._process("build", root, obs, iter(rows), final)
    cert = aa.audit.directory(3, final)
    base = path / "base"
    local = path / "local"
    meta = {"files": {}}
    prior = dict(meta, routes=routes)
    att = dict(
        meta,
        parents={
            base.name: save("build", base / "summary.json", encode(meta)),
            local.name: save("build", local / "summary.json", encode(prior)),
        },
    )
    pin = save("build", cert / "summary.json", encode(att))
    monkeypatch.setattr(
        aa.conditional_questions, "_open", lambda *a: (att, obs, base, meta, local, prior)
    )
    monkeypatch.setattr(aa.conditional_questions, "_pages", lambda *a: iter(rows))
    manifest = dict(
        protocol=writer.PROTOCOL,
        selection_sha256=PARENT,
        through=3,
        code=code(*writer.modules()),
        parents={cert.name: pin},
        files=files,
        final=final,
        training_approved=False,
        unrestricted_training=False,
        transfer_certified=False,
        use="conditional_fields_and_bounds" if final else "private_preview",
        counts=counts,
        routes=routes,
    )

    def run(mode="build"):
        raw = encode(manifest)
        (root / "summary.json").write_bytes(raw)
        aa.run(mode, 3, sha(raw), final)

    return root, manifest, run


@pytest.mark.parametrize("final", [False, True])
def test_archive_crosses_shards_and_stays_conditional(monkeypatch, tmp_path, final):
    _, _, run = _archive(monkeypatch, tmp_path, final=final, count=65)
    run()
    run("verify")
    out = json.loads((aa.directory(3, final) / "summary.json").read_bytes())
    assert out["training_approved"] is out["field_supervision_approved"] is False
    assert out["counts"]["routes"] == {"base": 65, "held": 1}
    assert out["counts"]["fields"]["positions"] == 130


@pytest.mark.parametrize(
    "mutation",
    [
        "prior",
        "digest",
        "counts",
        "routes",
        "trailing",
        "offset",
        "held",
        "omission",
        "stray",
        "coverage",
        "bills",
        "protocol",
        "approval",
        "transfer",
        "use",
        "code",
        "through",
        "final",
    ],
)
def test_refuse_resealed_archive_drift(monkeypatch, tmp_path, mutation):
    root, src, run = _archive(monkeypatch, tmp_path)

    def replace(name, contents):
        (root / name).write_bytes(contents)
        src["files"][name] = sha(contents)

    if mutation == "prior":
        src["parents"]["other"] = "a" * 64
    elif mutation == "digest":
        src["files"]["fields/0000.jsonl"] = "0" * 64
    elif mutation == "counts":
        src["counts"]["development"]["positions"] -= 1
    elif mutation == "routes":
        src["routes"] = dict(held=1, local=1)
    elif mutation == "trailing":
        name = "support/0000.jsonl"
        replace(name, (root / name).read_bytes() + b"\n")
    elif mutation in {"offset", "held", "omission"}:
        index = [json.loads(line) for line in (root / "index.jsonl").read_bytes().splitlines()]
        if mutation == "offset":
            index[0]["trace"]["offset"] = 1
        elif mutation == "held":
            index[1]["target"] = index[0]["target"]
        else:
            index.pop()
        replace("index.jsonl", b"".join(map(encode, index)))
    elif mutation == "stray":
        replace("unread.jsonl", b"{}\n")
    elif mutation in {"coverage", "bills"}:
        replace(mutation + ".jsonl", b"{}\n")
    elif mutation == "approval":
        src["training_approved"] = True
    elif mutation == "transfer":
        src["transfer_certified"] = True
    else:
        src[mutation] = {"protocol": "other", "use": "all", "code": {}, "through": 3.0, "final": 0}[
            mutation
        ]
    with pytest.raises(ValueError):
        run()


def test_consumer_sees_only_checked_rows_and_no_stale_hold_payload(monkeypatch, tmp_path):
    root, manifest, _ = _archive(monkeypatch, tmp_path, count=2)
    _, obs, *_ = aa.conditional_questions._open(3, None, False)
    seen = []

    def consumer(row, item, m, o, proof, data, record, support, payload):
        assert address(record) == address(row) and record["scope"] == item["scope"]
        if item["scope"] == "held":
            assert m is o is proof is data is support is payload is None
        else:
            assert address(support) == address(payload) == address(row)
            assert m and o and proof is None and data
        seen.append(row["page_index"])

    def read(fn):
        return aa._audit(obs, aa.conditional_questions._pages(), root, manifest, False, on_page=fn)

    read(consumer)
    assert seen == [0, 2, 1]
    seen.clear()

    def refuse(*args):
        raise RuntimeError("consumer stopped")

    with pytest.raises(RuntimeError, match="consumer stopped"):
        read(refuse)
    path = root / "index.jsonl"
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    rows[-1]["trace"] = rows[0]["trace"]
    raw = b"".join(map(encode, rows))
    path.write_bytes(raw)
    manifest["files"]["index.jsonl"] = sha(raw)
    with pytest.raises(ValueError, match="held-page"):
        read(consumer)
    assert seen == [0]


def _restricted():
    # The source contains an identified fragment and one unrelated rectangle.
    key = "a" * 64, 0
    row = dict.fromkeys(aa.certify._ID, False)
    row.update(sha256=key[0], page_index=key[1], route="review")
    boxes = dict(R01=[0.1, 0.1, 0.2, 0.2], R02=[0.1, 0.3, 0.2, 0.4], R03=[0.1, 0.5, 0.2, 0.6])
    o = dict(screen=dict(boxes=boxes), alternate=None)
    data = dict(
        region_order=list(boxes),
        regions=[_token(masks.REGION) for _ in range(masks.REGION_COUNT)],
        page=_token(masks.PAGE),
        conditioning=_token(masks.CONDITION),
        tables={
            name: [_token(masks.COLUMN) for _ in range(masks.TRACK_COUNT)] for name in masks.TABLES
        },
    )
    role = dict(semantic_role="port_loading", region_kind="route_box")
    data["regions"][2] = _token(
        masks.REGION, **role, **dict(zip(masks.XY, boxes["R03"], strict=True))
    )
    lost = ["R01", "R02"]
    cells = dict(
        blockers=[],
        localized_objections=["instance_fragment"],
        localized_sources={"instance_fragment": lost},
        dependent_regions=lost,
        blocked_regions=lost,
        rectangle_candidates=[
            dict(
                id="R03",
                box=boxes["R03"],
                native_ids=[3],
                atom_indices=[2],
                edges=dict.fromkeys(masks.SIDES, True),
                **role,
            )
        ],
    )
    proof = dict(
        erased=lost,
        erased_tracks=sorted(masks.TABLES),
        issues=["instance_fragment"],
        retired=[],
        masked_role=True,
        cells=cells,
        alternate_sha256=None,
        target_sha256=sha(encode(data)),
    )
    s = NS(plan=NS(guard=lambda k: None))
    t = dict(
        sha256=key[0],
        page_index=key[1],
        parent_target_sha256=sha(encode(data)),
        restricted="localized_objections",
    )
    payload = writer.package(row, t, deepcopy(data), {}, True)

    def check():
        return aa._compare(s, row, None, o, proof, data, t, payload, True)

    return proof, data, t, payload, check


def test_restricted_preserves_every_mask_and_skips_assets():
    _, data, _, payload, check = _restricted()
    assert check() == data and not payload["drawn"] and not payload["bounds"]
    assert sum(sum(c["mask"].values()) for c in data["regions"]) == 6


@pytest.mark.parametrize(
    "damage",
    [
        "proof_flag",
        "empty_flag",
        "proof_sources",
        "different_issue",
        "unmasked_role",
        "partial_track",
        "trace_flag",
        "proof_extra",
        "binary",
        "bound",
        "erased",
        "page",
        "column",
        "extra_field",
        "source_field",
        "missing_field",
        "missing_witness",
        "altered_witness",
        "dependent",
        "typed_box_change",
    ],
)
def test_localized_objection_permits_no_overlay(damage):
    proof, data, t, payload, check = _restricted()
    cells = proof["cells"]
    slots = payload["targets"]["regions"]
    if damage == "proof_flag":
        del cells["localized_objections"]
    elif damage == "empty_flag":
        cells["localized_objections"] = []
    elif damage == "proof_sources":
        cells["localized_sources"] = {}
    elif damage == "different_issue":
        proof["issues"] = []
    elif damage == "unmasked_role":
        proof["masked_role"] = False
    elif damage == "partial_track":
        proof["erased_tracks"].pop()
    elif damage == "trace_flag":
        del t["restricted"]
    elif damage == "proof_extra":
        t["captions"] = {}
    elif damage == "binary":
        payload["drawn"]["R03"] = {"left": True}
    elif damage == "bound":
        payload["bounds"]["R03"] = {"x1": 0.1}
    elif damage == "erased":
        slots[0] = deepcopy(slots[2])
    elif damage == "page":
        payload["targets"]["page"] = _token(masks.PAGE, aspect_ratio=0.8)
    elif damage == "column":
        payload["targets"]["tables"]["freight"][0] = _token(masks.COLUMN, used=True)
    elif damage == "extra_field":
        slots[2]["mask"]["orientation"] = True
        slots[2]["values"]["orientation"] = "horizontal"
    elif damage == "source_field":
        data["regions"][2]["mask"]["orientation"] = True
        data["regions"][2]["values"]["orientation"] = "horizontal"
        proof["target_sha256"] = t["parent_target_sha256"] = sha(encode(data))
        payload["targets"] = deepcopy(data)
    elif damage == "missing_field":
        slots[2]["mask"]["semantic_role"] = False
        slots[2]["values"]["semantic_role"] = None
    elif damage == "missing_witness":
        cells["rectangle_candidates"] = []
    elif damage == "altered_witness":
        cells["rectangle_candidates"][0]["region_kind"] = "party_box"
    elif damage == "dependent":
        cells["dependent_regions"] = ["R01", "R02", "R03"]
    else:
        slots[2]["values"]["y1"] = 0.501
    payload["scope_sha256"] = sha(encode(t))
    with pytest.raises(ValueError):
        check()


def _blind_example():
    from test_r38_defect_scope import _visual_example

    from scripts.r38_refine import defect_scope

    p, o, page, d, owners, claims = _visual_example()
    address_info = dict(sha256="b" * 64, page_index=0, proposal_sha256="a" * 64)
    row = dict(address_info, attribute_call_id=7)
    o.update(address_info, annotation_lane="development")
    p.update(native_ref=address_info, proposal_sha256=address_info["proposal_sha256"])
    m = dict(
        targeted=None,
        semantic=dict(
            regions=[dict(region_id=k, first=g[0], second=g[1]) for k, g in claims.items()],
            spans=[
                dict(native_idx=i, first=dict(region_id=k), second=dict(region_id=k))
                for i, k in owners.items()
            ],
        ),
    )
    d.update(
        tables={name: dict(present=None, region_id=None, groups=None) for name in masks.TABLES},
        has_freight_table=None,
    )
    review = dict(call_id=7, binding=address_info, decisions=d, errors=[], training_approved=False)
    edges = {side: dict(coordinate_mask=True, status="paired_raster") for side in masks.SIDES}
    o["local"] = dict(rules=dict(regions=[dict(id=k, edges=edges) for k in claims]))
    active = {"attribute_fragment", "attribute_missing_regions"}
    visual = defect_scope._visual(p, o, page, d, owners, claims)
    starts, _ = defect_scope._defects(
        claims, d, owners, {k: set() for k in claims}, active, visual=visual
    )
    cells = dict(visual_exclusions=visual, localized_sources=starts)
    w = dict(id="R04", region_index=3, edges={s: ["rules"] for s in masks.SIDES}, native_ids=[3])
    return (p, m, page, review), row, o, cells, active, {"R04": w}


@pytest.mark.parametrize(
    "event",
    [
        "call",
        "missing",
        "new",
        "downgrade",
        "unverified",
        "rule",
        "citation",
        "fragment",
        "stripe",
        "center",
        "digest",
        "envelope",
    ],
)
def test_blind_restriction_requires_an_intact_third_answer_and_physical_walls(event):
    args = _blind_example()
    (_, _, page, review), _, o, cells, _, w = args
    aa.lanes._visual_sources(*args)
    if event == "call":
        review["call_id"] += 1
    elif event == "missing":
        review["decisions"]["missing"] = []
    elif event == "new":
        review["decisions"]["missing"][0]["box_1000"][0] += 1
    elif event == "downgrade":
        review["decisions"]["regions"][0]["basis"] = "fixed"
    elif event == "unverified":
        w["R04"]["edges"]["left"] = ["opens"]
    elif event == "rule":
        o["local"]["rules"]["regions"][3]["edges"]["right"]["coordinate_mask"] = False
    elif event == "citation":
        w["R04"]["native_ids"] = [1]
    elif event == "fragment":
        review["decisions"]["regions"][0]["line_ids"] = []
    elif event == "stripe":
        cells["localized_sources"]["attribute_fragment"].remove("R02")
    elif event == "center":
        page["ocr_lines"][3]["box_deskewed"] = [300, 700, 400, 780]
    elif event == "digest":
        cells["visual_exclusions"]["decision_sha256"] = "0" * 64
    elif event == "envelope":
        cells["visual_exclusions"]["envelopes_px"]["R04"][2] += 1
    with pytest.raises(ValueError):
        aa.lanes._visual_sources(*args)
