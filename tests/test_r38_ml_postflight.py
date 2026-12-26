"""An offline, self-pinned release fixture. Do not import any producer here."""

import json
from collections import Counter, defaultdict
from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.r38_refine import masks
from scripts.r38_refine import ml_postflight as post
from scripts.r38_refine import ml_postflight_fields as fields
from scripts.r38_supervision.store import PARENT, encode, sha


def _token(schema, **live):
    return masks.token(dict.fromkeys(schema) | live, schema)


def _set(t, h, v):
    t["values"][h] = v
    t["mask"][h] = v is not None


def test_lane_classes_require_distinct_groups_and_separate_covers():
    counts = post._LaneSupport()
    total = Counter()
    for lane, role, groups, present in (
        ("known_form", "F", ["a", "a"], False),
        ("development", "F", ["b"], True),
        ("development", "R", ["b", "c"], False),
    ):
        for group in groups:
            data = _base()
            _set(data["conditioning"], "has_freight_table", present)
            sheet = post._sheet(data, {})
            counts.observe(lane, role, group, sheet)
            total.update(sheet)
    head = "control/has_freight_table"
    q = counts.report(total)
    assert q["development/F"][head]["status"] == q["known_form"][head]["status"] == "single_class"
    assert q["known_form"][head]["classes"]["False"] == dict(
        observations=2, groups=1, largest_group=2
    )
    assert q["development"][head]["status"] == "contrast_depends_on_single_groups"
    assert q["development"]["control/doc_type"]["status"] == "unobserved"
    data = _base()
    _set(data["conditioning"], "has_freight_table", True)
    sheet = post._sheet(data, {})
    counts.observe("development", "F", "d", sheet)
    with pytest.raises(ValueError):
        counts.report(total)
    total.update(sheet)
    assert counts.report(total)["development"][head]["status"] == "multiple_classes_replicated"


def test_lane_contrast_excludes_structural_dividers_and_unknowns():
    q = post._LaneSupport()
    data = _base()
    cols = data["tables"]["cargo"]
    cols[0] = _token(masks.COLUMN, used=True, hdr_left_divider="none")
    cols[1] = _token(masks.COLUMN, used=True, hdr_left_divider="thin")
    for i in range(2, len(cols)):
        cols[i] = _token(
            masks.COLUMN, used=False, hdr_left_divider="[UNUSED]", body_left_divider="[UNUSED]"
        )
    sheet = post._sheet(masks.validate(data), {})
    q.observe("development", "F", "a", sheet)
    out = q.report(sheet)["development"]
    assert "cargo/hdr_left_divider" not in out
    assert out["cargo/internal_hdr_left_divider"]["status"] == "single_class"
    assert out["cargo/internal_hdr_left_divider"]["classes"]["none"]["observations"] == 0
    assert out["cargo/internal_body_left_divider"]["status"] == "unobserved"
    assert "[EMPTY]" not in out["region/semantic_role"]["classes"]
    with pytest.raises(ValueError, match="Invalid lane contrast"):
        q.observe("development", "F", "a", {("control/doc_type", "unknown"): 1})


def _base():
    return dict(
        region_order=["R01"],
        regions=[
            _token(
                masks.REGION,
                x1=0.1,
                x2=0.9,
                y1=0.2,
                y2=0.8,
                semantic_role="document_title",
                region_kind="brand_header",
            )
        ]
        + [_token(masks.REGION) for _ in range(51)],
        conditioning=_token(masks.CONDITION),
        page=_token(masks.PAGE),
        tables={name: [_token(masks.COLUMN) for _ in range(7)] for name in masks.TABLES},
    )


def _case(*, limited=False):
    data = _base()
    row = dict(sha256="a" * 64, page_index=0, role="F", attribute_call_id=3)
    proof = None
    support = dict(
        sha256=row["sha256"],
        page_index=0,
        freight=dict(mask_track=False, mask_presence=False),
        controls={},
        absence=dict(has_freight_table=None),
        drawn={},
    )
    extra = dict(
        font=None,
        boxes={},
        entry={},
        independent={},
        independent_types={},
        tint={},
        rotation={},
        freight=False,
        borders=dict(absent={}, drawn={}, diagnostics={}),
        controls={},
        columns=dict(starts=[], drawn=[], suffix=None),
    )
    diag = dict(
        box_veto={},
        type_veto={},
        narrow_overlap=[],
        freight=dict(reason="restricted_context", accepted=False),
    )
    if limited:
        reason = "localized_objections"
        proof = dict(
            erased=[],
            cells={reason: ["question"]},
            masked_role=True,
            erased_tracks=list(masks.TABLES),
        )
        support = dict(sha256=row["sha256"], page_index=0, restricted=reason)
        extra = {}
        diag = dict(restricted=reason)
    else:
        _set(data["conditioning"], "page_role", "cover_bl")
    support["parent_target_sha256"] = sha(encode(data))
    parent = dict(targets=deepcopy(data), bounds={}, drawn={})
    payload = dict(
        **deepcopy(parent),
        border_present={"R01": dict.fromkeys(masks.SIDES)},
        divider_present={
            name: [dict.fromkeys(masks.DIVIDERS) for _ in range(7)] for name in masks.TABLES
        },
    )
    trace = dict(observations=extra, diagnostics=diag)
    args = (row, data, proof, parent, support, payload, trace)
    return SimpleNamespace(
        args=args,
        extra=extra,
        data=data,
        support=support,
        proof=proof,
        diag=diag,
        parent=parent,
        payload=payload,
        before=parent["targets"],
        after=payload["targets"],
        trace=trace,
        row=row,
    )


def _inspect(c):
    for d in (c.before, c.after, c.data):
        masks.validate(d)
    return fields.validate(*c.args)


def _divider_case():
    c = _case()
    for d in (c.data, c.before, c.after):
        track = d["tables"]["cargo"]
        track[0] = _token(masks.COLUMN, used=True, x_start=0.0, body_left_divider="none")
        track[1] = _token(masks.COLUMN, used=True, body_left_divider="thin")
        track[2] = _token(masks.COLUMN, used=True)
        track[3] = _token(masks.COLUMN, used=True, x_start=0.8)
    _set(c.after["tables"]["cargo"][2], "x_start", 0.6)
    cols = c.extra["columns"]
    cols["starts"].append(
        dict(k=2, x_start=0.6, source="pdf_header_tick", evidence=dict(object_ids=[1]))
    )
    cols["drawn"] = [
        dict(k=2, field="hdr_left_divider", source="pdf_header_tick", evidence=dict(x_start=0.6)),
        dict(
            k=3,
            field="body_left_divider",
            source="paired_raster",
            evidence=dict(x_start=0.8, band_px=[45, 47]),
        ),
    ]
    cols["suffix"] = dict(
        start=4, source="separated_banner", evidence=dict(groups=[[1], [2], [3], [4]])
    )
    for i in range(4, 7):
        c.after["tables"]["cargo"][i] = _token(
            masks.COLUMN, used=False, **dict.fromkeys(masks.DIVIDERS, "[UNUSED]")
        )
    bits = c.payload["divider_present"]["cargo"]
    bits[0]["body_left_divider"] = False
    bits[1]["body_left_divider"] = True
    bits[2]["hdr_left_divider"] = True
    bits[3]["body_left_divider"] = True
    return c


def test_count_categorical_divider_without_imputing_location():
    c = _divider_case()
    original = deepcopy(c.args)
    change, hist = _inspect(c)
    assert c.args == original
    assert change["banner_closures"] == 1 and change["new_cargo_starts"] == 1
    assert hist["cargo/body_left_divider/unlocated/True"] == 1
    assert hist["cargo/body_left_divider/False"] == 1
    assert hist["cargo/body_left_divider/internal/True"] == 2
    assert hist["cargo/body_left_divider/None"] == 4


@pytest.mark.parametrize(
    "event",
    [
        "mismatched_tick",
        "unlocated",
        "duplicate",
        "first",
        "unknown_absent",
        "bad_bool",
        "unused_absent",
        "detach",
        "wrong_scope",
        "extra_bit",
        "bad_suffix",
        "weight",
        "suffix_activation",
        "lost_track",
    ],
)
def test_divider_tampering(event):
    c = _divider_case()
    bits = c.payload["divider_present"]["cargo"]
    columns = c.extra["columns"]
    tick, raster = columns["drawn"]
    if event == "mismatched_tick":
        tick["evidence"]["x_start"] = 0.4
    if event == "unlocated":
        raster["k"] = 1
    if event == "duplicate":
        columns["drawn"].append(tick)
    if event == "first":
        tick["k"] = 0
    if event == "unknown_absent":
        bits[0]["hdr_left_divider"] = False
    if event == "bad_bool":
        bits[1]["body_left_divider"] = 1
    if event == "unused_absent":
        bits[6]["hdr_left_divider"] = False
    if event == "detach":
        columns["drawn"].remove(tick)
    if event == "wrong_scope":
        c.payload["divider_present"]["container"][2]["hdr_left_divider"] = True
    if event == "extra_bit":
        bits[3]["horizontal"] = True
    if event == "bad_suffix":
        columns["suffix"]["start"] = 5
    if event == "weight":
        _set(c.after["tables"]["cargo"][2], "hdr_left_divider", "hairline")
    if event == "suffix_activation":
        c.after["tables"]["cargo"][6] = _token(masks.COLUMN)
    if event == "lost_track":
        bits.pop()
    with pytest.raises(ValueError):
        _inspect(c)


def _sides():
    c = _case()
    for d in (c.data, c.before, c.after):
        _set(d["regions"][0], "border_top", "dashed")
        _set(d["regions"][0], "y2", None)
    _set(c.after["regions"][0], "y2", 0.9)
    c.extra["boxes"]["R01"] = dict(
        source="allocated_region",
        evidence=dict(native_ids=[0], placement_paired=True),
        coordinates=dict(y2=0.9),
    )
    c.parent["bounds"] = {"R01": dict(y2=0.8)}
    c.payload["border_present"]["R01"].update(top=True, right=False, left=True)
    c.payload["drawn"]["R01"] = dict(left=True)
    _set(c.after["regions"][0], "border_right", "none")
    c.extra["borders"]["drawn"]["R01"] = dict(left="cross_section")
    c.extra["borders"]["absent"]["R01"] = dict(
        right=dict(source="clear_cut", reason="no_material_rule")
    )
    return c


def test_positive_absent_unknown_and_protected_bounds():
    c = _sides()
    n, h = _inspect(c)
    assert n["new_coordinates"] == n["binary_drawn"] == n["binary_absent"] == 1
    assert h["border/right/False"] == h["border/bottom/None"] == h["border/top/True"] == 1


@pytest.mark.parametrize(
    "event",
    [
        "addition",
        "new_xy",
        "inactive",
        "foreign",
        "detach",
        "bound",
        "prior",
        "no_side",
        "fake_no",
        "int",
        "empty_owner",
        "double",
        "retract",
        "displaced",
        "overwrite",
    ],
)
def test_side_map_integrity(event):
    c = _sides()
    bits = c.payload["border_present"]["R01"]
    if event == "addition":
        bits["extra"] = True
    if event == "new_xy":
        c.extra["borders"]["drawn"]["R01"]["bottom"] = "cross_section"
        c.payload["drawn"]["R01"]["bottom"] = bits["bottom"] = True
    if event == "inactive":
        bits["bottom"] = False
    if event == "foreign":
        c.payload["border_present"]["R02"] = dict.fromkeys(masks.SIDES)
    if event == "detach":
        c.payload["drawn"].clear()
    if event == "bound":
        c.parent["bounds"]["R01"]["y2"] = 0.99
    if event == "prior":
        c.parent["drawn"]["R01"] = dict(left=True)
    if event == "no_side":
        bits.pop("top")
    if event == "fake_no":
        c.extra["borders"]["absent"]["R01"]["right"]["reason"] = "unknown"
    if event == "int":
        bits["top"] = 1
    if event == "empty_owner":
        c.extra["borders"]["absent"]["R01"] = {}
    if event == "double":
        c.payload["bounds"] = deepcopy(c.parent["bounds"])
    if event == "retract":
        _set(c.after["regions"][0], "border_top", None)
        bits["top"] = None
    if event == "displaced":
        _set(c.after["regions"][0], "y2", 0.95)
    if event == "overwrite":
        _set(c.after["regions"][0], "y1", 0.1)
    with pytest.raises(ValueError):
        _inspect(c)


def test_control_authority():
    c = _case()
    _set(c.after["conditioning"], "doc_type", "MTD")
    ev = dict(attribute_call_id=3, basis="multimodal_title", region="R01", line_ids=[0])
    c.extra["controls"]["doc_type"] = dict(
        value="MTD", source="reader_corroborated", reason="multimodal_title", evidence=ev
    )
    assert _inspect(c)[0]["control/doc_type/reader_corroborated/MTD"] == 1
    ev["attribute_call_id"] = 2
    with pytest.raises(ValueError):
        _inspect(c)
    ev["attribute_call_id"] = 3
    _set(c.after["conditioning"], "doc_type", "HBL")
    c.extra["controls"]["doc_type"]["value"] = "HBL"
    with pytest.raises(ValueError):
        _inspect(c)


@pytest.mark.parametrize(
    "event", ["payload", "note", "table", "side", "scope", "seventh", "role", "lost"]
)
def test_restricted_rectangles(event):
    c = _case(limited=True)
    assert _inspect(c)[0] == {"pages": 1, "restricted": 1}
    if event == "payload":
        _set(c.after["regions"][0], "x1", 0.05)
    if event == "note":
        c.extra["font"] = None
    if event == "table":
        _set(c.after["tables"]["freight"][0], "used", True)
    if event == "side":
        c.payload["border_present"]["R01"]["top"] = False
    if event == "scope":
        c.support["restricted"] = "partial"
    if event == "seventh":
        for d in (c.data, c.before, c.after):
            _set(d["regions"][0], "fill_style", "none")
        c.support["parent_target_sha256"] = sha(encode(c.data))
    if event == "role":
        _set(c.after["conditioning"], "page_role", "cover_bl")
    if event == "lost":
        c.proof["erased"] = ["R01"]
    with pytest.raises(ValueError):
        _inspect(c)


def _one_page(tmp_path, monkeypatch, final, defect=""):
    """Build a minimal chain directly from one explicitly masked observation."""
    monkeypatch.setattr(post, "ROOT", tmp_path)
    sample = _case()
    key = sample.row["sha256"]
    selection = dict(
        sha256=key,
        page_index=0,
        split="train",
        role="F",
        raster_only=False,
        owner=[key, 0],
        use="bill",
        raster_sha256="b" * 64,
        training_approved=False,
    )
    monkeypatch.setattr(post, "primary", lambda: [selection.copy()])
    ids = dict(
        sha256=key,
        page_index=0,
        logical_index=0,
        split="train",
        annotation_lane="development",
        pdf_id="document",
        split_group_id="shipment",
        isolation_group_id="printed_form",
        proposal_sha256="c" * 64,
        prior_reader_block=False,
        benchmark24_block=False,
    )
    member = dict(
        selection,
        **ids,
        transfer_approved=False,
        annotation_holds=[],
        annotation_eligible=True,
        development_eligible=True,
        shipment_boundaries=[],
        isolation_boundaries=[],
    )
    if defect == "protected":
        member["shipment_boundaries"] = ["reserved"]
    row = dict(
        ids,
        role="F",
        use="bill",
        annotation_holds=[],
        raster_sha256=selection["raster_sha256"],
        blocks=[],
        joint_gaps=[],
        source_decision="bill_measured",
        training_approved=final,
        clerk_approved=False,
        transfer_approved=False,
        packet_inheritance_approved=False,
        caption_reuse_approved=False,
        unmasked_training_approved=False,
        unseen_evaluation_approved=False,
        route="joint" if final else "measurements",
    )
    route = row["route"]
    suffix = "-00001"
    base = ("dataset" if final else "preview") + suffix
    cert = ("certificate" if final else "inspection") + suffix
    stamp = ("release" if final else "inspection") + suffix
    audit = ("certificate" if final else "inspection-audit") + suffix
    local, allocation, ml = ("local-" + stamp, "allocation-" + stamp, "ml-" + stamp)
    lc, ac = ("local-" + audit, "allocation-" + audit)
    ext = "extraction" + suffix
    files = defaultdict(dict)
    pins = {}

    def write(folder, name, obj):
        raw = encode(obj)
        path = tmp_path / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        digest = sha(raw)
        files[folder][name] = digest
        return dict(file=name, offset=0, length=len(raw), sha256=digest)

    def publish(name, parents=(), **properties):
        record = dict(
            selection_sha256=PARENT,
            training_approved=False,
            parents={p: pins[p] for p in parents},
            files=files[name],
            **properties,
        )
        pins[name] = write(name, "summary.json", record)["sha256"]

    def grant(level, view):
        payload = dict(
            ids,
            view=view,
            protocol=post._PROTOCOL[level],
            training_approved=view == "joint",
            field_supervision_approved=final,
            loss_weight=1 if final else None,
            missing_state="[UNLABELED]",
            transfer_approved=False,
            unmasked_training_approved=False,
            clerk_approved=False,
            text_reuse_approved=False,
        )
        if level != "base":
            payload.update(packet_inheritance_approved=False, inventory_approved=False)
        return payload

    write("membership", "pages.jsonl", member)
    publish("membership", counts=dict(primary_pages=1))
    publish(ext, ["membership"], use="private_review_only", counts=dict(calls=1))
    census = dict(
        attempted=1,
        eligible=1,
        pairs_required=0,
        pairs_attempted=0,
        lanes=dict(development=1),
        pages=1,
    )
    if defect == "unfinished":
        census["pairs_required"] = 1
    row["target"] = write(
        base, route + "/0000.jsonl", dict(grant("base", route), targets=sample.data)
    )
    rh = write(base, "manifest.jsonl", row)
    source = dict(final=final, through=1)
    publish(
        base,
        [ext],
        **source,
        protocol=post._PROTOCOL["base"],
        census=census,
        use="masked_layout_only" if final else "private_preview",
        unmasked_training_approved=False,
    )
    flags = dict(unrestricted_training=False, transfer_certified=False)
    publish(cert, [base], final=final, **flags, use="scope_integrity_and_coverage_only")
    item = dict(
        ids,
        owner=base,
        parent_row_sha256=rh["sha256"],
        parent_route=route,
        role="F",
        use="bill",
        scope="base",
        target=row["target"],
        trace=None,
        remaining=[],
        training_approved=False,
    )
    link = write(local, "index.jsonl", item)
    support = write(allocation, "support/0000.jsonl", sample.support)
    prior = dict(
        grant("allocation", "conditional_allocation"),
        **sample.parent,
        scope_sha256=support["sha256"],
    )
    target = write(allocation, "fields/0000.jsonl", prior)
    rec = dict(
        ids,
        training_approved=False,
        scope="base",
        parent_sha256=link["sha256"],
        target=target,
        trace=support,
    )
    ah = write(allocation, "index.jsonl", rec)
    evidence = dict(
        sample.trace,
        sha256=key,
        page_index=0,
        training_approved=False,
        parent_target_sha256=target["sha256"],
        parent_support_sha256=support["sha256"],
    )
    if defect == "swapped":
        evidence["parent_support_sha256"] = target["sha256"]
    ev = write(ml, "evidence/0000.jsonl", evidence)
    payload = dict(
        grant("ml", "conditional_fields"),
        **sample.payload,
        scope_sha256=ev["sha256"],
        joint_conditioning_approved=False,
    )
    if defect == "authorization":
        payload["training_approved"] = True
    if defect == "weight":
        payload["loss_weight"] = True
    if defect == "stale_target":
        payload["scope_sha256"] = target["sha256"]
    if defect == "different":
        _set(payload["targets"]["page"], "aspect_ratio", 0.75)
    if defect == "reused":
        payload["text_reuse_approved"] = True
    ref = write(ml, "fields/0000.jsonl", payload)
    index = dict(rec, parent_sha256=ah["sha256"], trace=ev, target=ref)
    if defect == "detached":
        index["split"] = "val"
    if defect == "bool_index":
        index["page_index"] = False
    if defect == "bad_length":
        ref["length"] -= 1
    if defect == "extra_file":
        write(ml, "fields/0001.jsonl", payload)
    write(ml, "index.jsonl", index)

    issued = dict(pages=1, bill_starts=1, riders=0, terms=0, bills_touched=1, isolation_groups=1)
    cell_counts = dict(
        cells=1,
        proposed=1,
        box=1,
        typed=1,
        typed_box=1,
        typed_box_print=0,
        complete=0,
        known_heads=6,
    )
    combined = dict(tiers=dict(issued=issued), cells=cell_counts)
    actual = {
        "region/" + k: v for k, v in sample.data["regions"][0]["values"].items() if v is not None
    }
    actual["control/page_role"] = "cover_bl"
    fields_by_name = {}
    for name, spec in post._METRICS.items():
        f = fields_by_name[name] = dict(supported=int(name in actual))
        if classes := post._classes(spec):
            f["class_histogram"] = {v: int(actual.get(name) == v) for v in classes}
    coverage = {k: deepcopy(fields_by_name[k]) for k in post._SCALARS}
    for k in ("box", "typed", "typed_box", "typed_box_print", "complete", "known_heads"):
        fields_by_name["region/" + k]["supported"] = cell_counts[k]
    if defect == "class_count":
        fields_by_name["control/page_role"]["class_histogram"]["cover_bl"] = 2
    section = dict(
        proposed=dict(total=1),
        active=dict(total=1),
        supplementary_drawn=dict(total=0),
        pages=1,
        fields=fields_by_name,
    )
    for level, name in (("ml", ml), ("allocation", allocation), ("local", local)):
        write(
            name,
            "bills.jsonl",
            dict(
                training_approved=False,
                transfer_approved=False,
                breakdown=dict(eligible=dict(combined=combined)),
            ),
        )
        write(
            name,
            "coverage.jsonl",
            dict(training_approved=False, breakdown=dict(all=dict(fields=coverage))),
        )
        write(
            ml,
            "richness_" + level + ".jsonl",
            dict(
                training_approved=False,
                breakdown=dict.fromkeys(("all", "base", "F", "F/base"), section),
            ),
        )
    shared = dict(source, **flags)
    routes = dict(base=1)
    for name, certificate, level, key, usage, parents in (
        (local, lc, "local", "local_counts", "conditional_cells_only", [cert, base]),
        (allocation, ac, "allocation", "fields", "conditional_fields_and_bounds", [lc]),
    ):
        protocol = post._PROTOCOL[level]
        publish(
            name,
            parents,
            **shared,
            protocol=protocol,
            routes=routes,
            counts=dict(all=dict(pages=1)),
            use=usage if final else "private_preview",
        )
        publish(
            certificate,
            [name, *parents],
            **shared,
            protocol=protocol,
            field_supervision_approved=False,
            use=level + "_scope_integrity_only",
            counts=dict(routes=routes, issued=issued, **{key: dict(pages=1)}),
        )
    delta = dict(
        pages=1,
        new_boxes=0,
        independent_boxes=0,
        independent_types=0,
        new_cargo_starts=0,
        banner_closures=0,
        narrow_overlap=0,
        entry_only=0,
        ccw_sidebar=0,
        ccw_height=0,
        freight_negative=0,
        binary_absent=0,
        binary_drawn=0,
    )
    delta["freight/restricted_context"] = 1
    totals = {k: dict(delta) for k in ("all", "F", "base", "development", "train")}
    if defect == "lane_count":
        totals["development"]["pages"] = 2
    publish(
        ml,
        [ac],
        **shared,
        protocol=post._PROTOCOL["ml"],
        code=post.code(masks, post.reader_schema),
        routes=routes,
        counts=totals,
        use="masked_learning_fields" if final else "private_preview",
        joint_conditioning_approved=False,
    )
    return pins[ml], tmp_path / ml


@pytest.mark.parametrize("final", [True, False])
def test_round_trip_no_new_approval(tmp_path, monkeypatch, final):
    digest, source = _one_page(tmp_path, monkeypatch, final)
    pin = post.run("build", 1, digest, final)
    assert post.run("verify", 1, digest, final) == pin
    path = post.directory(1, final) / "summary.json"
    assert sha(path.read_bytes()) == pin
    r = json.loads(path.read_bytes())
    assert r["parents"][source.name] == digest
    assert not r["training_approved"] and not r["field_supervision_approved"]
    assert r["counts"]["controls"]["page_role"] == dict(
        cover_bl=1, masked=0, legal_terms=0, continuation_rider=0, hybrid_rider=0
    )
    assert r["counts"]["routes"] == {"base": 1}
    assert fields in post.modules()
    path.write_bytes(b"{}\n")
    with pytest.raises(ValueError):
        post.run("verify", 1, digest, final)


@pytest.mark.parametrize(
    "event",
    [
        "protected",
        "detached",
        "swapped",
        "stale_target",
        "authorization",
        "weight",
        "reused",
        "bool_index",
        "different",
        "unfinished",
        "bad_length",
        "extra_file",
        "class_count",
        "lane_count",
    ],
)
def test_repinned_inconsistent_publication_is_rejected(tmp_path, monkeypatch, event):
    digest, _ = _one_page(tmp_path, monkeypatch, True, event)
    with pytest.raises(ValueError):
        post.run("build", 1, digest, True)
    assert not post.directory(1, True).exists()


@pytest.mark.parametrize("event", ["stray", "symlink", "badpin", "changed", "stale_ancestor"])
def test_stale_or_unlisted_data(tmp_path, monkeypatch, event):
    digest, path = _one_page(tmp_path, monkeypatch, False)
    if event == "badpin":
        digest = "0" * 64
    elif event == "changed":
        (path / "fields" / "0000.jsonl").write_bytes(b"{}\n")
    elif event == "stale_ancestor":
        (tmp_path / "local-inspection-00001" / "summary.json").write_bytes(b"{}\n")
    elif event == "symlink":
        (path / "alias").symlink_to(path / "index.jsonl")
    else:
        (path / "extra").touch()
    with pytest.raises(ValueError):
        post.run("build", 1, digest, False)


def test_archive_rejects_noncanonical_rows_and_orphans(tmp_path):
    p = tmp_path / "fields"
    p.mkdir()
    raw = encode(dict(page=1))
    (p / "0000.jsonl").write_bytes(raw + raw)
    (tmp_path / "summary.json").touch()
    f = "fields/0000.jsonl"
    archive = post._Archive(tmp_path, dict(files={f: sha(raw + raw)}))
    ref = dict(file=f, offset=0, length=len(raw), sha256=sha(raw))
    assert archive.pop("fields", ref, 0) == dict(page=1)
    with pytest.raises(ValueError, match="Unindexed"):
        archive.close()
    with pytest.raises(ValueError, match="Noncanonical"):
        post._decode(b'{"a":1,"a":2}\n')


def test_geometry_and_reader_style_witnesses_are_separate():
    c = _case()
    _set(c.after["conditioning"], "form_style", "full_ruled")
    w = dict(
        value="full_ruled",
        source="measured_geometry",
        reason="majority_two_axis_walls",
        evidence=dict(region_count=1, direct_cells=[], eligible=["R01"]),
    )
    c.extra["controls"]["form_style"] = w
    assert _inspect(c)[0]["control/form_style/measured_geometry/full_ruled"] == 1
    w["source"] = "reader_corroborated"
    with pytest.raises(ValueError):
        _inspect(c)
    w["evidence"]["direct_cells"] = ["R01"]
    assert _inspect(c)[0]["control/form_style/reader_corroborated/full_ruled"] == 1


@pytest.mark.parametrize(
    "event", ["mismatched_basis", "vote", "foreign_cell", "wrong_label", "fake_ink"]
)
def test_visible_title_with_independent_evidence(event):
    c = _case()
    _set(c.after["conditioning"], "doc_type", "SWB")
    evidence = dict(
        region="R01",
        lines=[dict(changed_pixels=9)],
        attribute_call_id=3,
        original_citations=[0],
        attribute_agreement=None,
    )
    w = dict(
        value="SWB",
        source="visible_declaration",
        reason="visible_transport_title",
        evidence=evidence,
    )
    c.extra["controls"]["doc_type"] = w
    assert _inspect(c)[0]["control/doc_type/visible_declaration/SWB"] == 1
    if event == "mismatched_basis":
        w["reason"] = "signed_principal"
    if event == "vote":
        evidence["attribute_agreement"] = False
    if event == "foreign_cell":
        c.before["regions"][0]["values"]["semantic_role"] = c.after["regions"][0]["values"][
            "semantic_role"
        ] = "shipper"
    if event == "wrong_label":
        w["value"] = "HBL"
        _set(c.after["conditioning"], "doc_type", "HBL")
    if event == "fake_ink":
        evidence["lines"][0]["changed_pixels"] = 0
    with pytest.raises(ValueError):
        _inspect(c)


def test_freight_absence_is_a_complete_track():
    c = _case()
    c.extra["freight"] = True
    c.diag["freight"] = dict(accepted=True, reason="paired_no_charge_schedule")
    _set(c.after["conditioning"], "has_freight_table", False)
    for t in c.after["tables"]["freight"]:
        _set(t, "used", False)
        for k in masks.DIVIDERS:
            _set(t, k, "[UNUSED]")
    assert _inspect(c)[0]["freight_negative"] == 1
    c.after["tables"]["freight"] = [_token(masks.COLUMN) for _ in range(7)]
    with pytest.raises(ValueError):
        _inspect(c)


def test_no_unauthorized_font_withdrawal():
    c = _case()
    _set(c.before["page"], "base_font_family", "Helvetica")
    with pytest.raises(ValueError):
        _inspect(c)
    ev = dict(lines=[0], denominator=18, visible_chars=8, original_value="Helvetica")
    c.extra["font"] = dict(value=None, source="pdf_raster_ink", evidence=ev)
    assert _inspect(c)[0]["font/pdf_raster_ink"] == 1
    ev["denominator"] = 15
    with pytest.raises(ValueError):
        _inspect(c)


def test_independent_placement_requires_a_separate_type_decision():
    c = _case()
    c.before["regions"][0] = _token(masks.REGION)
    for k in ("semantic_role", "region_kind"):
        _set(c.after["regions"][0], k, None)
    coords = dict(zip(masks.XY, [0.1, 0.2, 0.9, 0.8], strict=True))
    c.extra["independent"]["R01"] = dict(
        source="independent_geometry",
        coordinates=coords,
        evidence=dict(native_ids=[2], prior_veto="alignment_changed"),
    )
    c.diag["type_veto"]["R01"] = "unconfirmed"
    with pytest.raises(ValueError):
        _inspect(c)
    proof = dict(erased=["R01"], cells={}, masked_role=False, erased_tracks=[])
    c.args = (*c.args[:2], proof, *c.args[3:])
    assert _inspect(c)[0]["independent_boxes"] == 1
    _set(c.after["regions"][0], "semantic_role", "document_title")
    with pytest.raises(ValueError):
        _inspect(c)
    _set(c.after["regions"][0], "region_kind", "brand_header")
    c.diag["type_veto"].clear()
    c.extra["independent_types"]["R01"] = dict(
        source="paired_role_kind",
        semantic_role="document_title",
        region_kind="brand_header",
        evidence=dict(region_index=0, native_ids=[2], title_native_id=2),
    )
    assert _inspect(c)[0]["independent_types"] == 1
    c.extra["independent_types"]["R01"]["evidence"]["title_native_id"] = 7
    with pytest.raises(ValueError):
        _inspect(c)


def test_held_review_cannot_publish_or_clear_exposure():
    ids = dict(
        sha256="b" * 64,
        page_index=0,
        logical_index=0,
        split="val",
        annotation_lane="validation",
        pdf_id="document",
        split_group_id="shipment",
        isolation_group_id="printed_form",
        proposal_sha256=None,
        prior_reader_block=False,
        benchmark24_block=True,
    )
    m = dict(ids, role="F", use="bill", annotation_holds=["validation"], raster_sha256="b" * 64)
    row = dict(
        m,
        training_approved=False,
        route="withheld_by_scope",
        target=None,
        clerk_approved=False,
        transfer_approved=False,
        packet_inheritance_approved=False,
        caption_reuse_approved=False,
        unmasked_training_approved=False,
        unseen_evaluation_approved=False,
    )
    base = dict(ids, scope="held", training_approved=False, target=None, trace=None)
    item = dict(
        base,
        role="F",
        use="bill",
        parent_route=row["route"],
        parent_row_sha256="base",
        remaining=["hold"],
        owner=None,
    )
    alloc = dict(base, parent_sha256="local")
    final = dict(base, parent_sha256="allocation")
    args = (row, m, item, alloc, final, ("base", "local", "allocation"), False)
    assert post._joined(*args) == ids
    final["target"] = {}
    with pytest.raises(ValueError):
        post._joined(*args)
    final["target"] = None
    final["benchmark24_block"] = False
    with pytest.raises(ValueError):
        post._joined(*args)


def _visible_master():
    c = _case()
    for part in (c.before, c.after, c.data):
        _set(part["regions"][0], "orientation", "horizontal")
        for i, rid, role, kind in (
            (1, "R02", "signature", "execution_box"),
            (2, "R03", "carrier_header_info", "brand_header"),
        ):
            part["region_order"].append(rid)
            part["regions"][i] = _token(
                masks.REGION, semantic_role=role, region_kind=kind, orientation="horizontal"
            )
    c.payload["border_present"].update({r: dict.fromkeys(masks.SIDES) for r in ("R02", "R03")})
    _set(c.after["conditioning"], "doc_type", "MBL")
    _set(c.after["conditioning"], "carrier_tier", "large_carrier")
    _set(c.before["conditioning"], "carrier_tier", "large_carrier")
    _set(c.data["conditioning"], "carrier_tier", "large_carrier")
    c.support["parent_target_sha256"] = sha(encode(c.data))
    ev = dict(
        attribute_agreement=True,
        attribute_call_id=3,
        lines=[
            dict(native_idx=4, object_indices=[2], changed_pixels=10),
            dict(native_idx=22, object_indices=[8], changed_pixels=11),
        ],
        region="R01",
        signature="R02",
        other="R03",
        other_line=7,
        status_ids=[3],
        paired_doc_ids=[4, 22],
        paired_tier_ids=[7],
        original_citations=[3, 4, 22],
        corroboration="declared_principal",
        registry="declared_principal_unctad_2026_ii4",
    )
    c.extra["controls"]["doc_type"] = dict(
        value="MBL",
        source="visible_declaration",
        reason="visible_bill_and_ocean_issuer",
        evidence=ev,
    )
    return c, ev


def test_serialized_master_has_two_visible_witnesses_and_distinct_live_header():
    c, ev = _visible_master()
    assert _inspect(c)[0]["control/doc_type/visible_declaration/MBL"] == 1
    ev["status_ids"] = []
    assert _inspect(c)[0]["control/doc_type/visible_declaration/MBL"] == 1


@pytest.mark.parametrize(
    "event",
    [
        "other_source",
        "generic",
        "absent_vote",
        "call_id",
        "no_header",
        "no_execution",
        "same_line",
        "role_collision",
        "foreign_registry",
        "lost_ink",
        "same_object",
        "wrong_status",
        "wrong_witness",
        "missing_citation",
        "wrong_tier",
        "removed_slot",
        "kind",
        "orientation",
        "bool_idx",
        "float_ink",
        "logo",
        "absent_tier",
    ],
)
def test_serialized_master_rejects_unsupported_or_rebound_claim(event):
    c, ev = _visible_master()
    if event == "other_source":
        c.extra["controls"]["doc_type"]["source"] = "merged"
    if event == "generic":
        c.extra["controls"]["doc_type"]["reason"] = "visible_transport_title"
    if event == "absent_vote":
        ev["attribute_agreement"] = None
    if event == "call_id":
        c.row["attribute_call_id"] = ev["attribute_call_id"] = False
    if event == "no_header":
        ev["other"] = "R04"
    if event == "no_execution":
        ev["lines"].pop()
    if event == "same_line":
        ev["lines"][1]["native_idx"] = 4
    if event == "role_collision":
        ev["signature"] = ev["region"]
    if event == "foreign_registry":
        ev["registry"] = "inferred"
    if event == "lost_ink":
        ev["lines"][0]["changed_pixels"] = 0
    if event == "same_object":
        ev["lines"][1]["object_indices"] = [2]
    if event == "wrong_status":
        ev["status_ids"] = [22]
    if event == "wrong_witness":
        ev["paired_doc_ids"].reverse()
    if event == "missing_citation":
        ev["original_citations"] = [7, 4]
    if event == "wrong_tier":
        ev["paired_tier_ids"] = [22]
    if event == "removed_slot":
        _set(c.before["regions"][2], "semantic_role", None)
        _set(c.after["regions"][2], "semantic_role", None)
    if event == "kind":
        _set(c.before["regions"][2], "region_kind", "party_box")
        _set(c.after["regions"][2], "region_kind", "party_box")
    if event == "orientation":
        _set(c.before["regions"][0], "orientation", None)
        _set(c.after["regions"][0], "orientation", None)
    if event == "bool_idx":
        ev["status_ids"] = [True]
    if event == "float_ink":
        ev["lines"][0]["changed_pixels"] = 10.0
    if event == "logo":
        ev["corroboration"] = "paired_brand"
    if event == "absent_tier":
        for item in (c.before, c.after, c.data):
            _set(item["conditioning"], "carrier_tier", None)
        c.support["parent_target_sha256"] = sha(encode(c.data))
    with pytest.raises(ValueError):
        _inspect(c)
