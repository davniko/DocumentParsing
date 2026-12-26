"""Synthetic private observations exercising whole-track quarantine."""

import json
from copy import deepcopy

import pytest
from test_r38_layout_targets import payload, put

from scripts.r38_refine import cardinality, layout_targets, masks
from scripts.r38_refine import track_scope as scope
from scripts.r38_supervision.store import encode, sha


def _slot(j, ids=None):
    s = dict.fromkeys(masks.COLUMN)
    if ids:
        s.update(used=True, x_start=(j + 1) / 10, hdr_left_divider="none", body_left_divider="none")
    return dict(s, k=j, native_ids=ids, masks={k: v is not None for k, v in s.items()})


def _case(
    *,
    second="initial",
    cargo="ordinary",
    columns=6,
    variant="freight",
    assigned=False,
    lane="development",
    defect=None,
    extra_print=False,
    ungrouped=False,
):
    loc = dict(sha256="a" * 64, page_index=0)
    key = dict(loc, isolation_group_id="g", split_group_id="h")
    locked = dict(training_approved=False, reuse_approved=False)
    native = dict(loc, record_sha256="b" * 64)
    binding = dict(
        key, split="train", disposition=lane, role="F", use="bill", training_approved=False
    )
    arm = scope.verified_rules._LANES[lane]
    regions, answers, spans = [], [], []

    def add(role, count, *, unresolved=False, revised=None, peer=None):
        j = len(regions)
        rid = f"R{j + 1:02d}"
        ids = list(range(j * 20, j * 20 + max(1, count) + int(extra_print and j == 2)))
        first = dict(semantic_role=role, region_kind="ref_box", orientation="horizontal")
        r = dict(
            id=rid,
            **first,
            static_line_ids=ids,
            mixed_line_ids=[],
            clerk_line_ids=[],
            unresolved_line_ids=[],
            table_columns_resolved=not unresolved,
            table_column_headers=[[n] for n in ids[:count]],
            box_norm_canonical=[0.1, j / 10, 0.9, (j + 1) / 10],
        )
        regions.append(r)
        rev = dict(
            first,
            semantic_role=revised or role,
            instance="distinct" if peer else "primary",
            peer=peer,
        )
        answers.append(dict(region_id=rid, first=first, second=rev))
        for i in ids:
            dest = "R07" if i == 40 and assigned else rid
            spans.append(dict(native_idx=i, first=dict(region_id=rid), second=dict(region_id=dest)))

    add("cargo_header", 0 if cargo == "banner" else 3, unresolved=cargo == "fused")
    add("cargo_canvas", 0)
    add(
        "container_header" if variant == "container" else "freight_charges",
        columns,
        unresolved=ungrouped,
    )
    if second == "initial":
        add("freight_charges", 5, peer="R03")
    elif second == "review":
        add("other_ref_box", 0, revised="freight_charges", peer="R03")
    elif second == "body":
        add("other_ref_box", 0, revised="cargo_canvas", peer="R02")
    else:
        add("container_schedule_band" if variant == "container" else "other_ref_box", 0)
    add("shipper", 0)
    add("consignee", 0)
    add("document_title", 0)
    target = None
    if second == "crop":
        target = dict(
            regions=[
                dict(
                    region_id="R04",
                    semantic_role=dict(status="disputed"),
                    focus=dict(semantic_role="freight_charges", relation="distinct", peer="R03"),
                )
            ],
            spans=[],
            relations=[],
        )
    if defect:
        answers[3]["second"].update(instance=defect, peer=None)
    controls = dict.fromkeys(masks.CONDITION)
    controls["page_role"] = dict(line_ids=[120])
    control_evidence = dict(page_role=dict(local_ids=[120]), doc_type=dict(line_ids=[120]))
    issues = set()
    tables, source, source_masks = {}, {}, {}
    for name in masks.TABLES:
        ordinary = name == "cargo" and cargo == "ordinary"
        used = regions[0]["table_column_headers"] if ordinary else []
        flags = []
        if name == "cargo" and not ordinary:
            flags.append("cargo_structure_unresolved")
        if name == variant and columns > masks.TRACK_COUNT:
            flags.append("column_overflow")
        issues.update(flags)
        hdr = [r for r in regions if r["semantic_role"] == scope._ROLES[name][0]]
        waiting = bool(flags or len(hdr) > 1 or (name == variant and ungrouped))
        cols = (
            []
            if not hdr
            else [
                dict(k=j, x_start=(j + 1) / 10, hdr_left_divider="none", body_left_divider="none")
                for j in range(len(hdr[0]["table_column_headers"]))
            ]
        )
        source[name + "_columns"] = None if waiting else cols
        sts = "unresolved" if waiting else ("disputed_groups" if cols else "proposed_empty")
        statuses = [
            "unresolved" if waiting else "proposed" if j < len(cols) else "unused" for j in range(7)
        ]
        source_masks[name + "_columns"] = statuses
        tables[name] = dict(
            status="supported_groups" if ordinary else sts,
            source_slots=statuses,
            header_id="R01" if ordinary else None,
            body_id="R02" if ordinary else None,
            reasons=[],
            slots=[_slot(j, used[j] if j < len(used) else None) for j in range(7)],
        )
    p = dict(
        source_sha256=loc["sha256"],
        source_page_index=0,
        native_ref=native,
        page_index=0,
        pdf_id="fake",
        stratum="comparison",
        role="F",
        use="bill",
        split="train",
        raster_only=False,
        reader_errors=[],
        regions=regions,
        masks=source_masks,
        split_binding=binding,
        training_approved=False,
        deskew_wh=[400, 500],
        form_style="full_ruled",
        has_freight_table=True,
        page_role="cover_bl",
        diagnostics=dict(nonblank_count=len(spans)),
        reader_evidence=controls,
        pixel_audit=dict(
            internal_header_rules={"cargo": [{"k": 0, "x_px": 77}]} if cargo == "internal" else {}
        ),
        **source,
    )
    p["proposal_sha256"] = sha(encode(p))
    digest = dict(proposal_sha256=p["proposal_sha256"])
    refs = dict(key, **digest, split="train", arm=arm, native_record_sha256=native["record_sha256"])
    sem = dict(locked, refs=refs, regions=answers, spans=spans)
    card = cardinality.analyze(sem, target)
    issues.update(card["blockers"])
    alloc = dict(
        digest,
        physical_strokes_changed=False,
        writable_area_claimed=False,
        allocation_px={},
        after=dict(substantial_overlap_pairs=[], polygon_center_outside=[]),
    )
    common = dict(loc, **digest, annotation_lane=arm, training_approved=False)
    m = dict(
        common, logical_index=0, pdf_id="fake", semantic=sem, targeted=target, allocation=alloc
    )
    gate = dict(
        common,
        **{k: key[k] for k in ("split_group_id", "isolation_group_id")},
        role="F",
        boxes={r["id"]: r["box_norm_canonical"] for r in regions},
        cardinality=card,
        blocks=sorted(issues),
        warnings=[
            f"unknown_{name}_columns"
            for name in ("freight", "container")
            if source[name + "_columns"] is None
        ],
    )
    track = dict(locked, **digest)
    o = dict(
        common,
        logical_index=0,
        pdf_id="fake",
        reuse_approved=False,
        scope=dict(locked, annotation_lane=arm, blocks=[], warnings=[], page_role="cover_bl"),
        screen=gate,
        physical_replay=None,
        recovery=None,
        alternate=None,
        local=dict(
            controls=dict(track, blocks=[], evidence=control_evidence),
            columns=dict(track, tables=tables),
            rules=dict(review_reasons=[]),
            more=dict(review_reasons=[]),
        ),
        inventory=dict(
            track,
            scope="agreed_header_only",
            candidate_empty=[],
            tables={
                n: dict(candidate_unused=[], source_status=t["status"]) for n, t in tables.items()
            },
        ),
        absence=dict(track, absence_confirmed=False),
    )
    return p, m, o


def _data(p, m, o):
    d = payload()
    d["region_order"] = [r["id"] for r in p["regions"]]
    d["tables"] = layout_targets.project_tables(o)
    put(d["conditioning"], page_role="cover_bl", form_style="full_ruled", has_freight_table=True)
    put(d["page"], aspect_ratio=0.8, margin_left=0.1, default_border_weight="thin")
    for i, r in enumerate(p["regions"]):
        put(d["regions"][i], x1=0.1, x2=0.9, semantic_role=r["semantic_role"])
    return d


@pytest.mark.parametrize("lane", ["development", "boundary_review"])
@pytest.mark.parametrize("second", ["initial", "review", "crop"])
def test_union_includes_new_anchors_and_never_uses_an_arbitrary_grid(second, lane):
    sample = _case(second=second, lane=lane)
    before = encode(sample)
    s = scope.analyze(*sample)
    assert s == json.loads(encode(s)) == scope.analyze(*sample)
    assert s["blocked_regions"] == ["R03", "R04"] and s["blocked_tracks"] == ["freight"]
    assert not s["blockers"] and s["local_only_reasons"] == ["multiple_table_anchors"]
    assert s["training_approved"] is s["joint_approved"] is s["reuse_approved"] is False
    if second == "initial":
        f = s["tracks"]["freight"]
        assert f["header_geometry"] == "stacked_grouped_headers"
        assert [len(r["groups"]) for r in f["header_candidates"]] == [6, 5]
    data = _data(*sample)
    saved = deepcopy(data)
    d = scope.mask(s, data)
    scope.validate(*sample, s, d)
    assert d == scope.mask(s, d)
    assert d["region_order"] == data["region_order"]
    assert not any(d["regions"][i]["mask"][k] for i in [2, 3] for k in masks.REGION)
    assert d["regions"][4] == data["regions"][4]
    assert d["tables"]["cargo"] == data["tables"]["cargo"]
    assert d["conditioning"]["values"]["has_freight_table"] is None
    assert d["conditioning"]["values"]["form_style"] is None
    assert (
        d["page"]["values"]["margin_left"] is d["page"]["values"]["default_border_weight"] is None
    )
    assert d["page"]["values"]["aspect_ratio"] == 0.8
    assert d["conditioning"]["values"]["page_role"] == "cover_bl"
    assert data == saved and encode(sample) == before
    s["tracks"]["freight"]["header_candidates"][0]["groups"][0].clear()
    assert encode(sample) == before


@pytest.mark.parametrize(
    "cargo,reason",
    [
        ("banner", "header_without_groups"),
        ("fused", "reader_unresolved_grouping"),
        ("internal", "internal_header_rule_alarm"),
    ],
)
def test_no_fabricated_split_no_absence_and_no_suppressed_neighbor(cargo, reason):
    sample = _case(second=None, cargo=cargo)
    s = scope.analyze(*sample)
    assert s["local_only_reasons"] == ["cargo_structure_unresolved"]
    assert s["blocked_regions"] == ["R01", "R02"]
    assert reason in s["tracks"]["cargo"]["diagnostics"]
    d = scope.mask(s, _data(*sample))
    assert d["regions"][2]["values"]["semantic_role"] == "freight_charges"
    scope.validate(*sample, s, d)
    for slot in d["tables"]["cargo"]:
        put(slot, used=False, hdr_left_divider="[UNUSED]", body_left_divider="[UNUSED]")
    with pytest.raises(ValueError, match="quarantined column"):
        scope.validate(*sample, s, d)


@pytest.mark.parametrize("variant,n", [("freight", 9), ("container", 8)])
def test_overflow_preserves_all_original_candidates_and_masks_all_seven(variant, n):
    sample = _case(second=None, variant=variant, columns=n)
    s = scope.analyze(*sample)
    assert s["local_only_reasons"] == ["column_overflow"]
    assert len(s["tracks"][variant]["header_candidates"][0]["groups"]) == n
    d = scope.mask(s, _data(*sample))
    assert d["tables"]["cargo"][2]["values"]["used"] is True
    assert not any(any(t["mask"].values()) for t in d["tables"][variant])
    assert ("R04" in s["blocked_regions"]) == (variant == "container")
    scope.validate(*sample, s, d)
    put(d["tables"][variant][0], used=True)
    with pytest.raises(ValueError, match="quarantined column"):
        scope.validate(*sample, s, d)


def test_secondary_repeated_body_veto_overrides_previously_measured_header():
    sample = _case(second="body")
    d = _data(*sample)
    assert d["tables"]["cargo"][0]["mask"]["x_start"]
    s = scope.analyze(*sample)
    assert s["blocked_regions"] == ["R01", "R02", "R04"]
    assert s["tracks"]["cargo"]["measured_fields"] == 12
    masked = scope.mask(s, d)
    scope.validate(*sample, s, masked)
    assert not any(any(t["mask"].values()) for t in masked["tables"]["cargo"])


@pytest.mark.parametrize("variant", ["freight", "container"])
def test_unresolved_secondary_grid_is_quarantined_alongside_blocking_cargo(variant):
    sample = _case(second=None, cargo="fused", variant=variant, ungrouped=True)
    s = scope.analyze(*sample)
    assert s["blocked_tracks"] == ["cargo", variant]
    assert s["local_only_reasons"] == ["cargo_structure_unresolved"]
    assert s["tracks"][variant]["source_reasons"] == []
    assert s["tracks"][variant]["source_warnings"] == [f"unknown_{variant}_columns"]
    d = scope.mask(s, _data(*sample))
    scope.validate(*sample, s, d)
    assert not any(d["regions"][2]["mask"].values())
    assert d["regions"][4]["values"]["semantic_role"] == "shipper"
    sample[2]["screen"]["warnings"].clear()
    with pytest.raises(ValueError, match="Unexplained"):
        scope.analyze(*sample)


def test_disputed_placement_blocks_linked_controls_and_both_region_owners():
    sample = _case(assigned=True)
    s = scope.analyze(*sample)
    assert s["blocked_regions"] == ["R03", "R04", "R07"]
    assert {"page_role", "doc_type", "form_style", "has_freight_table"} <= set(
        s["withheld_conditioning"]
    )
    d = scope.mask(s, _data(*sample))
    scope.validate(*sample, s, d)
    put(d["conditioning"], page_role="cover_bl")
    with pytest.raises(ValueError, match="dependent control"):
        scope.validate(*sample, s, d)


@pytest.mark.parametrize("defect", ["compound", "fragment", "artifact"])
def test_no_exception_for_unrelated_defects(defect):
    sample = _case(defect=defect)
    sample[2]["scope"]["blocks"].append("competing_bill_values")
    s = scope.analyze(*sample)
    assert s["local_only_reasons"] == ["multiple_table_anchors"]
    assert set(s["blockers"]) == {"instance_" + defect, "competing_bill_values"}


def test_no_positive_unsupported_or_reassigned_neighboring_table():
    sample = _case()
    s = scope.analyze(*sample)
    d = scope.mask(s, _data(*sample))
    bad = deepcopy(d)
    put(bad["regions"][2], x1=0.4)
    with pytest.raises(ValueError, match="quarantined region"):
        scope.validate(*sample, s, bad)
    bad = deepcopy(d)
    put(bad["regions"][4], semantic_role="freight_charges")
    with pytest.raises(ValueError, match="Reassigned"):
        scope.validate(*sample, s, bad)
    bad = deepcopy(d)
    put(bad["tables"]["cargo"][1], x_start=0.21)
    with pytest.raises(ValueError, match="neighboring table"):
        scope.validate(*sample, s, bad)
    d["tables"]["cargo"] = payload()["tables"]["cargo"]
    scope.validate(*sample, s, d)
    sample[2]["local"]["columns"]["tables"]["cargo"]["slots"][0]["native_ids"] = [900]
    with pytest.raises(ValueError, match="Unbound neighboring"):
        scope.analyze(*sample)


def test_no_detached_scope_or_order_and_no_unauthorized_inputs():
    sample = _case()
    d = _data(*sample)
    s = scope.analyze(*sample)
    d["region_order"].reverse()
    with pytest.raises(ValueError, match="Unbound"):
        scope.mask(s, d)
    d["region_order"].reverse()
    s["blocked_regions"].clear()
    with pytest.raises(ValueError, match="Unbound"):
        scope.mask(s, d)
    for field, v in [("split", "val"), ("raster_only", True), ("training_approved", True)]:
        changed = deepcopy(sample)
        changed[0][field] = v
        with pytest.raises(ValueError, match="restricted"):
            scope.analyze(*changed)
    sample[2]["screen"]["blocks"].clear()
    with pytest.raises(ValueError, match="Detached"):
        scope.analyze(*sample)
    sparse = _case(lane="sparse_review")
    s = scope.analyze(*sparse)
    assert "sparse_review_only" in s["blockers"]
    with pytest.raises(ValueError, match="restricted"):
        scope.mask(s, _data(*sparse))


def _review(p, m, o):
    def claim(region):
        return dict(
            region_id=region["id"] if region else None,
            present=bool(region),
            headings=bool(region),
            groups=deepcopy(region["table_column_headers"]) if region else [],
            line_ids=list(region["static_line_ids"]) if region else [],
        )

    return dict(
        binding=dict(
            task="attribute_review",
            **{k: o[k] for k in ("sha256", "page_index", "proposal_sha256")},
        ),
        errors=[],
        training_approved=False,
        decisions=dict(
            regions=[
                dict(id=r["id"], basis="fixed", static_chrome_kind=None) for r in p["regions"]
            ],
            tables=dict(
                cargo=claim(p["regions"][0]),
                container=claim(None),
                freight=claim(p["regions"][2]),
            ),
            missing=[],
            has_freight_table=True,
            carrier_ids=[],
            doc_ids=[],
        ),
    )


def test_attribute_only_overflow_does_not_discard_eighth_group_or_clear_extra_defects():
    sample = _case(second=None, columns=7, extra_print=True)
    review = _review(*sample)
    first = scope.analyze(*sample, attribute=review)
    assert first["blocked_regions"] == [] and first["blocked_tracks"] == []
    d = _data(*sample)
    assert scope.mask(first, d) == d
    review["decisions"]["tables"]["freight"]["groups"].append([47])
    review["decisions"]["missing"] = ["other_ref_box"]
    s = scope.analyze(*sample, attribute=review)
    assert s["blocked_regions"] == ["R03"] and s["blocked_tracks"] == ["freight"]
    assert s["local_only_reasons"] == ["attribute_freight_overflow"]
    assert s["blockers"] == ["attribute_missing_regions"]
    assert len(s["tracks"]["freight"]["attribute"]["groups"]) == 8
    assert "column_slots_exceeded" in s["tracks"]["freight"]["attribute_conflicts"]
    masked = scope.mask(s, d)
    scope.validate(*sample, s, masked, attribute=review)
    with pytest.raises(ValueError, match="Changed table scope"):
        scope.validate(*sample, s, masked)
    with pytest.raises(ValueError, match="Changed table scope"):
        scope.validate(*sample, first, d, attribute=review)


def test_failed_review_never_treated_as_a_clean_or_independent_decision():
    sample = _case()
    review = dict(_review(*sample), decisions=None, errors=["failed"])
    s = scope.analyze(*sample, attribute=review)
    assert s["attribute_warnings"] == ["failed_attribute_review"]
    assert s["blocked_tracks"] == ["freight"]
    review["binding"]["task"] = "cell_review"
    with pytest.raises(ValueError, match="Wrong review task"):
        scope.analyze(*sample, attribute=review)
    review["binding"].update(task="attribute_review", proposal_sha256="b" * 64)
    with pytest.raises(ValueError, match="Detached attribute decision"):
        scope.analyze(*sample, attribute=review)
