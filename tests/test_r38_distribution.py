"""Synthetic audits. No private releases or model calls are required."""

from __future__ import annotations

from copy import deepcopy

import pytest

from scripts.r38_refine import distribution as audit
from scripts.r38_supervision import store


def test_receipt_pins_extra_tables_and_refuses_in_place(tmp_path):
    root = tmp_path / "review"
    names = {f[:-6]: [] for f in audit.FILES}
    digest = store.publish(
        "build",
        root,
        dict(**names, review_notes=[{"decision": "inspect"}]),
        use="private_review_only",
    )
    _, tables, additional = audit.release(root, digest)
    assert set(tables) == set(names)
    assert additional == {"review_notes.jsonl": 1}
    with pytest.raises(ValueError, match="separate"):
        audit.run("build", root, root / "bad", digest)
    (root / "review_notes.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="Changed input"):
        audit.release(root, digest)


def test_scopes_and_distinct_packet_denominators():
    cube = audit.Cube()
    for pid in ("one", "one", "two"):
        for g in audit.groups({"role": "R", "stratum": "new_release"}, ["role stratum"]):
            cube.add(g, {"pages": 1}, packets=pid, families=None)
    rows = list(cube.report())
    assert len(rows) == 4
    assert all(r["distinct"] == {"packets": 2} and r["counts"] == {"pages": 3} for r in rows)


def test_diagnostic_and_limited_reads_never_fill_development():
    p = dict(
        use="bill", stage_status="reader_failed", disposition="development", stratum="comparison"
    )
    assert audit.sample(p) == "other_reads"
    assert audit.sample(dict(p, stratum="exposed")) == "exposed"
    assert (
        audit.sample(dict(p, stratum="known_form", disposition="boundary_review")) == "known_form"
    )
    assert audit.sample(dict(p, use="local", stratum="limited_local")) == "limited_local"
    assert audit.sample(dict(p, stage_status="unrequested", stratum=None)) == "unread"
    with pytest.raises(ValueError, match="stratum"):
        audit.sample(dict(p, stratum=None))


def test_packet_failure_suppression_and_original_indices():
    primary = dict(
        owner=["doc", 7],
        use="bill",
        split="train",
        disposition="boundary_review",
        isolation_group_id="g",
    )
    row = dict(
        **primary,
        role="F",
        stage_status="reader_failed",
        proposal_sha256="p",
        stratum="expanded",
        native_ref=dict(pdf_id="doc.7", logical_index=0, record_sha256="n"),
    )
    first = dict(
        source_sha256="doc",
        source_page_index=7,
        role="F",
        artwork="primary",
        page_index=0,
        stage_status="reader_failed",
        proposal_sha256="p",
        native_record_sha256="n",
    )
    second = dict(
        source_sha256="doc",
        source_page_index=8,
        role="L",
        artwork="repeat",
        page_index=1,
        stage_status="sequence_only",
        proposal_sha256=None,
    )
    attrs = (
        "doc_type",
        "carrier_tier",
        "capture_profile",
        "transport",
        "negotiability",
        "gold_r35_target",
        "clerk_style_fingerprint",
    )
    d = dict(
        **primary,
        pdf_id="doc.7",
        n_occurrences=2,
        n_primary=1,
        n_proposals=1,
        n_reader_failed=1,
        pages=[first, second],
        sequence_observed=True,
        masks={**dict.fromkeys(attrs, "unresolved"), "page_role_sequence": ["unresolved"] * 2},
    )
    counts, keys, strata = audit.packet_counts(d, {("doc", 7): row})
    assert keys == [("doc", 7)] and strata == ["expanded"]
    assert counts["all_primaries_attempted"] == counts["any_failure"] == counts["repeat"] == 1
    assert counts["all_occurrences_parsed"] == counts["all_primaries_parsed"] == 0
    second["proposal_sha256"] = "not_allowed"
    with pytest.raises(ValueError, match="Suppressed"):
        audit.packet_counts(d, {("doc", 7): row})


def test_three_attempt_failure_keeps_cost_and_has_no_observations():
    key = dict(sha256="doc", page_index=7)
    attrs = dict(
        stage_status="reader_failed",
        stratum="new",
        role="F",
        split="expansion",
        use="bill",
        native_ref=dict(logical_index=1, pdf_id="packet"),
    )
    row = dict(
        **attrs,
        source_sha256="doc",
        source_page_index=7,
        page_index=1,
        pdf_id="packet",
        regions=None,
        cargo_logical_records=None,
        pixel_audit=None,
        reader_errors=["rejected"],
        attempts=[
            dict(binding=key, training_approved=False, call_id=i, cost_or_reservation_nano=i)
            for i in [3, 5, 8]
        ],
        masks=dict(regions=["unresolved"] * 52, **dict.fromkeys(audit.TABLES, ["unresolved"] * 7)),
    )
    digest = store.sha(store.encode(row))
    row["proposal_sha256"] = digest
    stored = dict(**attrs, **key, proposal_sha256=digest)
    calls = {}
    counts = audit.proposal_counts(stored, row, calls)
    assert counts == dict(
        page_calls=3,
        page_cost_or_reservation_nano=16,
        retried_pages=1,
        failed_region_slots=52,
        failed_column_slots=21,
    )
    with pytest.raises(ValueError, match="call"):
        audit.proposal_counts(stored, row, calls)
    row["attempts"].pop()
    with pytest.raises(ValueError, match="contradictory"):
        audit.proposal_counts(stored, row, {})


def test_pair_history_any_depth_counts_unique_calls_only():
    pair = None
    for i in [1, 3, 4, 8]:
        pair = dict(
            binding=dict(sha256="later", page_index=6, first_page=["cover", 0, "digest"]),
            call_id=i,
            cost_or_reservation_nano=7,
            training_approved=False,
            parsed=None,
            previous_attempt=pair,
        )
    row = dict(
        source_sha256="later",
        source_page_index=6,
        pdf_id="packet",
        page_index=1,
        sequence_check=dict(call_id=8, evidence_sha256=store.sha(store.encode(pair)), issues=["x"]),
    )
    pages = {("cover", 0): dict(native_ref=dict(pdf_id="packet", logical_index=0))}
    counts = audit.pair_counts(pair, row, pages, {})
    assert counts["pairs"] == counts["pair_failed"] == 1
    assert counts["pair_calls"] == 4 and counts["pair_cost_or_reservation_nano"] == 28


def test_mixed_fields_survive_without_whole_fixed_or_private_values():
    split = dict(
        line_id=4, static_span=[0, 2], clerk_span=[3, 6], static_text="№:", clerk_text="abc"
    )
    r = dict(
        region_kind="header_box",
        semantic_role="bl_number",
        table_column_headers=[],
        table_columns_resolved=True,
        static_chrome_kind="caption_only",
        caption_placement="inline_left",
        static_line_ids=[],
        clerk_line_ids=[],
        unresolved_line_ids=[],
        mixed_line_ids=[4],
        mixed_line_splits=[split],
        ownership_confidence_mask={"4": "proposed"},
        caption_h_norm=None,
        n_static_lines_bucket="0",
        orientation="horizontal",
        borders={},
        fill_style=None,
        sanitized_static_texts=None,
    )
    owners = {}
    c = audit.field_counts(r, {4: "№: abc"}, owners, "unresolved")
    assert owners == {4: ("mixed", "bl_number")}
    assert c["mixed_without_whole_fixed"] == c["mixed_no_fixed_zero_bucket"] == 1
    assert c["static_ids"] == c["regions_without_ids"] == 0
    assert "abc" not in str(c)
    with pytest.raises(ValueError, match="assignment"):
        audit.field_counts(r, {4: "№: abc"}, owners, "proposed")
    with pytest.raises(ValueError, match="Nonpartitioning"):
        audit.mixed("№:!abc", split)
    with pytest.raises(ValueError, match="offset"):
        audit.mixed("№: ABC", split)


def test_masks_distinguish_unknown_absence_and_overflow():
    assert audit.slots(["unresolved"] * 7, 7, None) == {"unresolved": 7}
    assert audit.slots(["unused"] * 7, 7, 0) == {"unused": 7}
    assert audit.slots(["unresolved"] * 52, 52, 53) == {"unresolved": 52}
    with pytest.raises(ValueError):
        audit.slots(["unused"] * 7, 7, None)
    with pytest.raises(ValueError):
        audit.slots(["proposed"] * 7, 7, 6)


def limited_view():
    window = dict(excluded_line_ids=[2], visible_xyxy=[0, 0, 100, 60], deskew_wh=[100, 100])
    restrictions = dict(
        evidence="visible_fixed_print_only",
        shipment_facts=False,
        packet=False,
        entered_values=False,
        absence=False,
        transfer=False,
        static_text_reuse=False,
        window=window["visible_xyxy"],
        excluded_line_ids=[2],
    )
    region = dict(
        region_kind="party_box",
        semantic_role="shipper",
        orientation="horizontal",
        static_chrome_kind="caption_only",
        caption_placement="top_left",
        caption_h_norm=None,
        n_static_lines_bucket=None,
        borders=dict.fromkeys(("left", "right", "top", "bottom"), "thin"),
        fill_style="none",
        static_line_ids=[0],
        unresolved_line_ids=[4],
        mixed_line_ids=[],
        mixed_line_splits=[],
        clerk_line_ids=[],
        table_column_headers=[],
        table_columns_resolved=True,
        ownership_confidence_mask={"0": "proposed", "4": "unresolved"},
        sanitized_static_texts=None,
        box_norm_canonical=[0, 0, 1, 0.6],
        box_norm_raw_vlm=[0, 0, 1, 0.6],
    )
    extent = dict(
        nonblank_lines=2,
        tolerance_norm=0.012,
        raw_polygon_spills=[],
        polygon_spills=[],
        new_after_snap=[],
        recovered_after_snap=[],
        polygon_center_outside=[],
        polygon_tolerant_spills=[],
        box_only_spills=[],
    )
    binding = dict(
        task="limited_read", selection=store.PARENT, membership="m", windows="w", raster="r"
    )
    masks = dict(
        controls=dict.fromkeys(audit.READER | audit.PHYSICAL, "unresolved"),
        regions=["unresolved"] * 52,
        cargo_logical_records=None,
        sanitized_static_texts="withheld_pending_privacy_review",
        **dict.fromkeys(audit.TABLES, ["unresolved"] * 7),
    )
    row = dict(
        use="local",
        stratum="limited_local",
        scope_limits=restrictions,
        stage_status="needs_review",
        native_ref=dict(raster_sha256="r"),
        attempts=[dict(binding=binding)],
        masks=masks,
        deskew_wh=[100, 100],
        cargo_logical_records=None,
        unresolved_record_line_ids=None,
        reader_font_family=None,
        reader_evidence=dict.fromkeys(audit.reader_schema.PageEvidence.model_fields),
        reader_errors=[],
        control_issues=[],
        control_line_ids=[],
        control_spans=0,
        regions=[region],
        extent_audit=extent,
        pixel_audit=dict(
            nonblank_lines=2, tolerance_norm=0.012, strict_spills=[], post_snap_spills=[]
        ),
        diagnostics=dict(
            covered_count=2,
            nonblank_count=2,
            duplicate_count=0,
            unknown_count=0,
            unresolved_count=1,
            conflicting_native_ids=[],
        ),
        **dict.fromkeys(audit.READER | audit.PHYSICAL | set(audit.TABLES)),
    )
    return row, window


def test_windowed_native_visibility_and_no_out_of_scope_counts(tmp_path, monkeypatch):
    row, window = limited_view()
    audit.limited_scope(row, "m", "w", window)
    selected = dict(
        sha256="doc",
        page_index=4,
        page_sha256="p",
        raster_sha256="r",
        nonblank_lines=3,
        use="local",
    )
    native = dict(
        source_sha256="doc",
        source_page_index=4,
        page_sha256="p",
        raster_sha256="r",
        training_approved=False,
        ocr_lines=[
            dict(native_idx=i, text=x) for i, x in enumerate(["first", " ", "masked", "", "last"])
        ],
    )
    monkeypatch.setattr(store, "ROOT", tmp_path)
    raw = store.encode(native)
    ref = dict(file="observations/0.jsonl", offset=0, length=len(raw), record_sha256=store.sha(raw))
    store.save("build", tmp_path / "native" / ref["file"], raw)
    visible = audit.native_lines(ref, selected, window["excluded_line_ids"])
    assert visible == {0: None, 4: None}
    for bad in ([2, 2], [3], [19]):
        with pytest.raises(ValueError, match="denominator"):
            audit.native_lines(ref, selected, bad)
    fields, cargo, controls = audit.Cube(), audit.Cube(), audit.Cube()
    c, _ = audit.parsed(row, visible, fields, cargo, "limited_local")
    audit.page_controls(row, controls, "limited_local")
    assert not list(cargo.report()) and not list(controls.report())
    assert c["region_slots_unresolved"] == 52 and c["column_slots_unresolved"] == 21
    assert c["measured_lines"] == 2 and c["static_ids"] == c["unresolved_ids"] == 1
    assert c["missing_physical_fields"] == 1
    assert not any(
        term in str([c, list(fields.report())])
        for term in ("clerk", "mixed", "record", "packet", "entered", "absent", "masked")
    )
    row["regions"][0]["unresolved_line_ids"] = [2]
    with pytest.raises(ValueError, match="assignment"):
        audit.parsed(row, visible, fields, cargo, "limited_local")


def test_limited_forbids_claims_and_mismatched_exclusions():
    original, window = limited_view()
    for key, value in [
        ("cargo_logical_records", []),
        ("form_style", "full_ruled"),
        ("cargo_columns", []),
        ("base_font_family", "Helvetica"),
        ("outer_margins_norm", [0, 0, 0, 0]),
        ("control_line_ids", [4]),
        ("visual_defects", []),
    ]:
        row = dict(original, **{key: value})
        with pytest.raises(ValueError, match="Unsupported"):
            audit.limited_scope(row, "m", "w", window)
    for key, value in [
        ("excluded_line_ids", [4]),
        ("window", None),
        ("absence", True),
        ("packet", True),
    ]:
        row = dict(original, scope_limits=dict(original["scope_limits"], **{key: value}))
        with pytest.raises(ValueError, match="boundary"):
            audit.limited_scope(row, "m", "w", window)
    with pytest.raises(ValueError, match="boundary"):
        audit.limited_scope(original, "m", "different", window)
    original["regions"][0]["clerk_line_ids"] = [4]
    with pytest.raises(ValueError, match="Entry claims"):
        audit.parsed(original, {0: None, 4: None}, audit.Cube(), audit.Cube(), "limited_local")


def test_limited_overflow_tracks_all_physical_cells_and_header_groups():
    p, _ = limited_view()
    p.update(use="fixed", stratum="limited_fixed", default_border_weight="thin")
    p["masks"]["controls"]["default_border_weight"] = "proposed"
    p["scope_limits"].update(window=None, excluded_line_ids=[])
    r = p["regions"][0]
    r.update(
        semantic_role="container_header",
        table_column_headers=[[i] for i in range(8)],
        static_line_ids=list(range(8)),
        unresolved_line_ids=[],
        ownership_confidence_mask={str(i): "proposed" for i in range(8)},
    )
    for _ in range(52):
        blank = deepcopy(r)
        blank.update(
            static_line_ids=[],
            table_column_headers=[],
            ownership_confidence_mask={},
            semantic_role=None,
        )
        p["regions"].append(blank)
    p["extent_audit"]["nonblank_lines"] = p["pixel_audit"]["nonblank_lines"] = 8
    p["diagnostics"].update(covered_count=8, nonblank_count=8, unresolved_count=0)
    audit.limited_scope(p, "m", "w", None)
    controls = audit.Cube()
    audit.page_controls(p, controls, "limited_fixed")
    assert {x["by"]["control"] for x in controls.report()} == audit.PHYSICAL
    c, _ = audit.parsed(p, dict.fromkeys(range(8)), audit.Cube(), audit.Cube(), "limited_fixed")
    assert c["region_slots_unresolved"] == 52 and c["region_overflow"] == 53
    assert c["region_excess"] == c["region_overflow_pages"] == 1
    assert c["header_groups"] == 8 and c["column_excess_groups"] == c["column_overflow_pages"] == 1
    assert c["missing_semantic_role"] == 52
    r["table_column_headers"] = [[10]]
    with pytest.raises(ValueError, match="Header"):
        audit.parsed(p, dict.fromkeys(range(8)), audit.Cube(), audit.Cube(), "limited_fixed")


def test_streamed_proposals_are_unique_and_rechecks_are_bill_only():
    row = dict(
        use="local", source_sha256="doc", source_page_index=4, regions=[{}], training_approved=False
    )
    key = ("doc", 4)
    pages = {key: {}, ("doc", 5): {}}
    assert list(audit.visits(pages, iter([row]), {}, {})) == [(key, row), (("doc", 5), None)]
    with pytest.raises(ValueError, match="Unexpected"):
        list(audit.visits(pages, iter([row, row]), {}, {}))
    with pytest.raises(ValueError, match="restricted"):
        list(audit.visits(pages, iter([row]), {}, {key: {}}))
    with pytest.raises(ValueError, match="Missing"):
        list(audit.visits(pages, iter([]), {key: {}}, {}))


def test_focused_target_subsets_and_controls_reconcile_retries_and_unknowns():
    proposal = dict(
        source_sha256="doc",
        source_page_index=3,
        raster_sha256="r",
        proposal_sha256="p",
        control_line_ids=[2, 4],
        regions=[
            dict(id="R01", semantic_role="shipper", static_line_ids=[2]),
            dict(id="R02", semantic_role="notify_party", static_line_ids=[4]),
        ],
    )
    binding = dict(
        task="focus_review",
        proposal_sha256="p",
        through=10,
        job_sha256="j",
        sha256="doc",
        page_index=3,
        raster="r",
    )
    rejected = dict(
        binding=binding,
        call_id=11,
        job_sha256="j",
        errors=["invalid"],
        previous_attempt=None,
        reuse_approved=False,
        training_approved=False,
        cost_or_reservation_nano=9,
        decisions=None,
    )
    texts = {2: "abc 34", 4: "other"}
    assert audit.focused_counts(rejected, proposal, texts, {})["rejected"] == 1
    spans = [
        dict(region_id="R01", kind="fixed", start=0, end=3, column=7),
        dict(region_id=None, kind="entry", start=4, end=6, column=None),
    ]
    final = dict(
        rejected,
        call_id=15,
        errors=[],
        previous_attempt=rejected,
        decisions=dict(
            lines=[dict(native_idx=2, spans=spans)],
            regions=[
                dict(id="R02", semantic_role=None, relation="unresolved"),
            ],
        ),
        review_reasons=["unknown"],
        diagnostics=dict(lines=1, regions=1, conflicting_native_ids=[2]),
    )
    calls = {}
    c = audit.focused_counts(final, proposal, texts, calls)
    assert calls == {11: 9, 15: 9} and c["focus_cost_or_reservation_nano"] == 18
    assert c["focus_calls"] == 2 and c["focused_reviews"] == c["focused_decisions"] == 1
    assert c["control_lines"] == c["control_conflicts"] == c["native_ids"] == c["regions"] == 1
    assert c["split_ids"] == c["unknown_region_spans"] == c["static_to_any_entry_ids"] == 1
    assert c["unknown_column_spans"] == c["overflow_column_spans"] == c["changed_roles"] == 1
    assert "abc" not in str(c)
    with pytest.raises(ValueError, match="call"):
        audit.focused_counts(final, proposal, texts, calls)
    final["diagnostics"]["conflicting_native_ids"] = [4]
    with pytest.raises(ValueError, match="targets"):
        audit.focused_counts(final, proposal, texts, {})
    final["reuse_approved"] = True
    with pytest.raises(ValueError, match="Detached"):
        audit.focused_counts(final, proposal, texts, {})


def test_record_ownership_and_abstention_are_different_denominators():
    owners = {
        1: ("mixed", "cargo_canvas"),
        3: ("clerk", "container_schedule_band"),
        4: ("clerk", "bl_number"),
        5: ("unresolved", "cargo_canvas"),
    }
    p = dict(
        cargo_logical_records=[dict(continuation=None, line_ids=[1], record_type="goods_item")],
        unresolved_record_line_ids=[3],
        masks=dict(cargo_logical_records=["unresolved"]),
    )
    c, by_type = audit.records(p, owners)
    assert c["entered_cargo_ids"] == 2
    assert c["record_abstained_ids"] == c["entered_outside_cargo"] == c["recorded_ids"] == 1
    assert by_type["goods_item"]["continuation_unknown"] == 1
    p["unresolved_record_line_ids"].append(5)
    with pytest.raises(ValueError, match="partition"):
        audit.records(p, owners)


def test_nested_geometry_uses_one_page_and_preserves_threshold_boundary():
    owners = {i: ("static", "shipper") for i in range(25)}
    a = dict(
        nonblank_lines=25,
        tolerance_norm=0.012,
        raw_polygon_spills=[1, 4],
        new_after_snap=[2],
        recovered_after_snap=[4],
        polygon_spills=[1, 2],
        polygon_tolerant_spills=[],
        polygon_center_outside=[1],
        box_only_spills=[3],
    )
    b = dict(nonblank_lines=25, tolerance_norm=0.012, strict_spills=[1, 2, 3], post_snap_spills=[])
    regs = [
        dict(
            semantic_role="shipper",
            region_kind="party_box",
            box_norm_canonical=box,
            box_norm_raw_vlm=box,
        )
        for box in ([0, 0, 1, 1], [0.3, 0.3, 0.31, 0.31])
    ]
    p = dict(extent_audit=a, pixel_audit=b, regions=regs)
    c = audit.geometry(p, owners)
    assert (
        c["singleton_repeats"] == c["canonical_overlap_pairs"] == c["polygon_center_outside"] == 1
    )
    assert c["canonical_iou_pairs"] == 0 and c["joint_geometry_or_role_pages"] == 1
    assert c["polygon_spills_below_92_pages"] == 0 and c["box_spills_below_92_pages"] == 1
    a["new_after_snap"] = []
    with pytest.raises(ValueError, match="geometry transitions"):
        audit.geometry(p, owners)


def test_tail_bins_and_no_data():
    assert audit.profile([]) == {"n": 0}
    assert audit.profile(range(1, 101)) == dict(n=100, min=1, max=100, median=50.5, p95=95, p99=99)
    assert [audit.band(n) for n in (0, 1, 2, 3, 4, 511, 512)] == [
        "0",
        "1",
        "2-3",
        "2-3",
        "4-7",
        "256-511",
        "512-1023",
    ]


def test_cell_checks_keep_line_span_and_region_units_separate():
    prior = dict(
        source_sha256="doc",
        source_page_index=2,
        pdf_id="packet",
        proposal_sha256="proposal",
        regions=[
            dict(
                id="r",
                semantic_role="other_ref_box",
                static_line_ids=[3],
                unresolved_line_ids=[],
                clerk_line_ids=[],
                mixed_line_ids=[],
            )
        ],
    )
    binding = dict(task="cell_review", proposal_sha256="proposal", sha256="doc", page_index=2)
    first = dict(
        call_id=2,
        binding=binding,
        training_approved=False,
        cost_or_reservation_nano=1,
        errors=["invalid"],
        previous_attempt=None,
        decisions=None,
    )
    spans = [
        dict(region_id="r", kind="fixed", start=0, end=2),
        dict(region_id="r", kind="entry", start=3, end=5),
    ]
    obs = dict(
        ownership=[dict(native_idx=3, spans=spans)],
        cargo=[],
        unresolved_cargo=[],
        regions=[dict(id="r", instance="primary", semantic_role="bl_number")],
    )
    diag = dict(
        native_count=1,
        span_counts={"fixed": 1, "entry": 1},
        changed_roles=["r"],
        changed_ownership_ids=[3],
        moved_native_ids=[],
        conflicting_native_ids=[],
        prior_records_unmatched=0,
        new_records_unmatched=0,
    )
    final = dict(
        call_id=3,
        binding=binding,
        training_approved=False,
        cost_or_reservation_nano=2,
        errors=[],
        previous_attempt=first,
        decisions=obs,
        diagnostics=diag,
    )
    text = {3: "№: ab"}
    cube = audit.Cube()
    assert audit.cell_counts(first, prior, text, {}, cube)["rejected"] == 1
    assert not list(cube.report())
    c = audit.cell_counts(final, prior, text, {}, cube)
    assert c["cell_calls"] == 2 and c["cell_reviews"] == c["cell_decisions"] == 1
    assert c["cell_cost_or_reservation_nano"] == 3
    assert c["static_to_any_entry_ids"] == c["changed_roles"] == c["split_ids"] == 1
    assert c["native_ids"] == 1 and c["spans_fixed"] + c["spans_entry"] == 2
    assert sum(r["counts"]["lines"] for r in cube.report()) == 1
    spans[1]["start"] = 4
    with pytest.raises(ValueError, match="Detached review span"):
        audit.cell_counts(final, prior, text, {}, audit.Cube())
