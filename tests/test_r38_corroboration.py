"""Tampered post-merge targets can still be type-correct and geometrically valid."""

from copy import deepcopy

import pytest
from test_r38_layout_targets import payload, put

from scripts.r38_refine import attribute_targets, corroboration, masks
from scripts.r38_supervision.store import encode, sha


def slots():
    return [dict(k=i, **dict.fromkeys(masks.COLUMN)) for i in range(masks.TRACK_COUNT)]


def local():
    ref = dict(sha256="b" * 64, page_index=0, proposal_sha256="q")
    safe = dict(training_approved=False, reuse_approved=False)
    obs = dict(
        principal=dict(carrier_tier=None, doc_type=None),
        controls=dict(
            controls=dict.fromkeys(masks.CONDITION), evidence=dict(form_style=dict(source=None))
        ),
        columns=dict(
            tables={
                t: dict(status="unresolved", reasons=["no_second_reading"], slots=slots())
                for t in masks.TABLES
            }
        ),
        chrome=dict(regions=[dict(id="R01", static_chrome_kind=None, caption_placement=None)]),
    )
    o = dict(
        **ref,
        local=obs,
        alternate=None,
        inventory=dict(tables={name: dict(candidate_unused=[]) for name in masks.TABLES}),
        absence=dict(absence_confirmed=False),
    )
    r = dict(
        id="R01",
        semantic_role="shipper",
        static_chrome_kind="caption_only",
        caption_placement="top_left",
        static_line_ids=[2],
        mixed_line_ids=[],
        unresolved_line_ids=[],
    )
    p = dict(
        native_ref=ref,
        proposal_sha256="q",
        role="F",
        page_index=0,
        regions=[r],
        form_style="full_ruled",
        doc_type=None,
        carrier_tier=None,
        has_freight_table=False,
        freight_columns=[],
    )
    identity = dict(
        **safe,
        carrier_tier=None,
        doc_type=None,
        conflicts=[],
        proof={k: dict(line_ids=[], source=None) for k in ("carrier_tier", "doc_type")},
    )
    info = dict(**safe, proposal_sha256="q", review_sha256=None, identity=identity, counts={})
    row = dict(
        **ref,
        annotation_lane="development",
        attribute_call_id=None,
        attribute_evidence=info,
        alternate_sha256=None,
        warnings=[],
    )
    d = payload()
    put(d["conditioning"], has_freight_table=None)
    return p, dict(ref), o, row, d, None


def direct():
    p, m, o, row, d, _ = local()
    inp = dict(
        id="R01",
        basis="fixed",
        static_chrome_kind="caption_only",
        caption_placement="top_left",
        line_ids=[2],
    )
    q = dict(
        doc_type=None,
        carrier_tier=None,
        regions=[inp],
        missing=[],
        form_style="full_ruled",
        form_cells=["R01"],
        tables={
            t: dict(line_ids=[], region_id=None, groups=None, headings=None, present=None)
            for t in masks.TABLES
        },
        has_freight_table=None,
    )
    a = dict(binding=dict(m), training_approved=False, errors=[], decisions=q, call_id=8)
    row["attribute_call_id"] = 8
    style = dict(
        blocks=[],
        conflicts=[],
        form_style="full_ruled",
        proof=dict(
            source="cited_majority_three_sides_and_shared_grid",
            prior=None,
            region_count=1,
            comparison="agree",
            form_cells=["R01"],
            three_or_more_sides=["R01"],
        ),
    )
    chrome = dict(
        R01=dict(
            static_chrome_kind="caption_only",
            caption_placement="top_left",
            conflicts=[],
            proof=dict(
                region_index=0,
                cited_ids=[2],
                label_ids=[2],
                kind_basis="field_stationery",
                placement_basis="upper_left_footprint",
            ),
        )
    )
    tables = dict(
        proposal_sha256="q",
        training_approved=False,
        reuse_approved=False,
        tables={
            t: dict(
                status="withheld",
                block_track=False,
                block_presence=False,
                conflicts=[],
                present=None,
                headings=None,
                slots=slots(),
                proof=dict(
                    prior_status="unresolved",
                    header_ids=[],
                    review_id=None,
                    review_groups=None,
                    review_citations=[],
                ),
            )
            for t in masks.TABLES
        },
    )
    visible = dict(
        **m,
        annotation_lane="development",
        training_approved=False,
        reuse_approved=False,
        transfer_approved=False,
        scope="visible_legal_groups_only",
        closed=False,
        count=None,
        proof=None,
        status="not_legal_page",
    )
    row["attribute_evidence"].update(
        style=style, chrome=chrome, tables=tables, visible_inventory=visible
    )
    return p, m, o, row, d, a


def merge(case):
    _, _, _, row, d, a = case
    info = row["attribute_evidence"]
    q = a["decisions"] if a else None
    if a:
        info["review_sha256"] = sha(encode(a))
    if q:
        info["tables"]["decision_sha256"] = sha(encode(q))
    counts = attribute_targets.merge(
        d, q, info["identity"], info.get("style"), info.get("chrome"), info.get("tables")
    )
    info["counts"] = dict(counts)
    row["warnings"].extend("attribute_" + k for k in counts if k.startswith("disputed/"))
    masks.validate(d)
    corroboration.validate(*case)
    return case


@pytest.mark.parametrize(
    "change",
    [
        lambda r, d, e: r.update(attribute_call_id=7),
        lambda r, d, e: e.update(review_sha256="stale"),
        lambda r, d, e: e.update(training_approved=True),
        lambda r, d, e: e.pop("identity"),
        lambda r, d, e: e.update(counts={}),
        lambda r, d, e: e["tables"].update(decision_sha256="stale"),
        lambda r, d, e: e["visible_inventory"].update(count=1),
        lambda r, d, e: e["visible_inventory"].update(transfer_approved=True),
        lambda r, d, e: e["style"]["proof"].update(source=None),
        lambda r, d, e: e["style"].update(blocks=["borderless_conflict"]),
        lambda r, d, e: e["chrome"]["R01"]["proof"].update(label_ids=[3]),
        lambda r, d, e: e["chrome"]["R01"]["proof"].update(
            placement_basis="upper_center_quantized"
        ),
        lambda r, d, e: put(d["regions"][0], static_chrome_kind="brand_chrome"),
        lambda r, d, e: put(d["regions"][0], caption_placement=None),
        lambda r, d, e: put(d["conditioning"], has_freight_table=True),
        lambda r, d, e: put(d["conditioning"], doc_type="SWB"),
        lambda r, d, e: put(d["conditioning"], carrier_tier="large_carrier"),
        lambda r, d, e: put(d["conditioning"], form_style="borderless_overlay"),
        lambda r, d, e: put(d["tables"]["container"][0], used=True),
    ],
)
def test_catch_individually_typed_mutations(change):
    case = merge(direct())
    row, d = case[3:5]
    change(row, d, row["attribute_evidence"])
    masks.validate(d)
    with pytest.raises(ValueError):
        corroboration.validate(*case)


def test_proof_is_independent_of_merge_and_does_not_mutate(monkeypatch):
    cases = [merge(local()), merge(direct())]
    assert corroboration in corroboration.modules()
    monkeypatch.setattr(attribute_targets, "merge", pytest.fail)
    monkeypatch.setattr(attribute_targets, "supplement", pytest.fail)
    for case in cases:
        before = deepcopy(case)
        assert corroboration.validate(*case) is None
        assert before == case


def test_failed_reading_preserves_principal():
    p, m, o, row, d, _ = local()
    p.update(
        carrier_tier="large_carrier",
        reader_evidence=dict(carrier_tier=dict(line_ids=[0])),
        masks=dict(controls=dict(carrier_tier="proposed")),
    )
    proof = dict(
        line_ids=[0], source="single_read_corroborated", basis="declared_principal_unctad_2026_ii4"
    )
    o["local"]["principal"].update(carrier_tier="large_carrier", proof=dict(carrier_tier=proof))
    info = row["attribute_evidence"]["identity"]
    info["proof"]["carrier_tier"] = dict(proof)
    info["carrier_tier"] = "large_carrier"
    a = dict(call_id=9, binding=dict(m), errors=["schema"], decisions=None, training_approved=False)
    row.update(attribute_call_id=9, warnings=["failed_attribute_review"])
    case = merge((p, m, o, row, d, a))
    assert d["conditioning"]["values"]["carrier_tier"] == "large_carrier"
    info["proof"]["carrier_tier"].update(line_ids=[1])
    with pytest.raises(ValueError):
        corroboration.validate(*case)


def test_identity_and_dynamic_veto_even_if_claim_type_valid():
    p, m, o, row, d, a = direct()
    p["doc_type"] = "MBL"
    q = a["decisions"]
    q["doc_type"] = "SWB"
    q["regions"][0].update(static_chrome_kind=None, caption_placement=None, basis="dynamic")
    witness = row["attribute_evidence"]
    witness["identity"]["conflicts"] = ["doc_type"]
    w = witness["chrome"]["R01"]
    w.update(conflicts=["static_chrome_kind"], static_chrome_kind=None, caption_placement=None)
    w["proof"].update(kind_basis=None, placement_basis=None, label_ids=[])
    o["local"]["controls"]["controls"]["doc_type"] = "MBL"
    o["local"]["chrome"]["regions"][0]["static_chrome_kind"] = "caption_only"
    put(d["conditioning"], doc_type="MBL")
    put(d["regions"][0], static_chrome_kind="caption_only")
    case = merge((p, m, o, row, d, a))
    assert d["regions"][0]["values"]["static_chrome_kind"] is None
    assert d["conditioning"]["values"]["doc_type"] is None
    for target, k, v in [
        (d["regions"][0], "static_chrome_kind", "caption_only"),
        (d["conditioning"], "doc_type", "MBL"),
    ]:
        put(target, **{k: v})
        with pytest.raises(ValueError):
            corroboration.validate(*case)
        put(target, **{k: None})
    w.update(conflicts=[])
    with pytest.raises(ValueError):
        corroboration.validate(*case)


def group_case(closed, old):
    p, m, o, row, d, a = direct()
    h = p["regions"][0]
    h.update(
        semantic_role="cargo_header",
        static_chrome_kind="cargo_col_hdrs",
        caption_placement=None,
        static_line_ids=[2, 3],
        table_columns_resolved=True,
        table_column_headers=[[2], [3]],
    )
    q = a["decisions"]
    q["regions"][0].update(
        static_chrome_kind="cargo_col_hdrs", caption_placement=None, line_ids=[2, 3]
    )
    q["tables"]["cargo"].update(
        present=True, headings=True, region_id="R01", line_ids=[2, 3], groups=[[2], [3]]
    )
    info = row["attribute_evidence"]
    w = info["chrome"]["R01"]
    w.update(static_chrome_kind="cargo_col_hdrs", caption_placement=None)
    w["proof"].update(
        cited_ids=[2, 3],
        label_ids=[2, 3],
        kind_basis="aligned_heading_groups",
        placement_basis=None,
    )
    t = info["tables"]["tables"]["cargo"]
    t.update(status="supported_groups", present=True, headings=True)
    t["proof"].update(
        header_ids=["R01"],
        review_id="R01",
        review_groups=[[2], [3]],
        review_citations=[2, 3],
        closed_count=closed,
    )
    t["slots"][0].update(used=True, x_start=0.1, hdr_left_divider="none", body_left_divider="none")
    t["slots"][1].update(used=True, x_start=0.3 if closed else None, hdr_left_divider="thin")
    if closed:
        for slot in t["slots"][2:]:
            slot["used"] = False
    tracks = [dict(s, native_ids=[i + 2]) for i, s in enumerate(t["slots"][:2])]
    if old:
        prior = o["local"]["columns"]["tables"]["cargo"]
        prior.update(header_id="R01", status="supported_groups", reasons=[])
        prior["slots"][:2] = tracks
        t["proof"].update(source="local.columns", prior_status="supported_groups")
        for i, s in enumerate(tracks):
            put(d["tables"]["cargo"][i], **{k: s[k] for k in masks.COLUMN})
    else:
        p["cargo_columns"] = [dict(x_start=0.1), dict(x_start=0.3)]
        tracks[0].update(basis="first_text_anchor")
        tracks[1].update(
            basis="stroke_center" if closed else None,
            segments=dict(header=dict(weight="thin"), body=dict(weight=None)),
        )
        t["proof"].update(
            source="independent_gap_probe", spans_px=[[1, 2, 3, 4], [4, 2, 6, 4]], tracks=tracks
        )
    return merge((p, m, o, row, d, a))


@pytest.mark.parametrize("old", [False, True])
@pytest.mark.parametrize("closed", [False, True])
def test_group_proof_and_suffix(old, closed):
    case = group_case(closed, old)
    col = case[4]["tables"]["cargo"]
    assert col[2]["values"]["used"] is (False if closed else None)
    proof = case[3]["attribute_evidence"]["tables"]["tables"]["cargo"]["proof"]
    proof["closed_count"] = not closed
    with pytest.raises(ValueError):
        corroboration.validate(*case)
    proof["closed_count"] = closed
    put(col[1], x_start=0.6)
    masks.validate(case[4])
    with pytest.raises(ValueError):
        corroboration.validate(*case)


def test_track_conflict_hides_all_headings():
    p, m, o, row, d, a = direct()
    t = row["attribute_evidence"]["tables"]["tables"]["freight"]
    t.update(
        status="conflict",
        block_track=True,
        block_presence=True,
        conflicts=["presence_disagreement"],
    )
    a["decisions"]["tables"]["freight"].update(present=True)
    a["decisions"]["has_freight_table"] = True
    o["local"]["columns"]["tables"]["freight"]["slots"][0].update(used=True)
    put(d["tables"]["freight"][0], used=True)
    case = merge((p, m, o, row, d, a))
    assert d["tables"]["freight"][0]["values"]["used"] is None
    put(d["tables"]["freight"][0], used=True)
    masks.validate(d)
    with pytest.raises(ValueError):
        corroboration.validate(*case)


def test_supported_absence():
    p, m, o, row, d, a = direct()
    p["reader_evidence"] = dict(has_freight_table=dict(line_ids=[2]))
    t = row["attribute_evidence"]["tables"]["tables"]["freight"]
    t.update(status="supported_absent", present=False, headings=False)
    t["proof"].update(
        source="dual_absence_context", context_id="R01", joint_ids=[2], review_citations=[2]
    )
    for s in t["slots"]:
        s.update(used=False)
    a["decisions"]["tables"]["freight"].update(present=False, headings=False, line_ids=[2])
    a["decisions"]["has_freight_table"] = False
    case = merge((p, m, o, row, d, a))
    assert d["conditioning"]["values"]["has_freight_table"] is False
    assert all(c["values"]["used"] is False for c in d["tables"]["freight"])
    t["proof"]["joint_ids"] = []
    with pytest.raises(ValueError):
        corroboration.validate(*case)


def alternate():
    p, m, o, row, d, a = local()
    p["regions"][0]["semantic_role"] = "freight_charges"
    o["local"].update(
        fill=dict(regions=[dict(fill_style="light_tint")]),
        zeros=dict(regions=[dict(source="measured", n_static_lines_bucket="0")]),
    )
    o["local"]["controls"]["controls"].update(form_style="full_ruled", has_freight_table=True)
    o["local"]["chrome"]["regions"][0].update(static_chrome_kind="none", caption_placement="none")
    o["local"]["columns"]["tables"]["freight"]["slots"][0].update(used=True)
    o["alternate"] = alt = dict(
        proposal_sha256="q",
        training_approved=False,
        reuse_approved=False,
        scope="conditional_physical_alternate",
        changes=[dict(region_id="R01", side="left", edge=dict(coordinate_norm=0.3, weight="thin"))],
        invalidations=dict(
            regions={"R01": ["caption_placement", "static_chrome_kind"]},
            unless_fill_reconfirmed=["fill_style"],
            tables=["freight"],
            conditioning=["form_style", "has_freight_table"],
            if_zero_caption=["n_static_lines_bucket", "caption_h_norm"],
        ),
        fill_recheck=dict(regions={"R01": dict(mask=True, fill_style="none")}),
    )
    row["alternate_sha256"] = alt["observation_sha256"] = sha(encode(alt))
    put(d["regions"][0], x1=0.3, border_left="thin")
    return merge((p, m, o, row, d, a))


@pytest.mark.parametrize(
    "reactivate",
    [
        lambda d: put(d["regions"][0], caption_placement="none"),
        lambda d: put(d["regions"][0], fill_style="light_tint"),
        lambda d: put(d["regions"][0], static_chrome_kind="none"),
        lambda d: put(d["regions"][0], n_static_lines_bucket="0", caption_h_norm=0),
        lambda d: put(d["conditioning"], form_style="full_ruled"),
        lambda d: put(d["conditioning"], has_freight_table=True),
        lambda d: put(d["tables"]["freight"][0], used=True),
        lambda d: put(d["page"], default_border_weight="thin"),
        lambda d: put(d["regions"][0], border_left="medium"),
    ],
)
def test_alternate_removes_unsound_labels(reactivate):
    case = alternate()
    d = case[4]
    reactivate(d)
    masks.validate(d)
    with pytest.raises(ValueError):
        corroboration.validate(*case)


def test_detaching_an_alternate_does_not_restore_original_frame():
    case = alternate()
    case[3].update(alternate_sha256=None)
    with pytest.raises(ValueError):
        corroboration.validate(*case)


def test_positive_legal_inventory_stays_separate_from_padding():
    p, m, o, row, d, a = direct()
    p.update(role="L", page_index=1, primitive_sha256="objects")
    m.update(
        semantic=dict(refs=dict(review_sha256="review")), rules=dict(deskewed_bgr_sha256="raster")
    )
    visible = row["attribute_evidence"]["visible_inventory"]
    proof = dict(
        attribute_decision_sha256=sha(encode(a["decisions"])),
        cell_review_sha256="review",
        primitive_sha256="objects",
        deskewed_bgr_sha256="raster",
        groups=[dict(region_id="R01", changed_pixels=7)],
        all_suppressed_white=True,
        residual_pixels=0,
        changed_pixels=7,
    )
    visible.update(closed=True, count=1, status="closed_visible_legal", proof=proof)
    case = merge((p, m, o, row, d, a))
    assert all(not any(r["mask"].values()) for r in d["regions"][1:])
    proof["groups"][0]["region_id"] = "R02"
    with pytest.raises(ValueError):
        corroboration.validate(*case)


def test_paired_title_has_joint_citation():
    p, m, o, row, d, a = direct()
    p.update(
        doc_type="SWB",
        transport="ocean",
        reader_evidence=dict(doc_type=dict(line_ids=[1, 4])),
        masks=dict(controls=dict(doc_type="proposed")),
    )
    ident = row["attribute_evidence"]["identity"]
    ident.update(doc_type="SWB")
    ident["proof"]["doc_type"].update(
        source="paired_corroborated", basis="waybill_title", line_ids=[1]
    )
    a["decisions"].update(doc_type="SWB", doc_basis="waybill_title", doc_ids=[1])
    case = merge((p, m, o, row, d, a))
    assert d["conditioning"]["values"]["doc_type"] == "SWB"
    ident["proof"]["doc_type"]["line_ids"] = [4]
    with pytest.raises(ValueError):
        corroboration.validate(*case)


@pytest.mark.parametrize("value", ["borderless_overlay", "semi_ruled_horiz", "full_ruled"])
def test_styles_cannot_exchange_proofs(value):
    p, m, o, row, d, a = direct()
    w = row["attribute_evidence"]["style"]
    w["form_style"] = p["form_style"] = a["decisions"]["form_style"] = value
    proof = w["proof"]
    if value == "borderless_overlay":
        proof.update(
            source="all_clear_cuts_majority_uniform_both_axes",
            clear_by_axis=[2, 2],
            uniform_by_axis=[2, 2],
        )
    elif value == "semi_ruled_horiz":
        proof.update(
            source="shared_pdf_separator_and_all_vertical_paper",
            separator=dict(region_id="R01", opposed=["R02"]),
        )
    else:
        proof.update(source="cited_majority_shared_grid", prior="majority_shared_grid")
        o["local"]["controls"]["evidence"]["form_style"].update(source=proof["prior"], both=["R01"])
    case = merge((p, m, o, row, d, a))
    proof["source"] = "unsupported"
    with pytest.raises(ValueError):
        corroboration.validate(*case)


def test_slot_and_proof_cannot_both_shift_from_original_gap():
    case = group_case(True, False)
    table = case[3]["attribute_evidence"]["tables"]["tables"]["cargo"]
    table["proof"]["tracks"][1]["x_start"] = table["slots"][1]["x_start"] = 0.5
    put(case[4]["tables"]["cargo"][1], x_start=0.5)
    masks.validate(case[4])
    with pytest.raises(ValueError, match="gap"):
        corroboration.validate(*case)
