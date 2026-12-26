"""Public, invented geometry and ownership controls for the offline pilot."""

from __future__ import annotations

from copy import deepcopy

import pytest

from scripts.r38_supervision import pilot


def page():
    return dict(
        source_sha256="doc",
        source_page_index=3,
        deskew_wh=[1000, 1000],
        deskew_applied=False,
        optical_skew_deg=0.0,
        ocr_lines=[
            dict(native_idx=0, text=" ", box_deskewed=[1, 1, 3, 5]),
            dict(native_idx=1, text="Ω1 / 1", box_deskewed=[5, 120, 200, 130]),
            dict(native_idx=2, text="x" * 121, box_deskewed=[600, 800, 900, 810]),
        ],
    )


def region(i, box):
    return dict(
        id=f"R{i:02}",
        box_1000=box,
        box_norm_raw_vlm=[v / 1000 for v in box],
        box_norm_canonical=[v / 1000 for v in box],
        region_kind="ref_box",
        semantic_role="other_ref_box",
        orientation="horizontal",
        static_line_ids=[2] if i == 2 else [],
        mixed_line_ids=[1] if i == 1 else [],
        clerk_line_ids=[],
        mixed_line_splits=[dict(line_id=1, static_text="Ω1 /", clerk_text="1")] if i == 1 else [],
    )


def test_full_inputs_retain_unicode_long_lines_and_blank_slots():
    p = page()
    proposal = dict(
        img_wh=p["deskew_wh"],
        deskewed_input=False,
        skew_deg=0.0,
        n_native_lines=2,
        native_lines=[
            dict(native_idx=x["native_idx"], text=x["text"], box=x["box_deskewed"])
            for x in p["ocr_lines"][1:]
        ],
    )
    assert pilot.same_input(p, proposal)
    for position, field, value in [
        (0, "native_idx", 0),
        (0, "text", "Ω1 /  1"),
        (1, "text", "x" * 120),
        (1, "box", [600, 800, 900, 809]),
    ]:
        altered = deepcopy(proposal)
        altered["native_lines"][position][field] = value
        assert not pilot.same_input(p, altered)
    assert len(set(pilot.CASES)) == 11 and "H13" not in pilot.CASES


@pytest.mark.parametrize("bad", ([1, 2], [0, 2], [], [False], [True], [3]))
def test_reject_broken_partition(bad):
    a = region(1, [0, 100, 300, 200])
    b = region(2, [500, 700, 980, 900])
    b["static_line_ids"] = bad
    with pytest.raises(ValueError, match="line assignment"):
        pilot.line_owners(page(), [a, b])


def test_replay_counts_historical_collapse_and_both_regression_directions():
    p = page()
    regs = [region(1, [25, 100, 300, 200]), region(2, [500, 700, 980, 900])]
    owned = pilot.line_owners(p, regs)
    old = dict(regions=deepcopy(regs), post_snap_full_in_pct=100)
    old["regions"][0]["box_norm_canonical"] = [0, 0.125, 0.3, 0.125]
    now = dict(
        regions=deepcopy(regs),
        pixel_audit=dict(
            nonblank_lines=2, tolerance_norm=0.012, strict_spills=[2], post_snap_spills=[2]
        ),
    )
    now["regions"][0]["box_norm_canonical"] = [0, 0.1, 0.3, 0.2]
    now["regions"][1]["box_norm_canonical"] = [0.5, 0.7, 0.8, 0.9]
    counts, ids = pilot.comparison(p, owned, dict(regions=regs), old, now)
    assert counts["historical"]["lines_in_collapsed"] == 1
    assert counts["historical"]["strict_spills"] == 1
    assert counts["historical"]["tolerant_spills"] == 0
    assert counts["current"]["collapsed"] == 0
    assert counts["current"]["below_92pct"] == 1
    assert ids["raw_strict_new_spills"] == [2]
    assert ids["raw_strict_recovered"] == [1]
    assert ids["historical_tolerant_new_spills"] == [2]
    now["pixel_audit"]["post_snap_spills"] = [1]
    with pytest.raises(ValueError, match="containment"):
        pilot.comparison(p, owned, dict(regions=regs), old, now)


def test_nested_overlaps_and_sidebar_are_counted_separately():
    regs = [region(1, [0, 0, 1000, 1000]), region(2, [510, 710, 520, 720])]
    p = page()
    owned = pilot.line_owners(p, regs)
    counts, _ = pilot.geometry(p, owned, regs, "box_norm_canonical")
    assert counts["overlaps_gt5pct_smaller"] == 1
    assert counts["overlaps_iou_gt1pct"] == 0
    regs[1]["semantic_role"] = "margin_sidebar"
    counts, _ = pilot.geometry(p, owned, regs, "box_norm_canonical")
    assert counts["overlaps_gt5pct_smaller"] == 0


def test_location_is_scoped_and_clerk_offset_is_not_first_substring():
    p = page()
    regs = [region(1, [0, 100, 300, 200]), region(2, [500, 700, 980, 900])]
    owned = pilot.line_owners(p, regs)
    ref = dict(owner=["doc", 1], page_index=3, role="F", page_sha256="page")
    selected = dict(sha256="doc", split="train", **ref)
    spans = [
        dict(page_index=i, native_idx=j, start=a, end=b)
        for i, j, a, b in [(3, 1, 5, 6), (3, 2, 1, 4), (4, 2, 6, 9)]
    ]
    occ = dict(owner=ref["owner"], spans=spans)
    source = dict(
        sha256="doc",
        split="train",
        version="r34_anonymized",
        pages=[ref],
        edit_count=1,
        identifier_count=1,
    )
    item = dict(kind="bill", version="r34_anonymized", occurrences=[occ], corroborated_control=True)
    evidence = dict(source=source, edits=[occ], identifiers=[item])
    result = pilot.history_checks(selected, p, owned, evidence)
    assert result["edit_conflict_lines"] == [2]
    assert result["counts"]["edit_spans"] == 2
    assert result["counts"]["bill_control_without_bl_role"] == 1
    item["corroborated_control"] = False
    assert not pilot.history_checks(selected, p, owned, evidence)["bill_control_roles"]
    occ["owner"] = ["doc", 0]
    with pytest.raises(ValueError, match="historical span"):
        pilot.history_checks(selected, p, owned, evidence)


def test_no_missing_source_default():
    audit = dict(vectors_supplied=True, wired_cells=None, shared_groups=0, table_evidence={})
    with pytest.raises(ValueError, match="physical witness"):
        pilot.physical_evidence(dict(pixel_audit=audit, regions=[]))
    audit["wired_cells"] = 0
    assert pilot.physical_evidence(dict(pixel_audit=audit, regions=[]))["wired_candidates"] == 0
