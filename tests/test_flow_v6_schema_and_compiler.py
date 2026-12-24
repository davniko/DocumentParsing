"""Unit tests for Flow v6 corridor-free schema contracts and leak-free corpus compiler."""

from __future__ import annotations

import math

import pytest

from document_ocr.synthesis.flow_v6.corpus_compiler import (
    build_leak_free_split_plan,
    compile_real_page,
)
from document_ocr.synthesis.flow_v6.schema import (
    DEMAND_DIM,
    ELEMENT_CONT_DIM,
    GLOBAL_FRAME_DIM,
    STYLE_CONTEXT_DIM,
    FlowV6DocumentRecord,
    FlowV6Element,
    FlowV6PageRecord,
    PageGlobalFrame,
    StyleContext,
    denormalize_aspect,
    denormalize_font_pt,
    denormalize_line_height,
    encode_text_demand,
    normalize_aspect,
    normalize_font_pt,
    normalize_line_height,
)


def test_style_context_forbids_corridor_and_encodes_17d() -> None:
    ctx = StyleContext(
        form_style="ruled_grid",
        carrier_tier="major_liner",
        document_type="SEA_WAYBILL",
        negotiability="non_negotiable",
        has_logo=True,
        has_stamp=False,
    )
    vec = ctx.to_vector()
    assert vec.shape == (STYLE_CONTEXT_DIM,)
    assert STYLE_CONTEXT_DIM == 17
    assert "corridor" not in ctx.to_dict()
    with pytest.raises(ValueError, match="corridor"):
        StyleContext.from_dict({**ctx.to_dict(), "corridor": "uae"})


def test_physical_normalizations_roundtrip_and_respect_52pt_floor() -> None:
    for pt in (5.2, 7.5, 10.0, 16.0):
        assert math.isclose(denormalize_font_pt(normalize_font_pt(pt)), pt, abs_tol=1e-5)
    assert denormalize_font_pt(normalize_font_pt(2.0)) >= 5.2
    for lh in (1.05, 1.25, 1.65):
        assert math.isclose(denormalize_line_height(normalize_line_height(lh)), lh, abs_tol=1e-5)
    for asp in (0.60, 0.707, 1.0):
        assert math.isclose(denormalize_aspect(normalize_aspect(asp)), asp, abs_tol=1e-5)


def test_leak_free_split_plan_excludes_hard_controls_and_heldout_splits() -> None:
    groups_data = {
        "documents": {
            "d_ctrl_seed": {"reasons": ["protected_equipment"], "quarantined_pages": []},
            "d_ctrl_neighbor": {"reasons": ["protected_component"], "quarantined_pages": []},
            "d_major_clean": {"reasons": ["protected_component"], "quarantined_pages": [1]},
            "d_held_cal": {"reasons": [], "quarantined_pages": []},
            "d_held_diag": {"reasons": [], "quarantined_pages": []},
            "d_held_res": {"reasons": [], "quarantined_pages": []},
            "d_clean_a": {"reasons": [], "quarantined_pages": []},
            "d_clean_b": {"reasons": [], "quarantined_pages": []},
            "d_clean_c": {"reasons": [], "quarantined_pages": []},
            "d_clean_d": {"reasons": [], "quarantined_pages": []},
        },
        "edges": [
            {"sources": ["d_ctrl_seed", "d_ctrl_neighbor"], "reasons": ["equipment"]},
            # Form-only face_and_headings edge must NOT transitively exclude clean liner bill!
            {"sources": ["d_ctrl_seed", "d_major_clean"], "reasons": ["face_and_headings"]},
        ],
    }
    private_rows = [
        {"source": "d_ctrl_seed", "split": "protected", "group": "g_major"},
        {"source": "d_ctrl_neighbor", "split": "protected", "group": "g_major"},
        {"source": "d_major_clean", "split": "protected", "group": "g_major"},
        {"source": "d_held_cal", "split": "calibration", "group": "g_cal"},
        {"source": "d_held_diag", "split": "diagnostic", "group": "g_diag"},
        {"source": "d_held_res", "split": "reserved", "group": "g_res"},
        {"source": "d_clean_a", "split": "train", "group": "g_a"},
        {"source": "d_clean_b", "split": "train", "group": "g_b"},
        {"source": "d_clean_c", "split": "train", "group": "g_c"},
        {"source": "d_clean_d", "split": "regression", "group": "g_d"},
    ]
    plan = build_leak_free_split_plan(groups_data, private_rows, val_fraction=0.25, seed=7)
    assert plan.hard_excluded_docs == frozenset({"d_ctrl_seed", "d_ctrl_neighbor"})
    assert plan.held_out_docs == frozenset({"d_held_cal", "d_held_diag", "d_held_res"})
    assert "d_major_clean" in plan.doc_to_split
    assert plan.doc_quarantined_pages["d_major_clean"] == frozenset({1})
    assert not (set(plan.doc_to_split) & (plan.hard_excluded_docs | plan.held_out_docs))
    train_groups = {plan.doc_to_group[d] for d, s in plan.doc_to_split.items() if s == "train"}
    val_groups = {plan.doc_to_group[d] for d, s in plan.doc_to_split.items() if s == "val"}
    assert not (train_groups & val_groups)


def test_compile_real_page_emits_hierarchical_table_and_valid_roundtrip() -> None:
    obs_doc = {
        "pages": [
            {
                "frame": {
                    "width": 1000,
                    "height": 1400,
                    "effective_dpi": 200.0,
                    "raster_sha256": "a" * 64,
                },
                "regions": [
                    {
                        "box": [50, 50, 450, 90],
                        "chars": 24,
                        "digits": 0,
                        "upper": 20,
                        "blank": False,
                    },
                    {
                        "box": [50, 120, 450, 220],
                        "chars": 85,
                        "digits": 5,
                        "upper": 60,
                        "blank": False,
                    },
                    {
                        "box": [50, 520, 240, 550],
                        "chars": 12,
                        "digits": 0,
                        "upper": 12,
                        "blank": False,
                    },
                    {
                        "box": [260, 520, 700, 550],
                        "chars": 20,
                        "digits": 0,
                        "upper": 20,
                        "blank": False,
                    },
                    {
                        "box": [50, 570, 240, 620],
                        "chars": 11,
                        "digits": 7,
                        "upper": 4,
                        "blank": False,
                    },
                    {
                        "box": [260, 570, 700, 720],
                        "chars": 160,
                        "digits": 10,
                        "upper": 140,
                        "blank": False,
                    },
                    {
                        "box": [50, 1200, 900, 1320],
                        "chars": 180,
                        "digits": 4,
                        "upper": 30,
                        "blank": False,
                    },
                ],
                "topology": {
                    "tracks": [
                        {"box": [50, 50, 240, 1320], "regions": [0, 1, 2, 4, 6]},
                        {"box": [260, 520, 700, 720], "regions": [3, 5]},
                    ],
                    "rows": [
                        {"box": [50, 50, 450, 90], "regions": [0]},
                        {"box": [50, 520, 700, 550], "regions": [2, 3]},
                    ],
                },
                "physical": {
                    "anchors": [{"region": 1, "em": 9.5}, {"region": 5, "em": 8.0}],
                    "rules": [{"axis": "h", "box": [45, 515, 920, 517]}],
                },
            }
        ],
        "graph": {
            "by_path": {
                "documentPatch.parties.shipper.name": [0],
                "documentPatch.containerInformation[0].equipmentIdentifier": [1],
                "documentPatch.goodsItemDetails[0].description": [2],
            },
            "occurrences": [
                {"pieces": [0]},
                {"pieces": [1]},
                {"pieces": [2]},
            ],
            "pieces": [
                {
                    "span": [0, 1, 0, 20],
                    "demand": {"advance_em": [48.0], "nonspace_runs": [[0, 6, [4.5]]]},
                },
                {
                    "span": [0, 4, 0, 11],
                    "demand": {"advance_em": [6.5], "nonspace_runs": [[0, 11, [6.5]]]},
                },
                {
                    "span": [0, 5, 0, 40],
                    "demand": {"advance_em": [92.0], "nonspace_runs": [[0, 8, [5.1]]]},
                },
            ],
        },
        "sequence": {
            "pages": [{"activities": {"party": {"mentions": [0]}, "cargo": {"mentions": [2]}}}]
        },
    }
    tbl_page = {
        "crops": [
            {
                "header": [2, 3],
                "rows": [{"native_indices": [4, 5]}],
                "boxes": [
                    {
                        "label": "table",
                        "score": 0.92,
                        "box": [45, 515, 720, 740],
                        "native_indices": [2, 3, 4, 5],
                    },
                    {
                        "label": "table column header",
                        "score": 0.88,
                        "box": [45, 515, 720, 555],
                        "native_indices": [2, 3],
                    },
                    {
                        "label": "table column",
                        "score": 0.90,
                        "box": [45, 515, 250, 740],
                        "native_indices": [2, 4],
                    },
                    {
                        "label": "table column",
                        "score": 0.91,
                        "box": [255, 515, 720, 740],
                        "native_indices": [3, 5],
                    },
                ],
            }
        ]
    }
    det_page = {
        "detectors": {
            "pp": {
                "boxes": [
                    {
                        "label": "header",
                        "score": 0.95,
                        "box": [50, 50, 450, 90],
                        "native_indices": [0],
                    },
                    {
                        "label": "footer",
                        "score": 0.85,
                        "box": [50, 1200, 900, 1320],
                        "native_indices": [6],
                    },
                ]
            }
        }
    }
    style = StyleContext(
        form_style="semi_ruled", carrier_tier="major_liner", has_logo=False, has_stamp=False
    )
    page = compile_real_page(
        obs_doc=obs_doc,
        page_index=0,
        total_pages=1,
        style=style,
        det_page=det_page,
        tbl_page=tbl_page,
        v5_p0=None,
    )
    assert page is not None
    assert page.has_tatr_table
    assert page.global_frame.to_vector().shape == (GLOBAL_FRAME_DIM,)
    node_types = [el.node_type for el in page.elements]
    assert "cargo_table" in node_types
    assert "cargo_col_header" in node_types
    assert "cargo_col_body" in node_types
    assert "party_shipper" in node_types
    table_idx = node_types.index("cargo_table")
    children = [el for el in page.elements if el.parent_idx == table_idx]
    assert len(children) == 4  # 2 headers + 2 body columns
    assert {c.column_role for c in children} == {"container_id", "description"}
    for el in page.elements:
        assert el.to_cont_vector().shape == (ELEMENT_CONT_DIM,)
        assert len(el.demand) == DEMAND_DIM

    # Strict JSON round-trip validation
    doc = FlowV6DocumentRecord(
        schema_version=1,
        pdf_id="pdf_test",
        source_document_id="doc_test",
        family_group_id="grp_1",
        split="train",
        source_cohort="train",
        label_source="gold_real",
        style=style,
        demand_summary={"n_pages": 1},
        pages=(page,),
    )
    restored = FlowV6DocumentRecord.from_dict(doc.to_dict())
    assert restored.to_dict() == doc.to_dict()
    assert [e.node_type for e in restored.pages[0].elements] == [
        e.node_type for e in doc.pages[0].elements
    ]
    assert encode_text_demand(
        total_chars=0, max_word_em=0.0, total_advance_em=0.0, digit_chars=0
    ) == (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    assert isinstance(FlowV6PageRecord.from_dict(page.to_dict()), FlowV6PageRecord)
    assert isinstance(PageGlobalFrame.from_dict(page.global_frame.to_dict()), PageGlobalFrame)
    assert isinstance(FlowV6Element.from_dict(page.elements[0].to_dict()), FlowV6Element)
