"""A synthetic two-cell header. Every positive needs all three independent witnesses."""

from copy import deepcopy

import numpy as np
import pytest
from test_r38_focus import case as case

from scripts.r38_refine import completeness
from scripts.r38_supervision import controls
from scripts.r38_supervision.store import encode, sha


def _seal(m, row, p, assets):
    p["primitive_sha256"] = sha(encode(assets["vector"]))
    p["native_ref"]["record_sha256"] = controls._raw_hash(assets["page"])
    p.pop("proposal_sha256", None)
    digest = p["proposal_sha256"] = sha(encode(p))
    for k in (m, row, row["local"]["rules"], row["local"]["columns"]):
        k["proposal_sha256"] = digest
    m["rules"]["deskewed_bgr_sha256"] = row["local"]["fill"]["deskewed_bgr_sha256"] = sha(
        assets["image"].tobytes()
    )


def _edges(box):
    return {
        k: dict(status="pdf_and_raster", center_px=z, coordinate_mask=True)
        for k, z in zip(("left", "top", "right", "bottom"), box, strict=True)
    }


@pytest.fixture
def sample(case):
    page = case[0]
    page.update(width_raw=100, height_raw=60, deskew_wh=[100, 60])
    page["ocr_lines"] = []
    vector = dict(
        sha256="doc",
        page_index=3,
        raster_sha256="raster",
        training_approved=False,
        source_kind="pdf",
        limitations=[],
        objects=[],
    )
    image = np.full((60, 100, 3), 255, np.uint8)
    image[10:51, [10, 50, 90]] = 0
    image[[10, 25, 50], 10:91] = 0
    owners = []
    slots = []
    boxes = []
    rectangles = []
    for n, x in enumerate((10, 50)):
        label = ["Header", "Units"][n]
        bbox = [x + 5, 14, x + 17, 21]
        page["ocr_lines"].append(
            dict(
                native_idx=n,
                detection_index=n,
                box_raw=bbox,
                box_deskewed=bbox,
                polygon_raw=[],
                conf=1,
                text=label,
            )
        )
        image[15:20, x + 6 : x + 16] = 0
        vector["objects"].append(
            dict(
                active=True,
                clipped=False,
                kind="text",
                text=label + " ",
                object_id=[n],
                render_mode=0,
                fill_rgba=[0, 0, 0, 255],
                font_index=1,
                font_size=7,
                matrix=[1, 0, 0, 1, 0, 0],
                quad_raster=[[x + 6, 15], [x + 16, 15], [x + 16, 20], [x + 6, 20]],
            )
        )
        owners.append(
            dict(
                native_idx=n,
                region_id="R01",
                layout_supported=True,
                kind="fixed",
                basis="reread",
                reasons=[],
                start=0,
                end=len(label),
            )
        )
        slots.append(
            dict(
                k=n,
                used=True,
                x_start=0.15 if not n else 0.5,
                native_ids=[n],
                owner_indices=[n],
                basis="stroke_center" if n else "first_text_anchor",
                hdr_left_divider="none" if not n else "thin",
                segments={"header": {"status": "pdf_and_raster"}},
            )
        )
        box = [x, 10, x + 40, 25]
        boxes.append(dict(box_px=box, all_pdf_corroborated=True))
        rectangles.append(dict(index=n, edges=_edges(box)))
    slots.extend(dict(k=n, used=None) for n in range(2, 7))
    cell = dict(
        id="R01",
        semantic_role="freight_charges",
        orientation="horizontal",
        table_columns_resolved=True,
        static_line_ids=[0, 1],
        mixed_line_ids=[],
        unresolved_line_ids=[],
        table_column_headers=[[0], [1]],
    )
    p = dict(
        **{k: v for k, v in page.items() if k != "ocr_lines"},
        regions=[cell],
        visual_defects=[],
        native_ref=dict(sha256="doc", page_index=3),
    )
    anchor = dict(
        region_id="R01",
        status="matched_proposal",
        canonical_mask="proposed",
        second={"instance": "primary"},
        first_same_role=[],
        second_same_role=[],
    )
    m = dict(
        sha256="doc",
        page_index=3,
        semantic={"regions": [anchor]},
        rules={"rectangles": boxes},
        training_approved=False,
        targeted=None,
    )
    table = dict(header_id="R01", status="supported_groups", reasons=[], slots=slots)
    rules = dict(regions=[dict(id="R01", edges=_edges([10, 10, 90, 50]))], rectangles=rectangles)
    row = dict(
        sha256="doc",
        page_index=3,
        annotation_lane="development",
        training_approved=False,
        reuse_approved=False,
        screen={"blocks": []},
        scope={"blocks": []},
        local=dict(
            controls={"blocks": []},
            rules=rules,
            fill={},
            owners={"spans": owners},
            columns=dict(
                tables=dict(
                    freight=table,
                    cargo={"status": "proposed_empty"},
                    container={"status": "supported_empty"},
                )
            ),
        ),
    )
    assets = dict(page=page, image=image, vector=vector)
    _seal(m, row, p, assets)
    return m, row, p, assets


def test_local_evidence_only(sample):
    m, row, p, assets = sample
    assert completeness.needs_assets(row)
    before = encode([m, row, p])
    result = completeness.analyze(m, row, p, **assets)
    assert before == encode([m, row, p])
    assert result["candidate_empty"] == []
    assert result["training_approved"] is result["reuse_approved"] is result["loss_mask"] is False
    assert result["tables"]["cargo"]["candidate_unused"] == []
    assert result["tables"]["container"]["candidate_unused"] == []
    table = result["tables"]["freight"]
    assert table["status"] == "closed_header"
    assert table["candidate_unused"] == [2, 3, 4, 5, 6]
    assert table["proof"]["vertical_px"] == [10, 50, 90]
    assert table["proof"]["rectangle_indices"] == [0, 1]
    assert all(c["ink_pixels"] == 50 for c in table["proof"]["cells"])
    assert "Header" not in repr(result) and "Units" not in repr(result)


@pytest.mark.parametrize("reason", ["unobserved", "unruled", "weak", "only_one", "blocked"])
def test_open_or_unsupported_tracks_do_not_trigger_asset_reads(sample, reason):
    m, row, p, _ = sample
    tab = row["local"]["columns"]["tables"]["freight"]
    if reason == "unobserved":
        tab["status"] = "disputed_groups"
    elif reason == "unruled":
        tab["slots"][1]["basis"] = "open_text_anchor"
    elif reason == "weak":
        tab["slots"][1]["segments"]["header"]["status"] = "paired_raster"
    elif reason == "only_one":
        tab["slots"][1]["used"] = None
    else:
        row["scope"]["blocks"].append("rejected")
    assert not completeness.needs_assets(row)
    out = completeness.analyze(m, row, p)
    assert out["tables"]["freight"]["candidate_unused"] == []


@pytest.mark.parametrize(
    "change",
    [
        "no_recheck",
        "unknown",
        "mixed",
        "chip",
        "new_wall",
        "residual",
        "wrong_pdf",
        "missing_pdf",
        "image",
        "clipped",
        "hidden",
        "extra_text",
        "wrong_region",
        "extra_rect",
        "missing_rect",
        "outer",
        "gap",
        "beyond",
        "empty",
        "abstention",
        "rotated",
        "cropped",
        "unexpected_row",
    ],
)
def test_one_missing_witness_keeps_every_suffix_slot_unknown(sample, change):
    m, row, p, assets = sample
    obj = assets["vector"]["objects"]
    if change == "no_recheck":
        m["semantic"]["regions"][0]["second"] = None
    elif change == "unknown":
        row["local"]["owners"]["spans"][0]["kind"] = "unresolved"
    elif change == "mixed":
        p["regions"][0]["mixed_line_ids"] = [9]
    elif change == "chip":
        assets["image"][11, 50] = 255
    elif change == "new_wall":
        assets["image"][10:26, 26] = 0
    elif change == "residual":
        assets["image"][22, 25] = 254
    elif change == "wrong_pdf":
        obj[1]["text"] = "Units!"
    elif change == "missing_pdf":
        obj.pop()
    elif change == "image":
        obj[1]["kind"] = "image"
    elif change == "clipped":
        obj[1]["clipped"] = True
    elif change == "hidden":
        obj[1]["render_mode"] = 3
    elif change == "extra_text":
        obj.append(deepcopy(obj[1]))
    elif change == "wrong_region":
        row["local"]["owners"]["spans"][0]["region_id"] = "R02"
    elif change == "extra_rect":
        m["rules"]["rectangles"].append(dict(box_px=[30, 10, 50, 25]))
    elif change == "missing_rect":
        row["local"]["rules"]["rectangles"].pop()
    elif change == "outer":
        row["local"]["rules"]["regions"][0]["edges"]["right"]["center_px"] = 92
    elif change == "gap":
        m["rules"]["rectangles"][1]["box_px"][0] = 52
    elif change == "beyond":
        row["local"]["rules"]["rectangles"][0]["edges"]["bottom"]["center_px"] = 27
    elif change == "empty":
        assets["image"][15:20, 16:26] = 255
    elif change == "abstention":
        m["targeted"] = {"headers": [dict(status="abstained")]}
    elif change == "rotated":
        p["regions"][0]["orientation"] = "rotated_ccw_90"
    elif change == "cropped":
        p["visual_defects"] = ["cropped"]
    elif change == "unexpected_row":
        assets["image"][23, 10:91] = 0
    _seal(*sample)
    result = completeness.analyze(m, row, p, **assets)
    assert result["tables"]["freight"]["proof"] is None
    assert result["tables"]["freight"]["candidate_unused"] == []


@pytest.mark.parametrize("target", ["page", "raster", "vector", "proposal", "source", "missing"])
def test_reject_detached_inputs(sample, target):
    m, row, p, assets = sample
    if target == "page":
        assets["page"]["ocr_lines"][0]["text"] = "altered"
    elif target == "raster":
        assets["image"][0, 0] = 0
    elif target == "vector":
        assets["vector"]["objects"].pop()
    elif target == "proposal":
        p["visual_defects"] = ["cropped"]
    elif target == "source":
        row["page_index"] = 8
    elif target == "missing":
        del assets["page"]
    with pytest.raises(ValueError):
        completeness.analyze(m, row, p, **assets)
