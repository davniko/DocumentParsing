"""Exercise physical two-sided proof with the real bounded scanner and PDF matcher."""

import json
from copy import deepcopy

import cv2
import numpy as np
import pytest
from test_r38_rule_audit import _case, _sign
from test_r38_verified_rules import _case_row

from scripts.r38_refine import rule_audit
from scripts.r38_refine import verified_rules as vr
from scripts.r38_supervision import pixels
from scripts.r38_supervision.pixels_support import Corroboration
from scripts.r38_supervision.store import encode, sha


def _sign_again(row, p):
    _sign(p)
    for o in (row, row["rules"], row["ink"], row["allocation"]):
        o["proposal_sha256"] = p["proposal_sha256"]
    row["allocation"]["ink_sha256"] = sha(encode(row["ink"]))


def _fixture(slot=2):
    row, p, page = _case_row()
    # The first cell abuts a foreign OCR box. Its own scan must stop at 300.
    # Reverse the setup for leading sides and transpose for horizontal rules.
    _, _, _, vec, _ = _case()
    axis = slot % 2
    sign = 1 if slot >= 2 else -1
    x = 300
    other = (slot + 2) % 4

    def pt(x, y):
        return [x, y] if not axis else [y, x]

    box1 = pt(100, 200) + pt(300, 400)
    box2 = pt(300, 200) + pt(500, 400)
    boxes = (box1, box2) if sign > 0 else (box2, box1)
    gray = np.full((1000, 1000), 255, np.uint8)
    view = gray if axis else gray.T
    # Anti-aliasing covers just part of the near row, while its neighbour is solid.
    view[x - (sign > 0), 200:290] = 40
    view[x - (sign < 0), 200:400] = 0
    scan = pixels.Direction.from_lab(
        cv2.cvtColor(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2LAB),
        np.zeros_like(gray),
        200,
        axis == 0,
    )
    vec["objects"][0].update(
        stroke_width=0,
        segments=[["M", *pt(x + sign * 0.4, 200), False], ["L", *pt(x + sign * 0.4, 400), False]],
    )
    index = Corroboration(page, vec, None)
    regions = []
    near = sorted([x, x + sign * 20])
    text = pt(near[0], 250) + pt(near[1], 270)
    for i, box in enumerate(boxes):
        edges = {}
        j = other if i else slot
        for k, edge in enumerate(vr._SIDES):
            if k == j:
                detail = pixels._side(scan, box, k, True, [text] if i else [], [] if i else [text])
                index.compare_rule(axis, detail)
            else:
                d = 1 - k % 2
                detail = dict(
                    status="no_supported_rule",
                    weight="none",
                    span_px=[box[d] + 10, box[d + 2] - 10],
                )
            edges[edge] = detail
        regions.append(
            dict(
                id=f"R0{i + 1}",
                bounds_px=[edges[e].get("canonical_px", box[k]) for k, e in enumerate(vr._SIDES)],
                edge_details=edges,
                borders={k: e["weight"] for k, e in edges.items()},
                vlm_borders={k: k == vr._SIDES[j] for k in edges},
            )
        )
    pixels._share(regions, axis, 1000)
    for r in regions:
        r["box_norm_canonical"] = [v / 1000 for v in r["bounds_px"]]
    p["regions"] = regions
    row["rules"]["regions"] = [
        rule_audit._region(r, gray, rule_audit._declarations(index)[0]) for r in regions
    ]
    row["rules"]["rectangles"] = []
    row["rules"]["deskewed_bgr_sha256"] = row["ink"]["deskewed_bgr_sha256"] = sha(
        memoryview(np.repeat(gray[..., None], 3, axis=2))
    )
    p["cargo_columns"] = []
    p["masks"]["cargo_columns"] = ["unused"] * 7
    p["pixel_audit"]["table_evidence"]["cargo"] = []
    _sign_again(row, p)
    return row, p, page


@pytest.mark.parametrize("slot", range(4))
@pytest.mark.parametrize("reverse", (False, True))
def test_scan_truncated_at_ocr_limit_uses_same_stroke_without_movement(slot, reverse):
    row, p, page = _fixture(slot)
    if reverse:
        p["regions"].reverse()
        row["rules"]["regions"].reverse()
        _sign_again(row, p)
    before = encode([row, p, page])
    i, j = (1, 0) if reverse else (0, 1)
    side, other = vr._SIDES[slot], vr._SIDES[(slot + 2) % 4]
    target = p["regions"][i]["edge_details"][side]
    band = row["rules"]["regions"][i]["edges"][side]
    assert target["measured_px"] == target["outer_limit_px"] == 300
    assert target["support_px"] == 80
    assert vr._positive(band, {}, 1000, 300, target)["reasons"] == ["weak_directional_support"]
    observed = vr.analyze(row, p, page)
    assert before == encode([row, p, page])
    assert json.loads(encode(observed)) == observed == vr.analyze(row, p, page)
    for k, s in [(i, side), (j, other)]:
        reg = observed["regions"][k]
        assert reg == vr._region(k, row, p, page["deskew_wh"], {})
        edge = reg["edges"][s]
        assert edge["coordinate_mask"] and edge["weight_mask"]
        assert edge["status"] == "pdf_and_raster"
        assert edge["center_px"] == 300 and edge["coordinate_norm"] == 0.3
        assert edge["device_hairline"] and edge["weight"] == "hairline"
        assert edge["proof"]["source"] == f"proposal/regions/{k}/edge_details/{s}"
        assert edge["proof"]["band"] == f"row/rules/regions/{k}/edges/{s}"
    proof = observed["regions"][i]["edges"][side]["proof"]
    opposite = observed["regions"][j]["edges"][other]["proof"]
    assert proof["source_width_px"] == 2 and proof["support_px"] == 80
    assert proof["shared_wall"] == dict(opposite, support_px=180)
    assert observed["counts"]["region/pdf_and_raster"] == 2
    assert observed["training_approved"] is observed["reuse_approved"] is False


@pytest.mark.parametrize(
    "fault",
    [
        "no_cutoff",
        "search_ended_earlier",
        "empty_scan",
        "detached_support",
        "unreachable_peak",
        "incompatible_widths",
        "ray",
        "inner_conflict",
        "foreign_limit",
        "no_intent",
        "other_no_intent",
        "missing_intent",
        "displaced",
        "short_span",
        "partial_support",
        "competing",
        "additional_path",
        "clipped",
        "dashed",
        "wrong_pdf",
        "other_wrong_pdf",
        "no_pdf",
        "different_band",
        "outside_core",
        "outside_footprint",
        "source_width",
        "partial_cell",
        "overlapping_contact",
        "other_crossed",
        "changed_allocation",
        "other_changed_allocation",
    ],
)
def test_shared_proof_abstains_when_any_witness_is_missing_or_conflicting(fault):
    row, p, page = _fixture()
    regions = p["regions"]
    logs = row["rules"]["regions"]
    edge = regions[0]["edge_details"]["right"]
    other = regions[1]["edge_details"]["left"]
    a, b = logs[0]["edges"]["right"], logs[1]["edges"]["left"]
    if fault == "no_cutoff":
        edge["outer_limit_px"] += 1
    elif fault == "search_ended_earlier":
        edge["search_px"][1] -= 1
    elif fault == "empty_scan":
        edge["support_px"] = 0
    elif fault == "detached_support":
        edge["support_px"] = 1
    elif fault == "unreachable_peak":
        other["search_px"][1] = 300
    elif fault == "incompatible_widths":
        edge["width_px"] = 4
        for band in (a, b):
            band.update(band_px=[299, 301], center_px=300)
    elif fault == "ray":
        edge["mode"] = "ray"
    elif fault == "inner_conflict":
        edge["inner_limit_px"] = 300
    elif fault == "foreign_limit":
        other["outer_limit_px"] = 300.25
    elif fault == "no_intent":
        regions[0]["vlm_borders"]["right"] = False
    elif fault == "other_no_intent":
        regions[1]["vlm_borders"]["left"] = False
    elif fault == "missing_intent":
        regions[1]["vlm_borders"]["left"] = None
    elif fault == "displaced":
        regions[1]["box_norm_canonical"][0] = 0.3005
    elif fault == "short_span":
        b["span_px"][0] += 1
    elif fault == "partial_support":
        other["support_px"] -= 1
    elif fault == "competing":
        edge["vector_matches"] *= 2
    elif fault == "additional_path":
        for band in (a, b):
            band["paths"][0]["witnesses"] *= 2
    elif fault == "clipped":
        edge["vector_matches"][0]["clipped"] = True
    elif fault == "dashed":
        other["vector_matches"][0]["dashed"] = True
    elif fault == "wrong_pdf":
        edge["vector_matches"][0]["object_id"] = [7]
    elif fault == "other_wrong_pdf":
        other["vector_matches"][0]["object_id"] = [7]
    elif fault == "no_pdf":
        for band in (a, b):
            band.update(paths=[], pdf_status="no_matching_declaration")
    elif fault == "different_band":
        b["peak_samples"] -= 1
    elif fault == "outside_core":
        for band in (a, b):
            band.update(band_px=[299, 300], center_px=299.5)
    elif fault == "outside_footprint":
        edge["width_px"] = 1
    elif fault == "source_width":
        edge["width_px"] = 4
    elif fault == "partial_cell":
        regions[1]["box_norm_canonical"][1] = 0.205
    elif fault == "overlapping_contact":
        region = deepcopy(regions[1])
        region["box_norm_canonical"][1] = 0.299
        regions.append(dict(region, id="R03"))
        logs.append(dict(logs[1], id="R03"))
    elif fault == "other_crossed":
        logs[1]["dimensions"]["width"]["status"] = "crossed_or_coincident"
    elif fault in ("changed_allocation", "other_changed_allocation"):
        rid = "R01" if fault == "changed_allocation" else "R02"
        row["allocation"]["allocation_px"][rid] = [100, 200, 300, 399]
    else:
        raise AssertionError(fault)
    # Isolate side eligibility, including cases the full archive binding
    # would reject as malformed before even reaching this decision.
    observed = vr._region(0, row, p, page["deskew_wh"], {})["edges"]["right"]
    assert observed["reasons"] == ["weak_directional_support"]
    assert not observed["coordinate_mask"] and not observed["weight_mask"]
    assert "shared_wall" not in observed["proof"]
