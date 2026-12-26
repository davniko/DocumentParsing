"""Integrity and abstention checks for an independent print comparison."""

from copy import deepcopy

import pytest

from scripts.r38_refine import invariance_check
from scripts.r38_supervision.store import encode, sha


def _seal(p, row):
    for d, field in ((p, "proposal_sha256"), (row, "evidence_sha256")):
        d.pop(field, None)
        d[field] = sha(encode(d))


def _pair():
    region = dict(
        id="R01",
        static_line_ids=[0, 1, 7],
        clerk_line_ids=[2, 3],
        unresolved_line_ids=[4],
        mixed_line_ids=[5, 6],
        mixed_line_splits=[
            dict(line_id=5, clerk_span=[5, 11], static_span=[0, 4]),
            dict(line_id=6, clerk_span=[5, 6], static_span=[7, 11]),
        ],
    )
    source = dict(sha256="src", page_index=8)
    shared = dict(role="R", use="bill", split="train", training_approved=False)
    binding = dict(
        **source,
        **shared,
        owner=["owner", 1],
        split_group_id="g",
        isolation_group_id="iso",
        family_group_id=None,
        disposition="development",
        development_eligible=True,
    )
    ref = dict(**source, record_sha256="rec", raster_sha256="raster", logical_index=2)
    p = dict(
        **shared,
        split_binding=binding,
        native_ref=ref,
        source_sha256="src",
        source_page_index=8,
        page_index=2,
        primitive_sha256="pdf",
        raster_sha256="raster",
        reader_errors=[],
        regions=[region],
    )
    kinds = [
        {"changed_print": 1},
        {"changed_overlap": 1, "repeated_caption_candidate": 1},
        {"repeated_caption_candidate": 2},
        {"repeated_print": 2},
        {"ocr_disagreement": 1},
    ]
    row = dict(
        **binding,
        primitive_sha256="pdf",
        raster_sha256="raster",
        logical_index=2,
        native_record_sha256="rec",
        status="comparable",
        peer_group_count=2,
        nonblank_indices=list(range(8)),
        matched_rule_indices=[1, 4],
        caption_cleared=False,
        loss_mask=False,
        lines=[dict(native_idx=i, peer_group_counts=x) for i, x in enumerate(kinds)],
        counters=[
            dict(
                native_idx=i,
                syntax="bare_fraction" if i == 1 else "page_label",
                standalone=i != 7,
                numeric_spans=[[5, 6], [10, 11]],
            )
            for i in [0, 1, 5, 6, 7]
        ],
    )
    _seal(p, row)
    return p, row


def test_independent_comparison_is_pure_and_preserves_ambiguity():
    p, row = _pair()
    original = deepcopy((p, row))
    report = invariance_check.analyze(p, row)
    assert (p, row) == original
    assert not report["training_approved"]
    assert report["matched_rule_count"] == 2
    assert report["counts"]["static_on_changed_print"] == 2
    assert report["counts"]["counter_digits_in_static"] == 2
    assert report["counts"]["ambiguous_numeric_mentions"] == 2
    assert report["counts"]["clerk_on_repeated_caption_candidate"] == 1
    assert report["counts"]["ocr_disagreement_on_identical_ink"] == 1
    assert report["counts"]["conflicting_caption_evidence"] == 1
    assert report["evidence"][5]["counters"][0]["assignment"] == "inside_clerk_span"
    assert report["evidence"][6]["counters"][0]["assignment"] == "overlaps_static_span"
    assert {f["native_idx"] for f in report["flags"]} == {0, 1, 2, 4, 6}
    assert encode(report)


def test_failed_proposal_never_assigns_counter_or_caption():
    p, row = _pair()
    p.update(regions=None, reader_errors=["invalid"])
    _seal(p, row)
    report = invariance_check.analyze(p, row)
    assert report["status"] == "reader_failed"
    assert all(r["assignment"] is None for r in report["evidence"])
    assert "counter_digits_in_static" not in report["review_reasons"]


@pytest.mark.parametrize(
    "error",
    ["tampered", "heldout", "detached", "permitted", "missing", "duplicate", "mixed", "orphan"],
)
def test_corrupt_inputs_rejected(error):
    p, row = _pair()
    r = p["regions"][0]
    if error == "heldout":
        p["split"] = p["split_binding"]["split"] = row["split"] = "val"
    if error == "detached":
        p["native_ref"]["record_sha256"] = "different"
    if error == "permitted":
        row["caption_cleared"] = True
    if error == "missing":
        r["static_line_ids"].pop()
    if error == "duplicate":
        r["clerk_line_ids"].append(1)
    if error == "mixed":
        r["mixed_line_splits"].pop()
    if error == "orphan":
        row["lines"][0]["native_idx"] = 999
    _seal(p, row)
    if error == "tampered":
        row["matched_rule_indices"] = []
    with pytest.raises(ValueError):
        invariance_check.analyze(p, row)
