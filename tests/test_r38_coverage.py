"""Verify denominators against synthetic, validated Flow payloads."""

import pytest
from test_r38_layout_targets import payload, put

from scripts.r38_refine import coverage, masks
from scripts.r38_supervision.store import encode


def _add(c, group, *, role="F", prior=False, benchmark=False, held=False, freight=None):
    row = dict(
        annotation_lane="development",
        role=role,
        split="train",
        route="review" if held else "measurements",
        blocks=["held"] if held else [],
        joint_gaps=None if held else [],
        target=None if held else {"file": "synthetic"},
        review_call_id=None,
        attribute_call_id=None,
        prior_reader_block=prior,
        benchmark24_block=benchmark,
        isolation_group_id=group,
        pdf_id=group + "_private",
    )
    if held:
        c.add(row, None)
        return
    data = payload()
    put(data["conditioning"], has_freight_table=freight)
    put(data["regions"][0], fill_style="none")
    if freight is not None:
        for i, slot in enumerate(data["tables"]["freight"]):
            if freight and i == 0:
                put(slot, used=True, hdr_left_divider="none")
            else:
                put(slot, used=False, hdr_left_divider="[UNUSED]", body_left_divider="[UNUSED]")
    c.add(row, dict(targets=masks.validate(data)))


@pytest.mark.parametrize("target", [None, {"file": "synthetic"}])
def test_missing_or_unexpected_payload_does_not_contribute(target):
    row = dict(
        annotation_lane="development", role="F", split="train", route="review", target=target
    )
    c = coverage.Coverage()
    with pytest.raises(ValueError, match="Detached coverage payload"):
        c.add(row, None if target else dict(targets=payload()))
    assert not c.report()["breakdown"]


def test_distinct_flagged_groups_within_each_emitted_population():
    c = coverage.Coverage()
    _add(c, "private_a", prior=True)
    _add(c, "private_a", benchmark=True)
    _add(c, "private_a", role="R", prior=True, benchmark=True)
    _add(c, "private_b", benchmark=True)
    _add(c, "private_c")
    _add(c, "private_d", held=True, prior=True)
    report = c.report()
    assert report == c.report() and b"private" not in encode(report)
    for cut, pages, groups in [
        ("all", 4, 2),
        ("F", 3, 2),
        ("development/R", 1, 1),
        ("measurements", 4, 2),
        ("review", 0, 0),
    ]:
        totals = report["breakdown"][cut]["pages"]
        assert totals["flagged_payloads"] == pages
        assert totals["flagged_groups"] == groups
    assert report["breakdown"]["all"]["pages"]["payloads"] == 5


def test_freight_presence_versus_absence_and_unused_slots():
    c = coverage.Coverage()
    for i, value in enumerate((True, False, False, None)):
        _add(c, str(i), freight=value)
    fields = c.report()["breakdown"]["all"]["fields"]
    control = fields["control/has_freight_table"]
    assert control["class_histogram"] == {"True": 1, "False": 2}
    assert (control["supported"], control["masked"], control["unused"]) == (3, 1, 0)
    assert control["positive_support"] == 1 and control["negative_support"] == 2
    for name in ("freight/used", "freight/hdr_left_divider"):
        slot = fields[name]
        assert slot["positive_support"] == 1
        assert slot["negative_support"] == slot["unused"] == 20
        assert slot["masked"] == 7
    for head in fields.values():
        if "class_histogram" in head:
            assert head["positive_support"] + head["negative_support"] == head["supported"]
    assert fields["region/fill_style"]["positive_support"] == 4
    assert fields["control/doc_type"]["negative_support"] == 0
