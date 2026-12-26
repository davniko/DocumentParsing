"""Cross-evidence vetoes and supported value preservation in the V7 projection."""

from copy import deepcopy

import pytest
from test_r38_layout_targets import payload, put

from scripts.r38_refine import attribute_targets as projection
from scripts.r38_refine import masks


def fixture():
    item = payload()
    case = dict(
        form_style=None,
        has_freight_table=False,
        carrier_tier=None,
        doc_type=None,
        regions=[dict(id="R01", basis="fixed", static_chrome_kind=None, caption_placement=None)],
        tables={name: dict(present=False, groups=[]) for name in masks.TABLES},
        missing=[],
    )
    identity = dict(carrier_tier=None, doc_type=None, conflicts=[])
    style = dict(form_style=None, conflicts=[])
    chrome = {"R01": dict(static_chrome_kind=None, caption_placement=None, conflicts=[])}
    tables = dict(
        tables={
            k: dict(
                present=None,
                block_track=False,
                block_presence=False,
                slots=[
                    dict(
                        k=i, used=None, x_start=None, hdr_left_divider=None, body_left_divider=None
                    )
                    for i in range(7)
                ],
            )
            for k in masks.TABLES
        }
    )
    return item, case, identity, style, chrome, tables


def bound():
    r = dict(sha256="b" * 64, page_index=0, proposal_sha256="q", annotation_lane="development")
    p = dict(
        native_ref=r,
        proposal_sha256="q",
        stratum="comparison",
        use="bill",
        regions=[dict(id="R01")],
    )
    v = dict(binding=dict(r), decisions=fixture()[1], training_approved=False, errors=[])
    return p, r, v


@pytest.mark.parametrize("basis", ["extra", "compound", "fragment"])
def test_new_structure_veto(basis):
    p, r, v = bound()
    v["decisions"]["regions"][0]["basis"] = basis
    data, blocks, warnings, audit = projection.supplement(payload(), None, None, p, None, r, v)
    assert (
        data is None
        and blocks == {"attribute_" + basis}
        and not warnings
        and not audit["training_approved"]
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda v: v["binding"].update(proposal_sha256="detached"),
        lambda v: v["binding"].update(page_index=2),
        lambda v: v.update(training_approved=True),
        lambda v: v["decisions"].update(regions=[]),
        lambda v: v["decisions"]["tables"]["freight"].update(present=True),
        lambda v: v["decisions"]["tables"].pop("cargo"),
        lambda v: v.update(errors=["structural"]),
    ],
)
def test_bad_attachment_rejected(change):
    p, r, v = bound()
    change(v)
    with pytest.raises(ValueError):
        projection.decide(p, r, v)


def test_missing_unsure_and_oversized():
    p, r, v = bound()
    assert projection.decide(p, r, None) == (None, set(), set())
    v["decisions"]["missing"] = None
    assert projection.decide(p, r, v)[2] == {"attribute_uncertain_inventory"}
    v["decisions"]["missing"] = [dict(box_1000=[1, 1, 2, 2])]
    v["decisions"]["tables"]["container"]["groups"] = [[k] for k in range(8)]
    assert projection.decide(p, r, v)[1] == {
        "attribute_missing_regions",
        "attribute_container_overflow",
    }
    v.update(decisions=None, errors=["cell_basis"])
    assert projection.decide(p, r, v) == (None, set(), {"failed_attribute_review"})


def test_single_physical_evidence_and_unconfirmed_fields():
    data, d, i, s, c, t = fixture()
    put(data["conditioning"], form_style="full_ruled")
    i.update(carrier_tier="large_carrier")
    projection.merge(data, None, i, None, None, None)
    assert data["conditioning"]["values"]["carrier_tier"] == "large_carrier"
    assert data["conditioning"]["values"]["has_freight_table"] is False
    old = deepcopy(data)
    d.update(doc_type="MBL")
    projection.merge(data, d, i, s, c, t)
    assert data == old


def test_veto_and_abstention_are_different():
    data, d, i, s, c, t = fixture()
    put(data["conditioning"], doc_type="SWB", form_style="full_ruled")
    d.update(doc_type="HBL", form_style="semi_ruled_horiz")
    i.update(doc_type="SWB")
    t["tables"]["freight"]["block_presence"] = True
    m = projection.merge(data, d, i, s, c, t)
    assert not any(data["conditioning"]["mask"].values())
    assert (
        m["withheld/has_freight_table"] == m["withheld/doc_type"] == m["withheld/form_style"] == 1
    )


def test_cell_order_and_head_granularity():
    data, d, i, s, c, t = fixture()
    data["region_order"].insert(0, "R02")
    put(data["regions"][1], caption_placement="inline_left", orientation="horizontal")
    d["regions"].append(
        dict(id="R02", basis="issuer", static_chrome_kind=None, caption_placement=None)
    )
    c["R02"] = dict(c["R01"], caption_placement="inline_left")
    c["R01"]["conflicts"] = ["caption_placement"]
    counts = projection.merge(data, d, i, s, c, t)
    assert counts["added/caption_placement"] == counts["withheld/caption_placement"] == 1
    assert data["regions"][1]["values"]["orientation"] == "horizontal"
    assert data["regions"][0]["values"]["caption_placement"] == "inline_left"
    assert data["regions"][1]["values"]["caption_placement"] is None
    c.pop("R02")
    with pytest.raises(ValueError, match="attribute witness"):
        projection.merge(data, d, i, s, c, t)


def test_present_not_absent_or_unknown_and_body_without_headers():
    data, d, i, s, c, t = fixture()
    d.update(has_freight_table=True)
    put(data["conditioning"], has_freight_table=None)
    w = t["tables"]["freight"]
    w["present"] = True
    for q in w["slots"]:
        q.update(used=False)
    t["tables"]["container"]["slots"][0].update(used=True)
    projection.merge(data, d, i, s, c, t)
    assert data["conditioning"]["values"]["has_freight_table"] is True
    assert data["tables"]["freight"][0]["values"]["hdr_left_divider"] == "[UNUSED]"
    assert data["tables"]["container"][0]["values"]["used"] is True
    assert data["tables"]["cargo"][0]["values"]["used"] is None


@pytest.mark.parametrize("why", ["first_start", "wrong_group", "explicit_conflict"])
def test_table_conflicts_veto_indexing_independently_of_presence(why):
    data, d, i, s, c, t = fixture()
    d.update(has_freight_table=True)
    put(data["conditioning"], has_freight_table=True)
    f = data["tables"]["freight"]
    put(f[0], used=True, x_start=0.1)
    w = t["tables"]["freight"]
    if why == "first_start":
        w["slots"][0].update(used=True, x_start=0.2)
    if why == "wrong_group":
        w["slots"][0].update(used=False)
    if why == "explicit_conflict":
        w.update(block_track=True)
    projection.merge(data, d, i, s, c, t)
    assert data["conditioning"]["values"]["has_freight_table"] is True
    assert all(not any(r["mask"].values()) for r in data["tables"]["freight"])


@pytest.mark.parametrize(
    "change",
    [
        lambda w: w["slots"][0].update(k=1),
        lambda w: w["slots"][2].update(used=None, x_start=0.25),
        lambda w: w["slots"][0].update(used=False, body_left_divider="thin"),
        lambda w: w["slots"][0].update(used=1),
        lambda w: w["slots"].pop(),
    ],
)
def test_bad_column_witness(change):
    data, d, i, s, c, t = fixture()
    change(t["tables"]["cargo"])
    with pytest.raises(ValueError):
        projection.merge(data, d, i, s, c, t)


def test_no_freight_negative_when_group_proven():
    data, d, i, s, c, t = fixture()
    t["tables"]["freight"]["slots"][0].update(used=True)
    projection.merge(data, d, i, s, c, t)
    assert data["conditioning"]["values"]["has_freight_table"] is None
