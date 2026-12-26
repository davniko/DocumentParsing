from copy import deepcopy

import pytest

from scripts.r38_refine import masks
from scripts.r38_refine import review_effect as effect


def data():
    return dict(
        conditioning={"values": dict(has_freight_table=False)},
        page={"values": dict(aspect_ratio=1.2)},
        region_order=["R02", "R01"],
        regions=[{"values": dict(semantic_role="shipper")}, {"values": dict(semantic_role=None)}],
        tables={name: [{"values": dict.fromkeys(masks.COLUMN)}] for name in masks.TABLES},
    )


def test_ablation_binds_ids_and_distinguishes_false_from_missing():
    a = data()
    b = deepcopy(a)
    b["region_order"].reverse()
    b["regions"].reverse()
    assert effect.compare(a, b, valid=True)["changed"] == 0
    b["regions"][0]["values"]["semantic_role"] = "consignee"
    b["regions"][1]["values"]["semantic_role"] = "notify"
    b["conditioning"]["values"]["has_freight_table"] = None
    b["tables"]["cargo"][0]["values"].update(
        used=False, hdr_left_divider="[UNUSED]", body_left_divider="[UNUSED]"
    )
    c = effect.compare(a, b, valid=True)
    assert c["retained"] == c["changed"] == c["withdrawn/conditioning/has_freight_table"] == 1
    assert c["added"] == 4 and c["absent_after_changed"] == 3 and c["absent_before_changed"] == 0
    assert c["before"] == 3 and c["after"] == 6 and c["replaced/region/semantic_role"] == 1
    rev = effect.compare(b, a, valid=True)
    assert (
        rev["withdrawn"] == 4
        and rev["absent_before_changed"] == 3
        and rev["absent_after_changed"] == 0
    )
    assert rev["added"] == rev["replaced"] == 1


def test_ablation_distinguishes_missing_or_invalid_review_from_veto():
    a = data()
    assert effect.compare(a, None, valid=True)["vetoed_masks"] == 3
    for valid in (True, False):
        assert effect.compare(None, None, valid=valid)["upstream_held"] == 1
        assert effect.compare(a, a, valid=valid)["changed"] == 0
    with pytest.raises(ValueError, match="restoration"):
        effect.compare(None, a, valid=True)
    with pytest.raises(ValueError, match="Invalid answer"):
        effect.compare(a, None, valid=False)
    b = deepcopy(a)
    b["region_order"][0] = "R03"
    with pytest.raises(ValueError, match="Different cells"):
        effect.compare(a, b, valid=True)


@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize("alternate", ["absent", "conflicting", "applied"])
def test_without_question_preserves_context(monkeypatch, block, alternate):
    p = dict(proposal_sha256="q")
    s = type("State", (), {"proposals": {"k": p}})()
    o = dict(alternate=None if alternate == "absent" else {"changes": [1]})
    row = dict(role_anchor={"regions": [2]}, header_alarm=3, blocks=["bad"] if block else [])

    def project(p0, m, o0, roles, alarm):
        assert p0 is p and o0 is o and roles == [2] and alarm == 3 and m == 0
        return (None if block else "base"), row["blocks"], []

    def supplement(d, state, key, p0, m, o0, review):
        assert review is None and d == "base" and state is s and p0 is p and key == "k" and o0 is o
        return "identity", [], [], {}

    def relocal(d, alt, proposal_sha256):
        assert d == "identity" and alt is o["alternate"] and proposal_sha256 == "q"
        return "alternate" if alternate == "applied" else None

    monkeypatch.setattr(effect.layout_targets, "project", project)
    monkeypatch.setattr(effect.attribute_targets, "supplement", supplement)
    monkeypatch.setattr(effect.relocalized, "project", relocal)
    monkeypatch.setattr(masks, "validate", lambda v: v)
    result = effect.without_question(s, "k", 0, o, row)
    assert result == (None if block else "alternate" if alternate == "applied" else "identity")
