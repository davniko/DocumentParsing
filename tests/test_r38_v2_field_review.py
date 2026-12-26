"""Focused type challenge tests without real source material."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.r38_v2 import field_review as fr
from scripts.r38_v2 import project, refinement


def submission():
    control = dict(
        rid="R04",
        expected=["shipper", "party_box"],
        answer=dict(r="shipper", k="party_box", unit="single", basis="drawing"),
    )
    label = dict(single=True, semantic_role="port_discharge", region_kind="route_box")
    view = dict(
        status="answered",
        answer=dict(r="port_discharge", k="route_box", unit="single", basis="caption"),
        controls=[control],
    )
    return dict(
        case="L00",
        rid="R03",
        visual=[label, dict(label)],
        prior=None,
        answers=dict(local=view, context=deepcopy(view)),
    )


def page_data():
    r = dict(
        id="R03",
        static_line_ids=[1],
        unresolved_line_ids=[],
        semantic_role="port_loading",
        region_kind="route_box",
    )
    s = dict(semantic_role="port_discharge", region_kind="route_box", instance="primary")
    line = dict(region_id="R03", kind="fixed")
    span = dict(native_idx=1, first=line, second=dict(line), placement_status="matched_proposal")
    return SimpleNamespace(
        manifest=dict(role="F", prior_reader_block=False, benchmark24_block=False),
        proposal=dict(regions=[r]),
        observation=dict(screen=dict(cardinality=dict(unresolved_instances=[]))),
        measurement=dict(
            semantic=dict(
                spans=[span],
                regions=[dict(region_id="R03", canonical_mask="proposed", first=r, second=s)],
            )
        ),
        ml_trace=dict(diagnostics={}),
    )


def test_local_role_after_identity_verification(monkeypatch):
    s = submission()
    p = page_data()
    b = project.base(None, ["R03", "R04"])
    b["region"]["R04"].update(semantic_role="shipper", region_kind="party_box")
    b["region"]["R03"].update(region_kind="route_box", x1=0.1, y1=0.2, x2=0.3, y2=0.5)
    project.apply(b, [], "conditional")
    t = project.pack(b, "conditional")
    monkeypatch.setattr(
        fr.evidence,
        "observations",
        lambda page, targets, task, digest: [(s, targets["regions"][0]["values"])],
    )
    monkeypatch.setattr(fr.evidence, "bound", lambda *a: s)
    (event,) = refinement._combine(t, "conditional", [("field_review", c) for c in fr.claims(p, t)])
    assert event["path"] == ("region", "R03", "semantic_role")
    assert t["regions"][0]["values"]["role_family"] == "destination"
    fr.verify(p, t, event)
    t["regions"][1]["values"]["semantic_role"] = "consignee"
    with pytest.raises(ValueError, match="Changed blind"):
        fr.verify(p, t, event)


@pytest.mark.parametrize(
    "reason",
    ["weak", "unknown", "fragment", "opposed", "other_control", "historic", "control", "missing"],
)
def test_conflicting_context_is_not_a_label(reason):
    r = submission()
    a = r["answers"]["context"]
    if reason == "weak":
        a["answer"]["basis"] = "entered_only"
    elif reason == "unknown":
        a["answer"]["k"] = "unknown"
    elif reason == "fragment":
        a["answer"]["unit"] = "fragment"
    elif reason == "opposed":
        r["visual"][1]["semantic_role"] = "place_delivery"
    elif reason == "other_control":
        a["controls"][0]["rid"] = "R11"
    elif reason == "historic":
        r["prior"] = {"pilot": dict(a["answer"], unit="compound")}
    elif reason == "control":
        a["controls"][0]["answer"]["r"] = "notify"
    else:
        a.update(status="incomplete", answer=None)
    assert fr._corroborated(r) is None


@pytest.mark.parametrize(
    "reason", ["disputed", "entry", "unassigned", "context", "history", "block", "absent"]
)
def test_prior_evidence_cannot_be_overwritten(reason):
    p = page_data()
    pair = ("port_discharge", "route_box")
    assert fr._attributed(p, "R03", pair)
    s = p.measurement["semantic"]
    if reason == "disputed":
        s["regions"][0]["second"]["instance"] = "compound"
    elif reason == "entry":
        s["spans"][0]["second"]["kind"] = "entry"
    elif reason == "unassigned":
        s["spans"].clear()
    elif reason == "context":
        p.manifest["role"] = "R"
    elif reason == "history":
        p.ml_trace["diagnostics"].update(type_veto={"R03": ["pdf_disagreement"]})
    elif reason == "block":
        p.manifest["prior_reader_block"] = True
    else:
        pair = ("place_delivery", "route_box")
    assert not fr._attributed(p, "R03", pair)
