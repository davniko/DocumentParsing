"""Exercise independent secondary cells through the real local writer and readback."""

import json
from copy import deepcopy

import pytest
import test_r38_local_certificate_audit as harness
from test_r38_layout_targets import put
from test_r38_local_targets import _assemble, _records
from test_r38_track_scope import _review

from scripts.r38_refine import (
    cell_scope,
    local_isolation,
    local_targets,
    secondary_cells,
    track_scope,
)
from scripts.r38_refine import local_certificate_audit as audit
from scripts.r38_supervision.store import encode, sha


def _case(*, variant="freight", assigned=False, columns=3, second=None, held=False):
    p, m, o, row = _records(
        second=second,
        variant=variant,
        assigned=assigned,
        columns=columns,
        ungrouped=True,
        cargo="fused" if held else "ordinary",
    )
    loc = o["local"]
    for i in [2, 3] if variant == "container" else [2]:
        h = p["regions"][i]
        h["region_kind"] = "container_band" if variant == "container" else "freight_table"
        h["ownership_confidence_mask"] = {str(j): "proposed" for j in h["static_line_ids"]}
        if i == 3:
            h["clerk_line_ids"], h["static_line_ids"] = h["static_line_ids"], []
        for side in ("first", "second"):
            m["semantic"]["regions"][i][side]["region_kind"] = h["region_kind"]
    loc["owners"]["spans"] = [
        dict(region_id=a["first"]["region_id"], native_idx=a["native_idx"], layout_supported=True)
        for a in m["semantic"]["spans"]
    ]
    del p["proposal_sha256"]
    p["proposal_sha256"] = sha(encode(p))
    for obj in (
        m,
        o,
        o["screen"],
        o["font"],
        o["inventory"],
        o["absence"],
        m["semantic"]["refs"],
        m["allocation"],
        loc["controls"],
        loc["columns"],
        row["role_anchor"],
    ):
        obj["proposal_sha256"] = p["proposal_sha256"]
    return p, m, o, row


def _physical(p, m, o, page, excluded):
    return dict(
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
        blocked_regions=sorted(excluded),
        reasons={rid: [dict(reason="requested")] for rid in sorted(excluded)},
    )


def _before(**kwargs):
    p, m, o, row = _case(**kwargs)
    tables = track_scope.analyze(p, m, o)
    cells = cell_scope.analyze(p, m, o, None)
    proof = dict(cells=cells, tables=tables)
    lost = set(tables["blocked_regions"]) | set(cells["blocked_regions"])
    return p, m, o, row, proof, lost


@pytest.mark.parametrize("final", [True, False])
@pytest.mark.parametrize("variant", ["freight", "container"])
def test_writer_and_independent_audit_preserve_only_region(monkeypatch, tmp_path, final, variant):
    monkeypatch.setattr(harness, "_records", lambda **kw: _case(variant=variant, held=True, **kw))
    root, _, pin = harness._build(tmp_path, monkeypatch, final=final)
    i = json.loads((root / "index.jsonl").read_bytes())
    proof = json.loads((root / i["trace"]["file"]).read_bytes())["proof"]
    payload = json.loads((root / i["target"]["file"]).read_bytes())
    d = payload["targets"]
    ids = {"R03", "R04"} if variant == "container" else {"R03"}
    assert proof["secondary"]["regions"].keys() == ids
    assert (
        set(proof["secondary"]["prior"])
        == ids | {"R01", "R02"}
        == set(proof["tables"]["blocked_regions"])
    )
    assert set(proof["erased"]) == {"R01", "R02"} and proof["erased_tracks"] == ["cargo", variant]
    assert all(not any(s["mask"].values()) for s in d["tables"][variant])
    assert not d["conditioning"]["mask"]["form_style"]
    assert not d["conditioning"]["mask"]["has_freight_table"]
    for rid in ids:
        token = d["regions"][d["region_order"].index(rid)]
        assert token["mask"]["semantic_role"] and token["mask"]["region_kind"]
    assert all(not any(s["mask"].values()) for s in d["tables"]["cargo"])
    assert payload["training_approved"] is False
    assert secondary_cells in audit.modules()
    audit.run("build", 3, pin, final)
    audit.run("verify", 3, pin, final)


@pytest.mark.parametrize("field", ["table", "control", "proof", "region", "unrelated"])
def test_even_resigned_reactivations_rejected(monkeypatch, tmp_path, field):
    monkeypatch.setattr(harness, "_records", lambda **kw: _case(held=True, **kw))
    root, src, _ = harness._build(tmp_path, monkeypatch)

    def alter(payload, proof):
        d = payload["targets"]
        if field == "table":
            put(d["tables"]["freight"][0], used=True)
        if field == "control":
            put(d["conditioning"], has_freight_table=True)
        if field == "proof":
            proof["secondary"]["regions"]["R03"]["native_ids"] = []
        if field == "region":
            put(d["regions"][2], semantic_role="other_static_box")
        if field == "unrelated":
            proof["secondary"]["regions"]["R05"] = proof["secondary"]["regions"]["R03"]

    pin = harness._tamper(root, src, alter)
    with pytest.raises(ValueError):
        audit.run("build", 3, pin, False)


@pytest.mark.parametrize(
    "damage",
    [
        "alternate",
        "assignment",
        "owner",
        "weak",
        "role",
        "kind",
        "peer",
        "duplicate",
        "alarm",
        "overflow",
        "component",
        "targeted",
        "physical",
        "coupled",
    ],
)
def test_remaining_vetoes_are_not_waived(monkeypatch, damage):
    args = dict(
        assigned=damage == "assignment",
        columns=8 if damage == "overflow" else 3,
        second="initial" if damage == "duplicate" else None,
    )
    p, m, o, _, proof, lost = _before(**args)
    h = p["regions"][2]
    review = None
    if damage == "alternate":
        o["alternate"] = dict(changes=[{}])
    elif damage == "owner":
        next(a for a in o["local"]["owners"]["spans"] if a["region_id"] == "R03")[
            "layout_supported"
        ] = False
    elif damage == "weak":
        h["ownership_confidence_mask"]["40"] = "unresolved"
    elif damage == "role":
        m["semantic"]["regions"][2]["fields"]["semantic_role"] = "disputed"
    elif damage == "kind":
        m["semantic"]["regions"][2]["second"]["region_kind"] = "execution_box"
    elif damage == "peer":
        m["semantic"]["regions"][3]["second"]["peer"] = "R03"
    elif damage == "alarm":
        p["pixel_audit"]["internal_header_rules"]["freight"] = [{}]
    elif damage == "component":
        proof["cells"]["page_objections"] = ["compound_table_anchor"]
    elif damage == "targeted":
        m["targeted"] = {"regions": []}

    def quarantine(p, m, o, page, excluded):
        assert damage in {"physical", "coupled"}
        return _physical(p, m, o, page, excluded | {"R03" if damage == "physical" else "R05"})

    monkeypatch.setattr(local_isolation, "isolate", quarantine)
    assert secondary_cells.after(p, m, o, None, proof, lost, review) == lost
    assert "secondary" not in proof


def test_replay_retains_prior_neighbor_loss_and_detects_citation_changes(monkeypatch):
    p, m, o, row, proof, lost = _before()
    monkeypatch.setattr(local_isolation, "isolate", _physical)
    lost.add("R07")
    kept = secondary_cells.after(p, m, o, None, proof, lost, None)
    assert kept == {"R07"} and lost == {"R07", "R03"}
    d = local_targets.restrict(
        _assemble((p, m, o, row)), excluded=kept, tracks=["freight"], mask_role=True
    )
    track_scope.validate(p, m, o, proof["tables"], d, secondary=(None, proof))
    with pytest.raises(ValueError, match="Active quarantined region"):
        track_scope.validate(p, m, o, proof["tables"], d)
    bad = deepcopy(proof)
    bad["secondary"]["regions"]["R03"]["native_ids"][0] = True
    with pytest.raises(ValueError, match="Unverified secondary cells"):
        track_scope.validate(p, m, o, proof["tables"], d, secondary=(None, bad))
    put(d["tables"]["freight"][0], used=True)
    with pytest.raises(ValueError, match="Active quarantined column"):
        track_scope.validate(p, m, o, proof["tables"], d, secondary=(None, proof))


def _read(p, m, o, variant="freight", band=True):
    review = _review(p, m, o)
    if band:
        review["binding"]["region_units"] = "table_bands_v1"
    decision = review["decisions"]
    decision["form_style"] = None
    tabs = decision["tables"]
    if variant == "container":
        pfx = tabs["container"]
        tabs["container"], tabs["freight"] = tabs["freight"], pfx
        tabs["container"]["line_ids"].append(60)
        decision["has_freight_table"] = False
    for c, h in zip(decision["regions"], p["regions"], strict=True):
        c.update(line_ids=h["clerk_line_ids"] + h["static_line_ids"], caption_placement=None)
    decision["regions"][2]["static_chrome_kind"] = (
        "freight_col_hdrs" if variant == "freight" else "cargo_col_hdrs"
    )
    if variant == "container":
        decision["regions"][3].update(
            basis="entry_only", static_chrome_kind="none", caption_placement="none"
        )
    else:
        tabs["container"]["line_ids"] = [40]
    return review


@pytest.mark.parametrize("final", [True, False])
@pytest.mark.parametrize("variant", ["freight", "container"])
@pytest.mark.parametrize("band", [True, False])
def test_direct_positive_survives_without_track_approval(
    monkeypatch, tmp_path, band, final, variant
):
    fake = harness._fake

    def inputs(*args, **kwargs):
        observation, row = fake(*args, **kwargs)
        s = observation.inputs.s
        k, m, o, _ = next(observation.rows())
        attr = _read(s.proposals[k], m, o, variant, band)
        row["attribute_call_id"] = attr["call_id"] = 2
        s.attributes[k] = attr
        return observation, row

    def no_print(p, m, o, decision, page):
        return {
            c["id"]: dict(conflicts=[], static_chrome_kind=None, caption_placement=None)
            for c in decision["regions"]
        }

    monkeypatch.setattr(harness, "_records", lambda **kw: _case(variant=variant, held=True, **kw))
    monkeypatch.setattr(harness, "_fake", inputs)
    monkeypatch.setattr(audit.attribute_style, "analyze", lambda *a: dict(blocks=[]))
    monkeypatch.setattr(local_targets.attribute_chrome, "analyze", no_print)
    root, _, pin = harness._build(tmp_path, monkeypatch, final=final)
    i = json.loads((root / "index.jsonl").read_bytes())
    proof = json.loads((root / i["trace"]["file"]).read_bytes())["proof"]
    payload = json.loads((root / i["target"]["file"]).read_bytes())
    d = payload["targets"]
    ids = {"R03", "R04"} if variant == "container" else {"R03"}
    assert proof["secondary"]["regions"].keys() == ids
    assert proof["tables"]["attribute_sha256"]
    assert all(not any(s["mask"].values()) for s in d["tables"][variant])
    assert not d["conditioning"]["mask"]["has_freight_table"]
    audit.run("build", 3, pin, final)
    audit.run("verify", 3, pin, final)


@pytest.mark.parametrize(
    ("issue", "kept"),
    [
        ("foreign_cell_citation", set()),
        ("another_cell_cites_anchor", set()),
        ("foreign_track_citation", set()),
        ("cross_table_line", set()),
        ("missing", set()),
        ("failed_review", set()),
        ("underidentified", set()),
        ("header_abstention", set()),
        ("absent", set()),
        ("body_only", set()),
        ("misplaced", set()),
        ("bad_chrome", set()),
        ("compound", set()),
        ("ambiguous_groups", {"R03"}),
        ("merged_groups", {"R03"}),
        ("unconfirmed_body", {"R03"}),
        ("blank_body", {"R03"}),
        ("foreign_body_citation", {"R03"}),
    ],
)
def test_attribute_does_not_replace_region_or_assignment_evidence(monkeypatch, issue, kept):
    body = issue in {"unconfirmed_body", "blank_body", "foreign_body_citation"}
    variant = "container" if body else "freight"
    p, m, o, _ = _case(variant=variant)
    review = _read(p, m, o, variant)
    q = review["decisions"]
    c = q["regions"][2]
    t = q["tables"][variant]
    if issue == "foreign_cell_citation":
        c["line_ids"].append(0)
    elif issue == "another_cell_cites_anchor":
        q["regions"][1]["line_ids"].append(40)
    elif issue == "foreign_track_citation":
        t["line_ids"].append(0)
    elif issue == "cross_table_line":
        q["tables"]["cargo"]["line_ids"].append(40)
    elif issue == "missing":
        q["missing"] = None
    elif issue == "failed_review":
        review.update(decisions=None, errors=["missing_content"])
    elif issue == "underidentified":
        c.update(basis=None, line_ids=[], static_chrome_kind=None)
    elif issue == "header_abstention":
        t.update(present=None, headings=None, region_id=None, line_ids=[], groups=None)
        q["has_freight_table"] = None
    elif issue == "absent":
        t.update(present=False, headings=False, region_id=None, groups=[])
        q["has_freight_table"] = False
    elif issue == "body_only":
        t.update(headings=False, groups=[])
    elif issue == "misplaced":
        t.update(region_id="R04", groups=None)
    elif issue == "bad_chrome":
        c.update(static_chrome_kind="caption_only")
    elif issue == "compound":
        c.update(basis="compound", static_chrome_kind=None)
    elif issue == "ambiguous_groups":
        t["groups"] = None
    elif issue == "merged_groups":
        t["groups"] = [[40, 41], [42]]
    elif issue == "unconfirmed_body":
        t["line_ids"].remove(60)
    elif issue == "blank_body":
        q["regions"][3].update(basis="blank", line_ids=[])
    elif issue == "foreign_body_citation":
        q["regions"][3]["line_ids"].append(0)
    tables = track_scope.analyze(p, m, o, attribute=review)
    cells = cell_scope.analyze(p, m, o, review["decisions"])
    proof = dict(cells=cells, tables=tables)
    lost = set(tables["blocked_regions"]) | set(cells["blocked_regions"])
    monkeypatch.setattr(local_isolation, "isolate", _physical)
    remaining = secondary_cells.after(p, m, o, None, proof, lost, review)
    assert lost - remaining == kept
    assert bool(proof.get("secondary")) == bool(kept)


def test_dropped_or_substituted_attribute_vetoed_before_physical_replay():
    p, m, o, _, proof, lost = _before()
    review = _read(p, m, o)
    proof["tables"] = track_scope.analyze(p, m, o, attribute=review)
    for replacement in (None, dict(review, call_id=1234)):
        with pytest.raises(ValueError, match="Detached secondary attribute read"):
            secondary_cells.after(p, m, o, None, proof, lost, replacement)
