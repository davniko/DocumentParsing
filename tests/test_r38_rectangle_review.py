"""Replay held and excluded covers through fresh synthetic local certificates."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import test_r38_local_certificate_audit as fixture
from test_r38_isolated_rects import sample as sample

from scripts.r38_refine import rectangle_review as rr
from scripts.r38_supervision.store import encode, sha


def _build(tmp_path, monkeypatch, final=False, **kwargs):
    local, _, digest = fixture._build(tmp_path, monkeypatch, final=final, **kwargs)
    monkeypatch.setattr(rr, "ROOT", tmp_path)
    monkeypatch.setattr(rr, "code", rr.audit.code)
    rr.audit.run("build", 3, digest, final)
    path = rr.audit.directory(3, final) / "summary.json"
    return local, path, sha(path.read_bytes())


def _positive(sample, monkeypatch):
    """Keep the original pixel fixture, and bind its explicit compound-cell hold."""
    p, m, o, claim, _, page = sample
    # A primary cover reading alone leaves the compound on hold. The parallel
    # rectangle audit still reports physical candidates without certifying a page.
    m["semantic"]["page_role"] = dict(first="cover_bl", second=None, status="candidate")
    raw = encode(m)
    claim["measurement"].update(length=len(raw), sha256=sha(raw))
    isolate = rr.audit.local_isolation.isolate
    build = fixture._fake
    calls = []

    def make(monkeypatch, **kwargs):
        obs, row = build(monkeypatch, **kwargs)
        key = fixture.KEY
        s = obs.inputs.s
        s.proposals[key] = p
        s.ev.corpus.page = lambda k: page
        s.checks[key] = dict(call_id=claim["review_call_id"])
        for r in (s.members[key], s.docs[p["pdf_id"]]["pages"][0]):
            r.update(proposal_sha256=p["proposal_sha256"], raster_sha256=p["raster_sha256"])
        obs.inputs.pages[key].update(
            proposal_sha256=p["proposal_sha256"], measurement=claim["measurement"]
        )
        row.update(claim)
        o["packet"] = {}
        row["observation"]["sha256"] = sha(encode(o))
        row["observation"]["length"] = len(encode(o))
        obs.rows = lambda: iter([(key, m, o, row["observation"])])
        monkeypatch.setattr(rr.audit.screen, "screen", lambda *a: o["screen"])
        monkeypatch.setattr(rr.audit.page_scope, "analyze", lambda *a: o["scope"])
        monkeypatch.setattr(rr.audit.local_isolation, "isolate", isolate)

        def replay(*args):
            calls.append(True)
            return claim["role_anchor"]

        monkeypatch.setattr(rr.anchor_roles, "Index", lambda *a: SimpleNamespace(analyze=replay))
        return obs, row

    monkeypatch.setattr(fixture, "_fake", make)
    return calls


@pytest.mark.parametrize("final", [False, True])
def test_private_candidate_binds_original_hold_and_replays_anchors(
    sample, tmp_path, monkeypatch, final
):
    calls = _positive(sample, monkeypatch)
    local, cert, digest = _build(tmp_path, monkeypatch, final=final)
    before = len(calls)
    rr.run("build", 3, digest, final)
    rr.run("verify", 3, digest, final)
    assert len(calls) == before + 2
    root = rr.directory(3, final)
    assert root.name == ("rectangle-review-00003" if final else "rectangle-inspection-00003")
    meta = json.loads((root / "summary.json").read_bytes())
    index = json.loads((root / "index.jsonl").read_bytes())
    raw = (root / "candidates.jsonl").read_bytes()
    candidate = json.loads(raw)
    assert all(r[k] is False for k in rr._DENY for r in [index, candidate, meta])
    assert meta["parents"][cert.parent.name] == digest
    assert meta["use"] == "private_rectangle_review_only"
    assert index["candidate_sha256"] == sha(raw)
    assert index["local_index_sha256"] == sha((local / "index.jsonl").read_bytes())
    assert index["scope"] == "held" and index["status"] == "candidate"
    assert b"PRIVATE ENTRY" not in raw and b"PORT OF LOADING" not in raw
    assert candidate["cells"][0]["id"] == "R07"
    counts = meta["counts"]
    assert counts["all"] == counts["by_cut"]["lane/development"] == counts["by_cut"]["split/train"]
    assert counts["all"]["citations"]["literal_title"] == 1
    assert counts["all"]["candidate_faces"] == counts["all"]["rectangles"] == 1
    assert counts["all"]["roles"] == {"port_loading": 1}
    assert rr in rr.modules()


@pytest.mark.parametrize(
    "hold,status", [(None, "already_local"), ("possible_copy", "no_cell_veto")]
)
def test_no_repeat_and_no_general_hold_override(tmp_path, monkeypatch, hold, status):
    _, _, digest = _build(tmp_path, monkeypatch, hold=hold)
    rr.run("build", 3, digest, False)
    rr.run("verify", 3, digest, False)
    dest = rr.directory(3, False)
    assert (dest / "candidates.jsonl").read_bytes() == b""
    meta = json.loads((dest / "summary.json").read_bytes())
    assert meta["counts"]["all"]["status"] == {status: 1}
    assert meta["counts"]["all"]["held"] == int(bool(hold))


@pytest.mark.parametrize(
    "change",
    [
        "wrong_parent",
        "field_supervision",
        "stale_code",
        "counts",
        "wrong_protocol",
        "final",
        "stale_proof",
        "stale_index",
        "foreign_file",
        "selection",
        "wrong_stage",
    ],
)
def test_invalid_source_fails_before_publication(tmp_path, monkeypatch, change):
    local, path, digest = _build(tmp_path, monkeypatch, hold="possible_copy")
    summary = json.loads(path.read_bytes())
    if change == "wrong_parent":
        summary["parents"]["unrelated"] = "f" * 64
    elif change == "field_supervision":
        summary.update(field_supervision_approved=True)
    elif change == "stale_code":
        summary["code"] = {}
    elif change == "counts":
        summary["counts"]["primary"] = 2
    elif change == "wrong_protocol":
        summary.update(protocol="unknown")
    elif change == "final":
        summary["final"] = True
    elif change == "stale_proof":
        (local / "proofs" / "0000.jsonl").write_bytes(b"{}")
    elif change == "stale_index":
        (local / "index.jsonl").write_bytes(b"{}")
    elif change == "foreign_file":
        (local / "foreign").write_bytes(b"{}")
    elif change == "selection":
        summary.update(selection_sha256="b" * 64)
    elif change == "wrong_stage":
        summary.update(through=True)
    path.write_bytes(encode(summary))
    digest = sha(path.read_bytes())
    with pytest.raises(ValueError):
        rr.run("build", 3, digest, False)
    assert not rr.directory(3, False).exists()


@pytest.mark.parametrize("name", ["index.jsonl", "summary.json", "candidates.jsonl", "extra"])
def test_tampering_with_output_never_changes_replay(tmp_path, monkeypatch, name):
    _, _, digest = _build(tmp_path, monkeypatch)
    rr.run("build", 3, digest, False)
    dest = rr.directory(3, False)
    (dest / name).write_bytes(b"{}")
    with pytest.raises(ValueError):
        rr.run("verify", 3, digest, False)
    assert (dest / name).read_bytes() == b"{}"


@pytest.mark.parametrize(
    "what",
    [
        "detached",
        "injection",
        "masked",
        "approved",
        "repeated",
        "field",
        "role",
        "box",
        "frame",
        "type",
        "pointer",
        "scope",
        "ordinal",
        "atom",
    ],
)
def test_malformed_auxiliary_evidence_rejected(sample, what):
    p, _, o, row, review, _ = sample
    original = rr.isolated_rects.analyze(*sample)
    proof = {"cells": {"blockers": original["cell_blockers"]}}
    altered = deepcopy(original)
    if what == "detached":
        altered["proposal_sha256"] = "other"
    elif what == "injection":
        altered["cells"][0]["text"] = "no"
    elif what == "masked":
        altered["isolation"]["blocked"].append("R07")
    elif what == "approved":
        altered["field_supervision_approved"] = True
    elif what == "repeated":
        altered["cells"] *= 2
    elif what == "field":
        altered["loss_weight"] = 1
    elif what == "role":
        altered["cells"][0]["semantic_role"] = "shipper"
    elif what == "box":
        altered["cells"][0]["box"][0] += 0.01
    elif what == "frame":
        altered["alternate_sha256"] = "other"
    elif what == "type":
        altered["cells"][0]["region_kind"] = "execution_box"
    elif what == "pointer":
        altered["cells"][0]["edges"]["left"] = ["ends"]
    elif what == "scope":
        altered["observation"]["offset"] = 10
    elif what == "ordinal":
        altered["cells"][0]["region_index"] = -1
    elif what == "atom":
        altered["cells"][0]["atom_indices"].pop()
    with pytest.raises(ValueError):
        rr._candidate(altered, row, proof, p, o, review)


@pytest.mark.parametrize(
    "reason", ["outside_lane", "reader_failed", "exposed", "no_support", "other_veto"]
)
def test_each_disposition_is_accounted(sample, reason):
    p, m, o, row, _, page = sample
    # Keep the original compound veto in this sample. A confirmed role
    # can instead enter component_scope, covered separately below.
    m["semantic"]["page_role"] = dict(first="cover_bl", second=None, status="candidate")
    k = fixture.KEY
    s = SimpleNamespace(
        attributes={}, ev=SimpleNamespace(corpus=SimpleNamespace(page=lambda k: page))
    )
    if reason == "outside_lane":
        row.update(annotation_lane="sparse_review")
    if reason == "reader_failed":
        p["reader_errors"] = ["invalid"]
    if reason == "exposed":
        p["stratum"] = "exposed"
    if reason == "no_support":
        page["ocr_lines"][121]["box_deskewed"][0] = 30
    if reason == "other_veto":
        row["blocks"].append("angle_disagreement")
    c = rr.cell_scope.analyze(p, m, o, None)
    item = dict(
        scope="held", target=None, remaining=sorted(set(row["blocks"]) | set(c["blockers"]))
    )
    status, record = rr._assess(SimpleNamespace(s=s), None, k, p, m, o, row, item, dict(cells=c))
    assert status == reason and record is None


def test_held_cover_compares_effective_component_veto(sample, monkeypatch):
    p, m, o, row, _, page = sample
    s = SimpleNamespace(
        attributes={}, ev=SimpleNamespace(corpus=SimpleNamespace(page=lambda k: page))
    )
    raw = rr.cell_scope.analyze(p, m, o, None)
    assert raw["blockers"]
    effective = dict(raw, blockers=[], page_objections=raw["blockers"])
    monkeypatch.setattr(
        rr.audit.component_scope,
        "isolate",
        lambda p, m, o, c: dict(c, blockers=[], page_objections=c["blockers"]),
    )
    item = dict(scope="held", target=None, remaining=["disputed_core"])
    args = (SimpleNamespace(s=s), None, fixture.KEY, p, m, o, row, item)
    assert rr._assess(*args, dict(cells=effective)) == ("no_cell_veto", None)
    with pytest.raises(ValueError, match="Changed local cell veto"):
        rr._assess(*args, dict(cells=raw))


def test_held_maritime_cover_replays_retired_scope(sample, monkeypatch):
    p, m, o, row, _, page = sample
    m["semantic"]["page_role"] = dict(first="cover_bl", second=None, status="candidate")
    s = SimpleNamespace(
        attributes={}, ev=SimpleNamespace(corpus=SimpleNamespace(page=lambda k: page))
    )
    raw = rr.cell_scope.analyze(p, m, o, None)
    expected = dict(
        cells=raw, maritime=dict(remove_blocks=["page_scope_unresolved", "scope_or_transport"])
    )

    def replay(*args):
        args[-1].update(deepcopy(expected))
        return None, raw["blockers"]

    monkeypatch.setattr(rr.audit, "_review", replay)
    item = dict(scope="held", target=None, remaining=raw["blockers"])
    args = (SimpleNamespace(s=s), None, fixture.KEY, p, m, o, row, item)
    assert rr._assess(*args, expected) == ("other_veto", None)
    with pytest.raises(ValueError, match="Changed cover scope evidence"):
        rr._assess(*args, dict(expected, maritime={}))
    item["remaining"] = ["foreign_hold"]
    with pytest.raises(ValueError, match="Changed cover vetoes"):
        rr._assess(*args, expected)
