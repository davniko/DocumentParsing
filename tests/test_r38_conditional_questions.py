"""Private, network-free tests for secondary queues on conditional receipts."""

import json
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("cv2")
from test_r38_focused import packet as packet
from test_r38_focused import private as private
from test_r38_local_certificate_audit import _build
from test_r38_local_targets import _assemble, _records
from test_r38_recovery_questions import _evidence
from test_r38_revisit import KEY, LATER, THIRD, _data, known_form, pair, seal
from test_r38_revisit import inventory as inventory

from scripts.r38_refine import conditional_questions as q
from scripts.r38_supervision.store import address, encode, sha


def _receipt(tmp_path, monkeypatch, final, **kw):
    _, _, pin = _build(tmp_path, monkeypatch, final=final, **kw)
    ca = q.audit
    obs = ca.observations.Observations(3, "")
    obs.inputs.s.focus = {}
    monkeypatch.setattr(q, "ROOT", tmp_path)
    monkeypatch.setattr(q, "code", ca.code)
    monkeypatch.setattr(q.scope, "snapshot", lambda n: [])
    ca.run("build", 3, pin, final)
    return ca.directory(3, final) / "summary.json"


@pytest.mark.parametrize("final", [True, False])
@pytest.mark.parametrize("hold", [None, "possible_copy"])
def test_verify_authenticated_conditional_rows_and_reject_byte_drift(
    tmp_path, monkeypatch, capsys, final, hold
):
    receipt = _receipt(tmp_path, monkeypatch, final, hold=hold)
    digest = sha(receipt.read_bytes())
    capsys.readouterr()
    q.run("build", 3, digest, final)
    first = json.loads(capsys.readouterr().out)
    q.run("verify", 3, digest, final)
    assert first == json.loads(capsys.readouterr().out)
    assert first["counts"]["dispositions"] == {"cover_without_cell_review": 1}
    if hold:
        assert first["counts"]["all_remaining"][hold] == 1
    assert len(first["files"]) == 5 and all(v["count"] == 0 for v in first["files"].values())
    path = q.audit.local_release.directory(3, final) / "index.jsonl"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed input"):
        q.run("verify", 3, digest, final)


@pytest.mark.parametrize("event", ["stale", "unsafe", "history", "extra", "ancestry", "call"])
def test_invalid_certificate_or_history_rejected(tmp_path, monkeypatch, event):
    receipt = _receipt(tmp_path, monkeypatch, False)
    meta = json.loads(receipt.read_bytes())
    if event == "stale":
        meta["code"] = {}
    if event == "unsafe":
        meta["field_supervision_approved"] = True
    if event == "history":
        monkeypatch.setattr(
            q.scope,
            "snapshot",
            lambda n: [
                (
                    1,
                    dict(task="focus_review", sha256="b" * 64, page_index=0),
                    "unconfirmed",
                    1,
                    None,
                )
            ],
        )
    if event == "extra":
        (receipt.parent / "extra").write_bytes(b"")
    if event == "ancestry":
        meta["parents"]["foreign"] = "a" * 64
    if event == "call":
        monkeypatch.setattr(
            q.scope, "snapshot", lambda n: [(1, dict(task="unknown"), "answered", 1, None)]
        )
    receipt.write_bytes(encode(meta))
    with pytest.raises(ValueError):
        q.run("build", 3, sha(receipt.read_bytes()), False)
    assert not (tmp_path / "conditional-questions-00003").exists()


def _population(x, known=False):
    if known:
        known_form(x)
    pair(x)
    s = NS(
        plan=x.plan,
        ev=NS(corpus=x.plan.corpus),
        members=x.plan.authority,
        proposals=x.proposals,
        checks={},
        pairs={LATER: x.pairs[0]},
        attributes={},
        focus={},
    )
    records = {}
    for k, p in s.proposals.items():
        p["transport"] = "ocean"
        seal(p)
        anchor = dict(
            proposal_sha256=p["proposal_sha256"], regions=[dict(id="R01", supported_role=None)]
        )
        row = dict(
            s.members[k],
            source_decision="bill_measured",
            role_anchor=anchor,
            proposal_sha256=p["proposal_sha256"],
            pair_call_id=x.pairs[0]["call_id"] if k == LATER else None,
            blocks=["mis_staged_page", "page_role_evidence"] if k == LATER else [],
            warnings=[],
        )
        m = dict(
            allocation=dict(after=dict(substantial_overlap_pairs=[], polygon_center_outside=[]))
        )
        proof = dict(erased=[], cells=dict(local_only_reasons=[])) if k != THIRD else None
        records[k] = [
            row,
            dict(scope="base" if k == THIRD else "local", remaining=[]),
            m,
            _evidence(True),
            proof,
            _assemble(_records()),
        ]
        if k != LATER:
            s.checks[k] = dict(
                binding=dict(proposal_sha256=p["proposal_sha256"]),
                status="answered",
                errors=[],
                decisions={"regions": []},
            )
    return s, records


@pytest.fixture
def local_bound(monkeypatch):
    # These synthetic membership fixtures deliberately omit OCR and geometry.
    # The physical witness path has its own end-to-end tests.
    seen = []

    def score(p, m, o, data, proof, page):
        seen.append((p, m, o, data, proof, page))
        return frozenset({("R01", "caption_placement")})

    monkeypatch.setattr(q.attribute_opportunity, "possibilities", score)
    return seen


@pytest.mark.parametrize("known", [False, True])
def test_order_disjoint_attribute_and_cell_questions(inventory, known, local_bound):
    s, pages = _population(inventory, known)
    out, stats = q.queues(s, pages.values())
    assert q.queues(s, reversed(list(pages.values()))) == (out, stats)
    assert [address(r) for r in out["attributes"]] == [THIRD, KEY]
    assert out["attributes"] == out["attributes_base"] + out["attributes_local"]
    assert [address(r) for r in out["later_" + s.members[LATER]["annotation_lane"]]] == [LATER]
    assert stats["later_sources"] == {"local": 1}
    _, _, m, o, proof, data = pages[KEY]
    assert local_bound == [(s.proposals[KEY], m, o, data, proof, s.ev.corpus.page(KEY))] * 2
    assert stats["local_opportunities"]["upper_bound_by_local_rank"] == [1]
    assert all(
        set(r) == {"sha256", "page_index", "proposal_sha256"}
        for group in out.values()
        for r in group
    )


@pytest.mark.parametrize(
    "change,reason",
    [
        ("failed_pair", "unstable_pair"),
        ("disputed", "later_role_not_cleared"),
        ("held", "later_other_hold"),
        ("mixed_hold", "later_role_not_cleared"),
        ("erased", "no_surviving_semantics"),
        ("type", "no_potential_type"),
        ("overlap", "no_surviving_semantics"),
        ("focus", "prior_focus"),
        ("exposed", "exposed_or_held"),
        ("different", "later_identity"),
    ],
)
def test_never_queue_uncontrolled_or_ineligible_later(inventory, change, reason):
    s, pages = _population(inventory)
    row, item, m, _, proof, _ = pages[LATER]
    if change == "failed_pair":
        s.pairs[LATER]["parsed"] = None
    if change in ("disputed", "held", "mixed_hold", "type"):
        item.update(
            scope="held",
            remaining={
                "disputed": ["page_role_evidence"],
                "held": ["another_reason"],
                "mixed_hold": [q._NO_SHAPE, "page_scope_unresolved"],
                "type": [q._NO_SHAPE],
            }[change],
        )
    if change == "type":
        s.proposals[LATER]["regions"][0]["region_kind"] = None
    if change == "erased":
        proof["erased"] = ["R01"]
    if change == "overlap":
        m["allocation"]["after"]["polygon_center_outside"] = [0]
    if change == "focus":
        s.focus[LATER] = {}
    if change == "exposed":
        s.proposals[LATER]["stratum"] = "exposed"
    if change == "different":
        row["warnings"] = ["different_bill_citation"]
    out, stats = q.queues(s, [pages[LATER]])
    assert not any(out.values()) and stats["dispositions"][reason] == 1
    if item["remaining"]:
        assert stats["later_remaining"] == dict.fromkeys(item["remaining"], 1)


def test_controlled_type_recovery_and_stale_pair(inventory):
    s, pages = _population(inventory)
    pages[LATER][1].update(scope="held", remaining=[q._NO_SHAPE])
    pages[LATER][3] = _evidence(False)
    out, stats = q.queues(s, [pages[LATER]])
    assert len(out["later_development"]) == 1 and stats["later_sources"] == {"held": 1}
    s.pairs[LATER]["call_id"] += 1
    with pytest.raises(ValueError, match="pair"):
        q.queues(s, [pages[LATER]])


def test_fragment_only_scope_cannot_gain_print_or_other_questions(inventory):
    s, pages = _population(inventory)
    pages[KEY][4]["cells"] = {"localized_objections": ["instance_fragment"]}
    out, stats = q.queues(s, [pages[KEY]])
    assert not any(out.values()) and stats["dispositions"]["restricted_rectangles"] == 1


def test_attribute_review_guard_and_certified_compound_erasure(inventory, local_bound):
    s, pages = _population(inventory)
    row, _, _, _, proof, _ = pages[KEY]
    row["blocks"] = ["instance_compound"]
    with pytest.raises(ValueError, match="Compound"):
        q.queues(s, [pages[KEY]])
    proof.update(erased=["R02"], cells=dict(local_only_reasons=["instance_compound"]))
    assert len(q.queues(s, [pages[KEY]])[0]["attributes_local"]) == 1
    s.attributes[KEY] = {"errors": ["error"]}
    s.checks[THIRD]["status"] = "unconfirmed"
    out, stats = q.queues(s, [pages[KEY], pages[THIRD]])
    assert out["attributes"] == []
    assert stats["dispositions"] == {"already_attribute_reviewed": 1, "failed_cell_review": 1}


def test_wrong_lane_and_history_binding_fail_closed(inventory):
    s, pages = _population(inventory)
    s.checks[KEY]["binding"]["proposal_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="Detached cell"):
        q.queues(s, [pages[KEY]])
    pages[LATER][0]["annotation_lane"] = "known_form"
    with pytest.raises(ValueError, match="membership"):
        q.queues(s, [pages[LATER]])


@pytest.mark.parametrize("bad", ["classification", "roles", "erasure", "digest"])
def test_controlled_hold_requires_resolved_role_and_exact_erasures(bad):
    proof = dict(
        erased=["R02"],
        issues=["page_role_evidence"],
        retired=["page_role_evidence"],
        cells=dict(blocked_regions=["R02"], blockers=[]),
        counts={"typed": 0, "box": 0},
    )
    row = dict(
        sha256=LATER[0],
        page_index=LATER[1],
        proposal_sha256="b" * 64,
        training_approved=False,
        proof=proof,
        remaining=[q._NO_SHAPE],
    )
    p = dict(regions=[dict(id="R01"), dict(id="R02")], proposal_sha256="b" * 64)
    item = dict(scope="held", remaining=[q._NO_SHAPE], trace={})
    extra = NS(read=lambda *a: row)
    assert q._proof(extra, LATER, item, row, p, False) == (proof, None)
    if bad == "classification":
        proof["counts"]["typed"] = 1
    if bad == "roles":
        proof["retired"] = []
    if bad == "erasure":
        proof["erased"] = []
    if bad == "digest":
        row["proposal_sha256"] = "d" * 64
    with pytest.raises(ValueError):
        q._proof(extra, LATER, item, row, p, False)


def test_later_review_survives_only_for_successful_attribute_candidates(inventory, local_bound):
    s, pages = _population(inventory)
    k = LATER
    s.checks[k] = dict(
        binding=dict(proposal_sha256=s.proposals[k]["proposal_sha256"]),
        status="answered",
        errors=[],
        decisions={"regions": []},
    )
    out, _ = q.queues(s, [pages[k]])
    assert not out["later_development"] and [address(r) for r in out["attributes_local"]] == [k]
    pages[k][-1] = dict(region_order=[], regions=[], tables={})
    assert q.queues(s, [pages[k]])[1]["dispositions"] == {"no_attribute_support": 1}
    pages[k][1].update(scope="held", remaining=[q._NO_SHAPE])
    assert q.queues(s, [pages[k]])[1]["dispositions"] == {"held_after_review": 1}


def _abstained(inventory, key=KEY, *, known=False, fixed=False):
    s, pages = _population(inventory, known)
    page, p = s.ev.corpus.page(key), s.proposals[key]
    cell = p["regions"][0]
    answer = dict(
        page_role="cover_bl",
        page_evidence="Titled face",
        regions=[
            dict(
                **{k: cell[k] for k in ("id", "semantic_role", "region_kind", "orientation")},
                instance="primary",
                peer=None,
                evidence="Top corner",
                fixed=[0] if fixed else [],
                unresolved=[] if fixed else [0],
                issuer=[],
                counter=[],
                status=[],
                entry=[],
                notice=[],
            )
        ],
        splits=[],
        cargo=[],
        unresolved_cargo=[0],
    )
    entries = []
    image = s.ev.corpus.image(key)
    errors = None
    for attempt in (1, 2):
        body = q.recheck.payload(page, p, image, errors)
        binding = q.recheck.binding(page, p, body, attempt)
        entries.append((10 + attempt, binding, "answered", 4, _data(answer)))
        errors = q.recheck.validate(page, p, entries[-1], [])["errors"]
        assert errors == ["ambiguous_or_nonentry_ref=0"]
    raw = q.recheck.replay(page, p, image, entries, [])
    effective, receipt = q.abstention.reconcile(page, p, [], raw, entries[-1])
    assert (receipt is None) is fixed
    s.ev.history = inventory.control
    s.checks[key] = raw
    s.rejections = {key: entries[-1]}
    row, _, m, *_ = pages[key]
    row["review_call_id"] = raw["call_id"]
    m.update(
        semantic=q.resolution.analyze(page, p, effective, []),
        comparison_derivation=receipt,
    )
    return s, pages[key], entries


@pytest.mark.parametrize("key,stage", [(KEY, "local"), (THIRD, "base")])
@pytest.mark.parametrize("known", [True, False])
def test_only_the_blind_attribute_question_uses_measured_reconciliation(
    inventory, local_bound, key, stage, known
):
    s, record, entries = _abstained(inventory, key, known=known)
    raw = s.checks[key]
    before = deepcopy((raw, entries, record))
    out, stats = q.queues(s, [record])
    assert stats["reconciled_questions"] == {stage: 1}
    assert [address(r) for r in out["attributes"]] == [key]
    assert out["attributes"] == out["attributes_" + stage]
    assert set(out["attributes"][0]) == {"sha256", "page_index", "proposal_sha256"}
    assert not out["later_development"] and not out["later_known_form"]
    assert len(local_bound) == int(stage == "local")
    assert (raw, entries, record) == before
    assert raw == q.recheck.replay(
        s.ev.corpus.page(key), s.proposals[key], s.ev.corpus.image(key), entries, []
    )
    assert raw["previous_attempt"]["errors"] == raw["errors"]
    assert raw["decisions"] is None and raw["training_approved"] is False
    sem = record[2]["semantic"]
    assert sem["spans"][0]["second"]["kind"] == "unresolved" and not sem["records"]


@pytest.mark.parametrize(
    "event",
    [
        "line",
        "source",
        "prior",
        "call",
        "digest",
        "owner",
        "placement",
        "cargo",
        "sha",
        "missing",
    ],
)
def test_reconciled_question_rejects_receipt_and_semantic_drift(inventory, local_bound, event):
    s, record, entries = _abstained(inventory)
    row, _, m, *_ = record
    sem = m["semantic"]
    if event == "line":
        m["comparison_derivation"]["lines"] = [False]
    elif event == "source":
        entries[-1][-1]["content"] += " "
    elif event == "prior":
        s.checks[KEY]["previous_attempt"]["errors"] = ["replaced"]
    elif event == "call":
        row["review_call_id"] += 1
    elif event == "digest":
        sem["refs"]["review_sha256"] = "f" * 64
    elif event == "owner":
        sem["spans"][0]["second"]["kind"] = "entry"
    elif event == "placement":
        sem["spans"][0]["placement_status"] = "disputed"
    elif event == "cargo":
        sem["records"].append({})
    elif event == "sha":
        m["comparison_derivation"]["derived_content_sha256"] = "a" * 64
    else:
        s.rejections.clear()
    with pytest.raises(ValueError):
        q.queues(s, [record])
    assert not local_bound


@pytest.mark.parametrize(
    "event,reason",
    [
        ("held", "held_after_review"),
        ("restricted", "restricted_rectangles"),
        ("already", "already_attribute_reviewed"),
        ("unmeasured", "failed_cell_review"),
        ("exposed", "failed_cell_review"),
        ("other_error", "failed_cell_review"),
        ("unrepaired", "failed_cell_review"),
        ("ineligible", "exposed_or_held"),
        ("unsupported", "no_attribute_support"),
        ("fixed", "failed_cell_review"),
    ],
)
def test_reconciliation_preserves_all_existing_holds(inventory, local_bound, event, reason):
    s, record, _ = _abstained(inventory, fixed=event == "fixed")
    row, item, m, _, proof, _ = record
    if event == "held":
        item["scope"] = "held"
    elif event == "restricted":
        proof["cells"]["localized_objections"] = ["instance_fragment"]
    elif event == "already":
        s.attributes[KEY] = {"errors": ["failed"]}
    elif event == "unmeasured":
        m["comparison_derivation"] = None
    elif event == "exposed":
        s.proposals[KEY]["stratum"] = "exposed"
    elif event == "other_error":
        s.checks[KEY]["errors"].append("missing_native=[0]")
    elif event == "unrepaired":
        s.checks[KEY]["previous_attempt"] = None
    elif event == "ineligible":
        row["annotation_holds"] = ["scope"]
    elif event == "unsupported":
        record[-1] = dict(region_order=[], regions=[], tables={})
    out, stats = q.queues(s, [record])
    assert not any(out.values()) and not local_bound
    assert stats["dispositions"] == {reason: 1}
    assert "reconciled_questions" not in stats
    if event == "fixed":
        m["comparison_derivation"] = {"lines": [0]}
        with pytest.raises(ValueError, match="Unreconciled"):
            q.queues(s, [record])
