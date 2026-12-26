"""Entirely in-memory joins, audit receipts and adversarial scope checks."""

import json
import sqlite3
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("cv2", reason="R38 physical measurements require OpenCV")

from scripts.r38_refine import audit, evidence, scope
from scripts.r38_supervision import reader_schema, store, transport

FACE = ("private-owner", 4)
RIDER = ("private-linked", 7)
FAILED = ("private-failed", 0)
PENDING = ("private-unread", 1)
LOCAL = ("private-fragment", 2)
FIXED = ("private-art", 3)
VALIDATION = ("private-validation", 0)
RESERVE = ("private-transfer", 0)
DENIED = ("private-acceptance", 0)
READS = {FACE, RIDER, FAILED}
LIMITED = {LOCAL, FIXED}
HOLDS = {VALIDATION, RESERVE, DENIED}
THROUGH = 6
PIN = "snapshot"
NAME = "extraction-00006"
PEERS = "invariance_membership"


def _forbidden(*args, **kwargs):
    pytest.fail("Unexpected project data, publication, service or ledger access")


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setattr(sqlite3, "connect", _forbidden)
    monkeypatch.setattr(transport.httpx.Client, "send", _forbidden)
    for target, names in (
        (transport, ("init", "reserve", "finish", "records", "submit")),
        (evidence.acquire, ("pinned", "Corpus")),
        (evidence, ("table", "read_checked")),
        (evidence.release, ("Evidence",)),
        (scope, ("Inventory", "snapshot")),
        (audit, ("code", "save")),
    ):
        for name in names:
            monkeypatch.setattr(target, name, _forbidden)


def _address(key):
    return dict(sha256=key[0], page_index=key[1])


def _member(key):
    lane, prior = {
        FAILED: ("known_form", "boundary_review"),
        PENDING: ("sparse_review", "sparse_review"),
        LOCAL: ("local_only", "development"),
        FIXED: ("fixed", "limited_only"),
        VALIDATION: ("validation", "historical_validation"),
        RESERVE: ("transfer_reserve", "transfer_reserve"),
        DENIED: ("acceptance_reserve", "acceptance_reserve"),
    }.get(key, ("development", "development"))
    owner = FACE if key == RIDER else key
    group = dict(
        **_address(key),
        use={LOCAL: "local", FIXED: "fixed"}.get(key, "bill"),
        role={RIDER: "R", FIXED: "reference"}.get(key, "F"),
        owner=None if key == FIXED else list(owner),
        split="val" if key == VALIDATION else "expansion",
        split_group_id=owner[0],
        isolation_group_id="family-" + owner[0],
        disposition=prior,
        development_eligible=prior == "development",
        training_approved=False,
    )
    ref = dict(
        **_address(key), pdf_id=owner[0], logical_index=int(key == RIDER), raster_sha256="ink"
    )
    member = dict(
        **group,
        pdf_id=ref["pdf_id"],
        logical_index=ref["logical_index"],
        annotation_eligible=key in READS | {PENDING},
        limited_review_eligible=key in LIMITED,
        annotation_lane=lane,
        transfer_approved=False,
        shipment_boundaries=[],
        annotation_holds=[lane] if key in HOLDS | LIMITED else [],
    )
    return group, ref, member


def _seal(page, p):
    p.pop("proposal_sha256", None)
    page["proposal_sha256"] = p["proposal_sha256"] = store.sha(store.encode(p))


def _proposal(k, g, ref, m):
    failed = k == FAILED
    state = "reader_failed" if failed else "needs_review"
    p = dict(
        source_sha256=k[0],
        source_page_index=k[1],
        page_index=ref["logical_index"],
        use=g["use"],
        pdf_id=ref["pdf_id"],
        split=g["split"],
        role=g["role"],
        split_binding=deepcopy(g),
        native_ref=deepcopy(ref),
        training_approved=False,
        stage_status=state,
        reader_errors=["invalid"] if failed else [],
        stratum=m["annotation_lane"],
        regions=None
        if failed
        else [dict(id="R01", clerk_line_ids=[], mixed_line_ids=[], mixed_line_splits=[])],
    )
    if k == RIDER:
        p["sequence_check"] = {"evidence_sha256": "pair"}
    if k in LIMITED:
        empty = dict.fromkeys(reader_schema.PageEvidence.model_fields)
        p.update(
            **empty,
            visual_defects=None,
            reader_evidence=empty,
            reader_font_family=None,
            cargo_logical_records=None,
            unresolved_record_line_ids=None,
            cargo_columns=None,
            container_columns=None,
            freight_columns=None,
            control_spans=0,
            control_line_ids=[],
            control_issues=[],
            masks=dict(
                cargo_logical_records=None,
                controls=dict.fromkeys([*empty, "visual_defects"], "unresolved"),
            ),
            stratum="limited_" + g["use"],
            scope_limits=dict(
                evidence="visible_fixed_print_only",
                packet=False,
                shipment_facts=False,
                entered_values=False,
                absence=False,
                transfer=False,
                static_text_reuse=False,
                window=None,
                excluded_line_ids=[],
            ),
        )
    return p


def _document(primary, members, pages):
    key = primary[0]
    m = members[key]
    return dict(
        **{
            f: m[f]
            for f in ("use", "pdf_id", "split", "disposition", "owner", "development_eligible")
        },
        source_sha256=key[0],
        training_approved=False,
        sequence_observed=key != FIXED,
        n_occurrences=len(primary),
        n_primary=len(primary),
        n_proposals=sum(pages[k]["stage_status"] != "unrequested" for k in primary),
        review_reasons=[],
        pages=[
            dict(
                source_sha256=k[0],
                source_page_index=k[1],
                page_index=members[k]["logical_index"],
                artwork="primary",
                role=members[k]["role"],
                raster_sha256="ink",
                controls={},
                stage_status=pages[k]["stage_status"],
                proposal_sha256=pages[k]["proposal_sha256"],
            )
            for k in primary
        ],
    )


@pytest.fixture
def inventory(monkeypatch):
    groups, refs, members, pages, proposals = {}, {}, {}, {}, {}
    for k in sorted(READS | LIMITED | HOLDS | {PENDING}):
        groups[k], refs[k], members[k] = _member(k)
        page = pages[k] = dict(
            groups[k],
            native_ref=deepcopy(refs[k]),
            stage_status="unrequested",
            proposal_sha256=None,
        )
        if k in READS | LIMITED:
            p = proposals[k] = _proposal(k, groups[k], refs[k], members[k])
            page["stage_status"] = p["stage_status"]
            _seal(page, p)
    docs = [_document([FACE, RIDER], members, pages)] + [
        _document([k], members, pages) for k in members if k not in {FACE, RIDER}
    ]
    tables = dict(
        pages=list(pages.values()),
        proposals=list(proposals.values()),
        documents=docs,
        pairs=[dict(binding=_address(RIDER), training_approved=False)],
        cell_reviews=[
            dict(
                binding=dict(
                    **_address(FACE),
                    task="cell_review",
                    attempt=1,
                    selection=store.PARENT,
                    raster=refs[FACE]["raster_sha256"],
                    proposal_sha256=proposals[FACE]["proposal_sha256"],
                ),
                call_id=THROUGH,
                errors=[],
                decisions={"regions": []},
                cost_or_reservation_nano=0,
                response_sha256=store.sha(store.encode(None)),
                status="answered",
                previous_attempt=None,
                training_approved=False,
            )
        ],
        focused_reviews=[],
    )
    calls = [(i + 1, {}, "answered", 0, None) for i in range(THROUGH - 1)]
    calls.append((THROUGH, deepcopy(tables["cell_reviews"][0]["binding"]), "answered", 0, None))
    meta = dict(
        use="private_review_only",
        ledger_sha256=store.sha(store.encode(calls)),
        parents={
            **evidence.release.PARENTS,
            scope.ORIGINAL: scope.RECEIPT,
            "membership": scope.MEMBERSHIP,
        },
        counts=dict(
            calls=THROUGH,
            attempted=len(proposals),
            documents=len(docs),
            occurrences=len(pages),
            focused_reviews=0,
            cell_reviews=1,
            cell_decisions=1,
        ),
        files={"queues.jsonl": "queue-pin"},
    )
    peers = dict(parents=dict(membership=scope.MEMBERSHIP), transfer_approved=False, files={})
    peer_rows = [dict(**_address(k), training_approved=False) for k in sorted(READS | {PENDING})]

    def pinned(name, digest):
        assert digest == {NAME: PIN, PEERS: evidence.PEERS}[name]
        return {NAME: meta, PEERS: peers}[name]

    def table(root, name, pins):
        if root.name == PEERS:
            assert name == "pages.jsonl" and pins == peers["files"]
            return peer_rows
        assert root.name == NAME and pins == meta["files"]
        return tables[Path(name).stem]

    def queues(path, digest):
        assert path == evidence.ROOT / NAME / "queues.jsonl" and digest == "queue-pin"

    guarded = []

    def guard(k):
        assert k in READS | {PENDING}
        guarded.append(k)

    db = SimpleNamespace(pages=refs, get=_forbidden)
    corpus = SimpleNamespace(groups=groups, db=db, page=_forbidden, image=_forbidden)
    ev = SimpleNamespace(corpus=corpus)
    plan = SimpleNamespace(
        corpus=corpus,
        authority=members,
        guard=guard,
        pages={k: members[k]["annotation_lane"] for k in READS | {PENDING}},
    )
    monkeypatch.setattr(evidence.acquire, "pinned", pinned)
    monkeypatch.setattr(evidence, "read_checked", queues)
    monkeypatch.setattr(evidence, "table", table)
    monkeypatch.setattr(
        scope, "snapshot", lambda through: calls if through == THROUGH else _forbidden()
    )
    monkeypatch.setattr(evidence.release, "Evidence", lambda: ev)
    monkeypatch.setattr(scope, "Inventory", lambda c: plan if c is corpus else _forbidden())
    return SimpleNamespace(
        make=lambda: evidence.Evidence(THROUGH, PIN),
        guarded=guarded,
        ev=ev,
        plan=plan,
        meta=meta,
        peers=peers,
        tables=tables,
        members=members,
        pages=pages,
        proposals=proposals,
        peer_rows=peer_rows,
        calls=calls,
    )


def test_physical_keys_gate_work_and_preserve_packet_order(inventory, monkeypatch):
    s = inventory.make()
    assert s.work == sorted(READS) and set(inventory.guarded) == READS
    for k in LIMITED:
        row = s.sequence(s.docs[k[0]])
        assert row["page_role_sequence"] is None and row["sequence_supported"] is False
        assert row["restrictions"] == ["no_packet_permission"] and not row["training_approved"]
    for k in HOLDS | {PENDING}:
        row = s.sequence(s.docs[k[0]])
        assert row["page_role_sequence"] == [None] and not row["sequence_supported"]
        assert "unrequested" in row["restrictions"]
    inventory.guarded.clear()
    inventory.ev.corpus.db.get = lambda k: ("native", k)

    def analyze(doc, proposals, pairs, *, native_pages):
        assert [evidence.origin(p) for p in proposals] == [FACE, RIDER]
        assert [p["page_index"] for p in proposals] == [0, 1]
        assert pairs == [s.pairs[RIDER]]
        assert native_pages == {k: ("native", k) for k in [FACE, RIDER]}
        return "ordered"

    monkeypatch.setattr(evidence.packet, "analyze", analyze)
    assert s.sequence(s.docs[FACE[0]]) == "ordered"
    assert inventory.guarded == [FACE, RIDER]


@pytest.mark.parametrize("target", ["pages", "proposals", "documents", "pairs", "cell_reviews"])
@pytest.mark.parametrize("fault", ["duplicate", "approved"])
def test_duplicate_or_elevated_sources(inventory, target, fault):
    rows = inventory.tables[target]
    if fault == "duplicate":
        rows.append(deepcopy(rows[0]))
    else:
        rows[0]["training_approved"] = True
    with pytest.raises(ValueError, match="Duplicate or approved"):
        inventory.make()


@pytest.mark.parametrize(
    "fault",
    [
        "parents",
        "use",
        "calls",
        "ledger",
        "peers",
        "transfer",
        "peer_key",
        "cell_review_failure",
        "pair",
        "count",
        "packet",
        "address",
        "lost_page",
        "native",
        "permission",
        "hold",
        "missing",
        "split",
        "hash",
        "logical_substitution",
        "reader_status",
        "orphan_receipt",
    ],
)
def test_detached_snapshot_or_join(inventory, fault):
    s = inventory
    p = s.proposals[FACE]
    if fault == "parents":
        s.meta["parents"].pop("membership")
    elif fault == "use":
        s.meta["use"] = "approved"
    elif fault == "calls":
        s.meta["counts"]["calls"] += 1
    elif fault == "ledger":
        s.calls.pop()
    elif fault == "peers":
        s.peers["parents"]["membership"] = "foreign"
    elif fault == "transfer":
        s.peers["transfer_approved"] = True
    elif fault == "peer_key":
        s.peer_rows.pop()
    elif fault == "cell_review_failure":
        s.tables["cell_reviews"][0]["binding"] = _address(FAILED)
    elif fault == "pair":
        s.tables["pairs"].clear()
    elif fault == "count":
        s.meta["counts"]["attempted"] -= 1
    elif fault == "packet":
        s.tables["documents"][0]["n_occurrences"] += 1
    elif fault == "address":
        s.tables["documents"][0]["pages"][0]["source_page_index"] = 0
    elif fault == "lost_page":
        s.tables["pages"].pop()
    elif fault == "native":
        s.pages[FACE]["native_ref"]["logical_index"] = 1
    elif fault == "permission":
        s.members[FACE]["annotation_eligible"] = False
    elif fault == "hold":
        s.members[LOCAL]["limited_review_eligible"] = False
    elif fault == "missing":
        s.tables["proposals"].pop()
    elif fault == "split":
        p["split_binding"]["use"] = "fixed"
        _seal(s.pages[FACE], p)
    elif fault == "hash":
        p["stratum"] = "changed"
    elif fault == "logical_substitution":
        p["source_page_index"] = p["page_index"]
        _seal(s.pages[FACE], p)
    elif fault == "reader_status":
        s.pages[FACE]["stage_status"] = "reader_failed"
    else:
        s.pages[PENDING]["proposal_sha256"] = "invented"
    with pytest.raises(ValueError):
        s.make()


@pytest.mark.parametrize(
    "flag",
    [
        "packet",
        "shipment_facts",
        "entered_values",
        "absence",
        "transfer",
        "static_text_reuse",
    ],
)
def test_scope_limits_are_not_self_certification(inventory, flag):
    p = inventory.proposals[LOCAL]
    p["scope_limits"][flag] = True
    _seal(inventory.pages[LOCAL], p)
    with pytest.raises(ValueError):
        inventory.make()


def test_failed_limited_attempt_is_retained_without_claims(inventory):
    p = inventory.proposals[LOCAL]
    p.update(
        stage_status="reader_failed", reader_errors=["invalid"], reader_evidence=None, regions=None
    )
    page = inventory.pages[LOCAL]
    page["stage_status"] = p["stage_status"]
    _seal(page, p)
    s = inventory.make()
    assert LOCAL not in s.work
    status = audit.status(s.members[LOCAL], s.proposals[LOCAL], None)
    assert status["decision"] == "limited_reader_failed" and status["measurement"] is None


@pytest.mark.parametrize("change", ["status", "regions", "errors", "control_issues"])
def test_resealed_limited_failure_must_be_consistent(inventory, change):
    p = inventory.proposals[LOCAL]
    if change == "status":
        p["stage_status"] = "reader_failed"
    elif change == "regions":
        p["regions"] = None
    elif change == "errors":
        p.update(reader_errors=["invalid"], reader_evidence=None)
    else:
        p["control_issues"] = ["unsupported"]
    page = inventory.pages[LOCAL]
    page["stage_status"] = p["stage_status"]
    _seal(page, p)
    with pytest.raises(ValueError):
        inventory.make()


@pytest.mark.parametrize(
    "field,value",
    [
        ("page_role", "cover_bl"),
        ("transport", "ocean"),
        ("doc_type", "MBL"),
        ("carrier_tier", "boutique_charter"),
        ("negotiability", "negotiable"),
        ("capture_profile", "digital"),
        ("cargo_logical_records", []),
        ("unresolved_record_line_ids", []),
        ("sequence_check", {}),
        ("stage_status", "checks_passed_pending_audit"),
        ("clerk_line_ids", [4]),
        ("mixed_line_ids", [4]),
        ("mixed_line_splits", [{"line_id": 4}]),
    ],
)
def test_resealed_fixed_claims_are_still_forbidden(inventory, field, value):
    p = inventory.proposals[FIXED]
    if field in p["regions"][0]:
        p["regions"][0][field] = value
    else:
        p[field] = value
    inventory.pages[FIXED]["stage_status"] = p["stage_status"]
    _seal(inventory.pages[FIXED], p)
    with pytest.raises(ValueError):
        inventory.make()


def _allocation():
    return dict(
        changes=[{"id": "R01"}],
        before=dict(
            strict_spills=[1, 3],
            polygon_spills=[3],
            polygon_center_outside=[3],
            overlap_pairs=[["R01", "R02"]],
            substantial_overlap_pairs=[],
        ),
        after=dict(
            strict_spills=[1],
            polygon_spills=[],
            polygon_center_outside=[],
            overlap_pairs=[["R01", "R02"]],
            substantial_overlap_pairs=[],
        ),
    )


@pytest.fixture
def readings(inventory, monkeypatch):
    s = inventory.make()
    corpus = s.ev.corpus
    corpus.page = lambda k: dict(key=k)
    corpus.image = lambda k: ("upright", k)
    s.ev.vec = SimpleNamespace(get=lambda k: ("vector", k))
    s.ev.wired = {k: dict(candidates=[]) for k in READS}

    def spans(k, page):
        assert k == page["key"] and k in {FACE, RIDER}
        return []

    s.ev.history = SimpleNamespace(spans=spans)

    def physical(page, proposal, image, vector, cells):
        k = page["key"]
        assert (
            evidence.origin(proposal) == k and image == ("upright", k) and vector == ("vector", k)
        )
        edge = dict(comparison="agreement", pdf_status="corroborated")
        return dict(
            deskewed_bgr_sha256="ink",
            rectangles=[dict(all_pdf_corroborated=True)],
            regions=[dict(edges=dict(left=edge))] if proposal["regions"] else [],
        )

    def semantic(page, proposal, review, proof):
        k = page["key"]
        assert k in {FACE, RIDER} and not proof
        assert (review is not None) == (k == FACE)
        return dict(counts=dict(ownership=dict(unresolved=1)))

    def ink(*args):
        return dict(counts=dict(lines=2), deskewed_bgr_sha256="ink")

    def types(*args):
        return dict(
            regions=[dict(id="R01", caption_h_status="unknown", n_static_lines_status="known")]
        )

    monkeypatch.setattr(evidence.rule_audit, "analyze", physical)
    monkeypatch.setattr(
        evidence.invariance_check, "analyze_membership", lambda p, q: dict(counts={"cue": 1})
    )
    monkeypatch.setattr(evidence.resolution, "analyze", semantic)
    monkeypatch.setattr(evidence.ink, "analyze", ink)
    monkeypatch.setattr(evidence.typography, "analyze", types)
    monkeypatch.setattr(evidence.style, "analyze", lambda *a: dict(proposed=True))
    monkeypatch.setattr(evidence.geometry, "analyze", lambda *a: _allocation())
    return s


def test_failed_read_keeps_physical_counts_without_blank_supervision(readings):
    failed = readings.measure(FAILED)
    for field in ("semantic", "ink", "style", "allocation", "typography"):
        assert failed[field] is None
        with pytest.raises(ValueError):
            audit.counts(failed | {field: {}})
    assert audit.counts(failed) == dict(
        attempted=1, parsed=0, peer_cue=1, rectangles=1, rectangles_four_pdf_sides=1
    )
    with pytest.raises(ValueError):
        audit.counts(dict(failed, stage_status="needs_review"))
    valid = readings.measure(FACE)
    with pytest.raises(ValueError):
        audit.counts(dict(valid, stage_status="reader_failed"))
    counts = audit.counts(valid)
    assert counts["edge_pdf_agreement"] == counts["edge_agreement"] == 1
    assert counts["ink_lines"] == 2
    assert counts["ownership_unresolved"] == counts["caption_height_unknown"] == 1
    assert counts["static_bucket_known"] == counts["allocation_edits"] == 1
    assert counts["before_strict_spills"] == 2 and counts["after_strict_spills"] == 1
    assert counts["after_pages_polygon_spills"] == 0 and counts["before_pages_polygon_spills"] == 1


@pytest.mark.parametrize("detached", ["ink", "typography"])
def test_analysis_disagreement_is_fatal(readings, monkeypatch, detached):
    if detached == "ink":
        monkeypatch.setattr(evidence.ink, "analyze", lambda *a: dict(deskewed_bgr_sha256="wrong"))
    else:
        monkeypatch.setattr(
            evidence.typography, "analyze", lambda *a: dict(regions=[dict(id="R02")])
        )
    with pytest.raises(ValueError, match="Independent page checks"):
        readings.measure(RIDER)


@pytest.mark.parametrize(
    "field,new",
    [
        ("strict_spills", [2]),
        ("polygon_spills", [2]),
        ("polygon_center_outside", [1]),
        ("overlap_pairs", [["R01", "R03"]]),
        ("substantial_overlap_pairs", [["R01", "R02"]]),
    ],
)
def test_allocation_guards_identity_not_just_number_of_defects(readings, field, new):
    row = readings.measure(FACE)
    row["allocation"]["after"][field] = new
    with pytest.raises(ValueError, match="regression"):
        audit.counts(row)


@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.parametrize("defect", ["missing", "extra", "duplicate_id", "duplicate_pair"])
def test_allocation_requires_complete_unique_classes(readings, side, defect):
    row = readings.measure(FACE)
    state = row["allocation"][side]
    if defect == "missing":
        state.pop("polygon_center_outside")
    elif defect == "extra":
        state["new_issue"] = []
    elif defect == "duplicate_id":
        state["strict_spills"].append(1)
    else:
        state["overlap_pairs"].append(["R01", "R02"])
    with pytest.raises(ValueError):
        audit.counts(row)


@pytest.mark.parametrize("key", sorted(HOLDS | LIMITED))
def test_no_measurement_or_unauthorized_proposal_on_restricted_page(inventory, key):
    m = inventory.members[key]
    with pytest.raises(ValueError):
        audit.status(m, inventory.proposals.get(key), {"private": "observation"})
    assert audit.status(m, None, None)["decision"] == (
        "withheld_by_scope" if key in HOLDS else "awaiting_limited_read"
    )
    if key in HOLDS:
        with pytest.raises(ValueError):
            audit.status(m, inventory.proposals[FACE], None)
    else:
        p = inventory.proposals[key]
        assert audit.status(m, p, None)["decision"] == "visible_print_only"
        assert (
            audit.status(m, dict(p, reader_errors=["invalid"]), None)["decision"]
            == "limited_reader_failed"
        )


def test_page_measurement_must_correspond_to_a_proposal(inventory):
    with pytest.raises(ValueError):
        audit.status(inventory.members[PENDING], None, {"file": "late"})
    with pytest.raises(ValueError):
        audit.status(inventory.members[FAILED], inventory.proposals[FAILED], None)


@pytest.fixture
def memory(monkeypatch):
    files = {}

    def save(mode, path, raw):
        rel = path.relative_to(audit.ROOT / "audit-00006").as_posix()
        if mode == "build":
            assert rel not in files
            files[rel] = raw
        else:
            assert mode == "verify"
            store.check(files[rel] == raw, "Changed in-memory artifact")
        return store.sha(raw)

    monkeypatch.setattr(audit, "save", save)
    monkeypatch.setattr(audit, "SHARD", 2)
    return files


@pytest.mark.parametrize("wrong", ["identity", "digest", "approval", "duplicate"])
def test_blocks_reject_detached_measurements(readings, memory, wrong):
    s = readings
    measure = s.measure
    if wrong == "duplicate":
        s.work.append(s.work[0])
    else:
        bad = {
            "identity": dict(page_index=999),
            "digest": dict(proposal_sha256="other"),
            "approval": dict(training_approved=True),
        }
        s.measure = lambda k: measure(k) | bad[wrong]
    with pytest.raises(ValueError, match="Detached or duplicate"):
        audit.blocks("build", audit.ROOT / "audit-00006", s, 2)
    assert "summary.json" not in memory


@pytest.mark.parametrize("workers,through", [(0, THROUGH), (1, 0)])
def test_invalid_audit_window_does_not_open_data(workers, through, memory):
    with pytest.raises(ValueError, match="Invalid audit window"):
        audit.run("build", through, PIN, workers)
    assert not memory


def test_code_drift_cannot_publish_a_receipt(readings, memory, monkeypatch):
    pins = iter(({"code": "before"}, {"code": "after"}))
    monkeypatch.setattr(audit, "code", lambda *a: next(pins))
    monkeypatch.setattr(audit.evidence, "Evidence", lambda *a: readings)
    readings.sequence = lambda doc: dict(sequence_supported=False, training_approved=False)
    with pytest.raises(ValueError, match="Audit code changed"):
        audit.run("build", THROUGH, PIN, 1)
    assert "pages.jsonl" in memory and "summary.json" not in memory


def test_private_shard_receipts_coverage_and_deterministic_verification(
    readings, memory, monkeypatch, capsys
):
    s = readings
    calls = []

    def open_snapshot(through, digest):
        assert (through, digest) == (THROUGH, PIN)
        return s

    original = s.sequence

    def sequence(doc):
        calls.append(doc["pdf_id"])
        if doc["pdf_id"] in {FACE[0], FAILED[0]}:
            return dict(
                pdf_id=doc["pdf_id"],
                sequence_supported=doc["pdf_id"] == FACE[0],
                training_approved=False,
            )
        return original(doc)

    s.sequence = sequence
    monkeypatch.setattr(audit.evidence, "Evidence", open_snapshot)
    monkeypatch.setattr(audit, "code", lambda *modules: {"fixture": "code_pin"})
    audit.run("build", THROUGH, PIN, 3)
    first = capsys.readouterr().out
    assert "private-" not in first and "proposal_sha256" not in first
    info = json.loads(memory["summary.json"])
    assert info["training_approved"] is False and info["use"] == "private_measurements_only"
    assert info["parents"] == {NAME: PIN, "membership": scope.MEMBERSHIP, PEERS: evidence.PEERS}
    assert info["files"] == {k: store.sha(v) for k, v in memory.items() if k != "summary.json"}
    assert info["counts"]["outcomes"] == {
        "bill_measured": 2,
        "bill_reader_failed": 1,
        "awaiting_bill_read": 1,
        "visible_print_only": 2,
        "withheld_by_scope": 3,
    }
    assert info["counts"]["sequence_supported"] == 1 and calls == list(s.docs)
    assert json.loads(first.splitlines()[-1])["receipt"] == store.sha(memory["summary.json"])
    totals = info["counts"]["strata"]
    assert totals["all"]["attempted"] == 3 and totals["all"]["parsed"] == 2
    assert totals["lane/known_form"]["parsed"] == 0
    assert totals["lane/development"]["attempted"] == 2
    assert totals["role/R"]["attempted"] == 1
    assert totals["split/expansion"]["attempted"] == 3
    assert totals["stratum/development"]["parsed"] == 2
    rows = [json.loads(line) for line in memory["pages.jsonl"].splitlines()]
    assert list(map(store.address, rows)) == sorted(s.members)
    offset = {}
    for row in rows:
        key = store.address(row)
        ref = row["measurement"]
        assert not row["training_approved"]
        if key not in READS:
            assert ref is None
            continue
        name = ref["file"]
        assert ref["offset"] == offset.get(name, 0)
        end = ref["offset"] + ref["length"]
        data = memory[name][ref["offset"] : end]
        assert data.endswith(b"\n") and store.sha(data) == ref["sha256"]
        measured = json.loads(data)
        assert store.address(measured) == key
        assert measured["proposal_sha256"] == row["proposal_sha256"]
        assert measured["logical_index"] == s.members[key]["logical_index"]
        offset[name] = end
    assert sorted(offset) == ["measurements/0000.jsonl", "measurements/0001.jsonl"]
    assert all(len(memory[name]) == pos for name, pos in offset.items())
    audit.run("verify", THROUGH, PIN, 1)
    assert capsys.readouterr().out == first
    memory["measurements/0001.jsonl"] += b"corrupt"
    with pytest.raises(ValueError, match="Changed in-memory"):
        audit.run("verify", THROUGH, PIN, 2)
