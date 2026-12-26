"""Private synthetic full reviews against replayed, sealed inventory extracts."""

import json
from copy import deepcopy

import pytest

pytest.importorskip("cv2")
from test_r38_focused import KEY, append, seal
from test_r38_focused import packet as packet
from test_r38_focused import private as private
from test_r38_recheck import synthetic

from scripts.r38_refine import review
from scripts.r38_refine import revisit as r
from scripts.r38_refine.scope import Inventory
from scripts.r38_supervision.store import PARENT, address, code, encode, sha

LATER = ("a" * 64, 4)
THIRD = ("f" * 64, 0)


def _data(answer):
    return dict(
        model=r.recheck.reader.MODEL_ID,
        reasoning_tokens=10,
        finish_reason="stop",
        content=json.dumps(answer),
    )


def _reference(proposal):
    return dict(
        sha256=proposal["source_sha256"],
        page_index=proposal["source_page_index"],
        proposal_sha256=proposal["proposal_sha256"],
    )


def _parent(x, *, reviews=()):
    n = len(x.rows)
    folder = x.root / f"extraction-{n:05d}"
    folder.mkdir(exist_ok=True)
    files = {}
    for name, rows in (
        ("cell_reviews", reviews),
        ("proposals", x.proposals.values()),
        ("pairs", x.pairs),
    ):
        path = folder / (name + ".jsonl")
        raw = b"".join(map(encode, rows))
        path.write_bytes(raw)
        files[path.name] = sha(raw)
    base = r.focused.release
    meta = dict(
        selection_sha256=PARENT,
        training_approved=False,
        use="private_review_only",
        files=files,
        code=code(*review.modules()),
        counts=dict(
            calls=n, attempted=len(x.proposals), cell_reviews=len(reviews), pair_pages=len(x.pairs)
        ),
        parents={
            **base.PARENTS,
            r.scope.ORIGINAL: r.scope.RECEIPT,
            "membership": r.scope.MEMBERSHIP,
        },
        ledger_sha256=sha(encode(x.rows)),
    )
    raw = encode(meta)
    (folder / "summary.json").write_bytes(raw)
    return dict(through=n, sha256=sha(raw))


def _rank(x, keys):
    raw = b"".join(encode(_reference(x.proposals[k])) for k in keys)
    path = x.root / "rank.jsonl"
    path.write_bytes(raw)
    return dict(shortlist=path, shortlist_sha256=sha(raw))


@pytest.fixture
def inventory(packet, private, monkeypatch, tmp_path):
    x = packet
    x.root = tmp_path
    x.rows.clear()
    x.proposals = {}
    x.pairs = []
    x.pages = {}
    groups = {}
    authorities = {}
    docs = {}
    for idx, key in enumerate((KEY, LATER, THIRD)):
        later = key == LATER
        owner = KEY if later else key
        logical = int(later)
        role = "R" if later else "F"
        page = deepcopy(x.page)
        p = deepcopy(x.p)
        page["ocr_lines"][0]["text"] = "Page 1 of 2" if key == KEY else "mock page " + str(idx)
        page.update(
            source_sha256=key[0],
            source_page_index=key[1],
            page_index=logical,
            n_pages=1 if key == THIRD else 2,
            pdf_id=owner[0],
            role=role,
            raster_sha256=sha(encode(key)),
        )
        p.update({k: v for k, v in page.items() if k != "ocr_lines"})
        p["stratum"] = "comparison"
        ref = dict(sha256=key[0], page_index=key[1])
        p["native_ref"].update(
            ref,
            raster_sha256=page["raster_sha256"],
            logical_index=logical,
            pdf_id=page["pdf_id"],
            record_sha256=r.controls._raw_hash(page),
        )
        p["split_binding"].update(ref, role=role, owner=list(owner))
        group = p["split_binding"]
        auth = dict(x.authority, **group)
        auth.update(
            logical_index=logical, pdf_id=page["pdf_id"], raster_sha256=page["raster_sha256"]
        )
        data = dict(result="private_fixture_a_030")
        b = dict(
            ref,
            selection=PARENT,
            attempt=1,
            request_sha256=sha(encode(ref)),
            raster=page["raster_sha256"],
        )
        x.rows.append((idx + 1, b, "answered", 5, data))
        p["attempts"] = [
            dict(
                call_id=idx + 1,
                binding=b,
                status="answered",
                cost_or_reservation_nano=5,
                response_sha256=sha(encode(data)),
                training_approved=False,
                errors=[],
            )
        ]
        seal(p)
        x.proposals[key] = p
        x.pages[key] = page
        groups[key] = group
        authorities[key] = auth
        docs.setdefault(
            owner,
            dict(
                owner=list(owner),
                pages=[],
                split="train",
                use="bill",
                training_approved=False,
                sequence_observed=True,
                pdf_id=page["pdf_id"],
            ),
        )["pages"].append(
            dict(
                source_sha256=key[0],
                source_page_index=key[1],
                artwork="primary",
                role=role,
                page_index=logical,
                raster_sha256=page["raster_sha256"],
            )
        )
    x.p = x.proposals[KEY]
    x.page = x.pages[KEY]
    x.authority = authorities[KEY]
    corpus = x.plan.corpus
    corpus.pilot = {}
    corpus.page = x.pages.__getitem__
    corpus.db.pages = {k: p["native_ref"] for k, p in x.proposals.items()}
    corpus.db.documents = list(docs.values())
    corpus.groups = groups
    x.plan.authority = authorities
    x.plan.pages = dict.fromkeys(groups, "development")
    x.plan.guard = lambda k: r.check(k in groups, "Unauthorized")
    monkeypatch.setattr(r.scope, "original", lambda: {"counts": {"calls": 3}})
    monkeypatch.setattr(r.scope, "snapshot", lambda: list(x.rows))
    monkeypatch.setattr(r.scope, "Inventory", lambda c: x.plan)
    monkeypatch.setattr(r.acquire, "Corpus", lambda: corpus)
    monkeypatch.setattr(r.controls, "Controls", lambda: x.control)
    x.args = lambda *keys: dict(**_parent(x), **_rank(x, keys), workers=2)
    return x


def pair(x, valid=True):
    a, b, raw = r.sequence.packet(x.plan.corpus, LATER, KEY)
    record = dict(
        sha256=LATER[0],
        page_index=LATER[1],
        selection=PARENT,
        attempt=1,
        request_sha256=sha(raw),
        first_page=[*KEY, a["raster_sha256"]],
        raster=b["raster_sha256"],
    )
    data = dict(
        page_role="continuation_rider",
        same_shipment=True,
        relationship="continuation",
        first_line_ids=[0],
        later_line_ids=[0],
        observation="carried schedule",
        repeated_reference=None,
    )
    x.rows.append((len(x.rows) + 1, record, "answered", 3, _data(data if valid else {})))
    ev = r.sequence.replay(x.plan.corpus, (LATER, KEY, x.rows[-1]))
    x.pairs.append(ev)
    x.proposals[LATER]["sequence_check"] = dict(
        call_id=ev["call_id"], evidence_sha256=sha(encode(ev)), issues=[]
    )
    seal(x.proposals[LATER])


def mock_sender(monkeypatch, x, answers):
    calls = []

    def submit(client, b, raw):
        assert client is not None
        page, p = x.pages[address(b)], x.proposals[address(b)]
        assert b == r.recheck.binding(page, p, raw, b["attempt"])
        assert b"never_send" not in raw and b"private_fixture_a_030" not in raw
        status, answer = answers.pop(0)
        calls.append((b, raw))
        x.rows.append((len(x.rows) + 1, b, status, 9, _data(answer)))
        return x.rows[-1]

    def dispatch(jobs, workers, work):
        assert workers == 2
        with pytest.raises(BlockingIOError), r.focused._single_sender(True):
            pytest.fail("lost focus lock")
        while jobs:
            status, cost = work(object(), jobs.pop())
            assert status in {"parsed", "invalid", "unconfirmed"} and cost == 9

    monkeypatch.setattr(r.recheck, "submit", submit)
    monkeypatch.setattr(r.pool, "dispatch", dispatch)
    return calls


def test_rank_limit_resume_and_pair_replay(inventory, monkeypatch):
    x = inventory
    pair(x)
    args = x.args(THIRD, LATER, KEY)
    before = r.run(**args, limit=2)
    assert before["roles"] == {"F": 1, "R": 1} and before["eligible"] == 3
    assert len(x.rows) == 4
    answer = ("answered", synthetic(KEY)[2])
    calls = mock_sender(monkeypatch, x, [answer] * 3)
    sent = r.run(**args, limit=2, send=True)
    assert sent["ordered_bindings_sha256"] == before["ordered_bindings_sha256"]
    assert [address(b) for b, _ in calls] == [THIRD, LATER]
    assert all(b["task"] == r.recheck.TASK for b, _ in calls)
    assert r.run(**args, send=True)["selected"] == 1
    assert r.run(**args, send=True)["selected"] == 0
    assert [address(b) for b, _ in calls] == [THIRD, LATER, KEY]
    reviews = r.recheck.index(x.rows)
    verified = [
        r.recheck.replay(x.pages[k], x.proposals[k], x.image, v, []) for k, v in reviews.items()
    ]
    assert all(row["decisions"] for row in verified)
    updated = _parent(x, reviews=verified)
    assert r.run(**(args | updated), send=True)["selected"] == 0


def test_repair_once_and_no_rebilling_after_transport_failure(inventory, monkeypatch):
    x = inventory
    args = x.args(KEY, THIRD)
    calls = mock_sender(
        monkeypatch, x, [("answered", {"hidden": "secret"}), ("unconfirmed", {}), ("answered", {})]
    )
    assert not r.run(**args, send=True, repair=True)["eligible"]
    r.run(**args, send=True)
    assert not r.run(**args, send=True)["eligible"]
    assert r.run(**args, send=True, repair=True)["selected"] == 1
    assert not r.run(**args, send=True, repair=True)["selected"]
    assert [b["attempt"] for b, _ in calls] == [1, 1, 2]
    assert b"schema_mismatch" in calls[-1][1] and b"secret" not in calls[-1][1]


def test_focused_page_retired_and_replayed(inventory):
    x = inventory
    args = x.args(KEY)
    parent = r._parent(x.rows, args["through"], args["sha256"])
    entry = append(x, parent)
    for repair in (True, False):
        assert r.run(**args, send=True, repair=repair)["dispositions"] == {"already_focused": 1}
    entry[1]["request_sha256"] = "changed"
    with pytest.raises(ValueError, match="Detached focused"):
        r.run(**args, send=True)


@pytest.mark.parametrize(
    "reason", ["missing", "invalid", "unsealed", "wrong_request", "stale_digest", "wrong_owner"]
)
def test_failed_or_changed_pair_aborts_even_beyond_limit(inventory, reason):
    x = inventory
    if reason != "missing":
        pair(x, valid=reason != "invalid")
    if reason == "wrong_request":
        x.rows[-1][1]["request_sha256"] = "wrong"
    if reason == "wrong_owner":
        x.plan.authority[LATER]["owner"] = list(THIRD)
    if reason == "stale_digest":
        x.pairs[0]["parsed"]["observation"] = "changed"
        p = x.proposals[LATER]
        p["sequence_check"]["evidence_sha256"] = sha(encode(x.pairs[0]))
        seal(p)
    args = x.args(KEY, LATER)
    if reason == "unsealed":
        x.rows.append((5, dict(x.rows[-1][1], attempt=2), "pending", r.transport.RESERVE, None))
    with pytest.raises(ValueError):
        r.run(**args, limit=1, send=True)


@pytest.mark.parametrize(
    "bad",
    [
        "empty",
        "blank",
        "extra",
        "unknown",
        "negative",
        "bool",
        "float",
        "upper",
        "duplicate",
        "json_key",
        "pin",
        "digest",
        "sha256",
    ],
)
def test_strict_sealed_file(inventory, bad):
    x = inventory
    args = x.args(KEY)
    row = _reference(x.p)
    if bad == "extra":
        row["debug"] = 0
    if bad == "unknown":
        row["page_index"] = 40
    if bad in ("negative", "bool", "float"):
        row["page_index"] = {"negative": -1, "bool": True, "float": 3.0}[bad]
    if bad == "upper":
        row["sha256"] = KEY[0].upper()
    if bad == "digest":
        row["proposal_sha256"] = "0" * 64
    raw = encode(row)
    if bad == "empty":
        raw = b""
    if bad == "blank":
        raw += b"\n"
    if bad == "duplicate":
        raw *= 2
    if bad == "json_key":
        raw = b'{"page_index":0,' + raw[1:]
    args["shortlist"].write_bytes(raw)
    args["shortlist_sha256"] = "0" * 64 if bad == "pin" else sha(raw)
    if bad == "sha256":
        args["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        r.run(**args, send=True)


@pytest.mark.parametrize(
    "what",
    [
        "lane",
        "membership",
        "unparsed",
        "native",
        "approval",
        "superseded",
        "pending",
        "raster",
        "request",
        "controls",
        "code",
        "lock",
        "proposal",
        "ledger",
    ],
)
def test_scope_and_history_fail_closed_before_send(inventory, what):
    x = inventory
    if what == "lane":
        x.authority["annotation_lane"] = "known_form"
    if what == "membership":
        x.authority["annotation_eligible"] = False
    if what == "unparsed":
        x.p["regions"] = None
    if what == "native":
        x.page["ocr_lines"][0]["text"] = "changed"
    if what == "controls":
        x.control.spans = lambda key, page: [dict(native_idx=0)]
    if what == "approval":
        x.authority["transfer_approved"] = True
    if what == "raster":
        x.p["attempts"][0]["binding"] = dict(x.rows[0][1], raster="wrong")
    seal(x.p)
    args = x.args(KEY)
    if what == "superseded":
        x.rows.append((4, dict(x.rows[0][1], attempt=2), "answered", 5, {}))
    if what == "pending":
        x.rows.append(
            (4, r.recheck.binding(x.page, x.p, b"a", 1), "pending", r.transport.RESERVE, None)
        )
    if what == "request":
        x.rows.append((4, r.recheck.binding(x.page, x.p, b"a", 1), "answered", 5, _data({})))
    if what == "code":
        path = x.root / "extraction-00003" / "summary.json"
        m = json.loads(path.read_bytes())
        m["code"]["scripts/r38_refine/recheck.py"] = "x"
        path.write_bytes(encode(m))
        args["sha256"] = sha(encode(m))
    if what == "proposal":
        path = x.root / "extraction-00003" / "proposals.jsonl"
        path.write_bytes(b" " + path.read_bytes())
    if what == "ledger":
        x.rows[0][4]["result"] = "wrong"
    if what == "lock":
        with r.focused._single_sender(True), pytest.raises(BlockingIOError):
            r.run(**args, send=True)
        return
    with pytest.raises(ValueError):
        r.run(**args, send=True)


def test_request_duplicate_and_change_before_sending(inventory, monkeypatch):
    x = inventory
    args = x.args(KEY, THIRD)
    payload = r.recheck.payload
    monkeypatch.setattr(r.recheck, "payload", lambda *a: b"same")
    with pytest.raises(ValueError, match="Duplicate full"):
        r.run(**args, send=True)
    monkeypatch.setattr(r.recheck, "payload", payload)

    def drift(jobs, workers, work):
        x.image[:] = 0
        work(object(), jobs.pop())

    monkeypatch.setattr(r.pool, "dispatch", drift)
    with pytest.raises(ValueError, match="changed after"):
        r.run(**args, send=True)


def test_concurrent_new_history_aborts(inventory, monkeypatch):
    x = inventory
    args = x.args(KEY)
    initial = list(x.rows)
    later = [
        *x.rows,
        (4, r.recheck.binding(x.page, x.p, b"new", 1), "pending", r.transport.RESERVE, None),
    ]
    snapshots = iter([initial, later])
    monkeypatch.setattr(r.scope, "snapshot", lambda: next(snapshots))
    with pytest.raises(ValueError, match="New work"):
        r.run(**args, send=True)


def known_form(x):
    """Use the actual inventory guard on one known-form packet alongside development."""
    plan = object.__new__(Inventory)
    plan.pages, plan.corpus, plan.authority = x.plan.pages, x.plan.corpus, x.plan.authority
    x.plan = plan
    for key in (KEY, LATER):
        proposal = x.proposals[key]
        proposal["stratum"] = "known_form"
        proposal["split_binding"].update(disposition="boundary_review", development_eligible=False)
        plan.authority[key].update(
            proposal["split_binding"],
            prior_stage_status="unrequested",
            annotation_lane="known_form",
        )
        plan.pages[key] = "known_form"
        seal(proposal)


def test_lanes_coexist_wire_unchanged_and_replay_stays_restricted(inventory, monkeypatch):
    x = inventory
    original = r.recheck.payload(x.page, x.p, x.image, None)
    known_form(x)
    pair(x)
    assert original == r.recheck.payload(x.page, x.p, x.image, None)
    head = _parent(x)
    calls = mock_sender(monkeypatch, x, [("answered", synthetic(KEY)[2])] * 3)
    known = dict(**head, **_rank(x, (KEY, LATER)), workers=2, lane="known_form")
    check = r.run(**known, limit=1)
    first = r.run(**known, send=True, limit=1)
    assert first["lane"] == "known_form" and first["roles"] == {"F": 1}
    assert check["ordered_bindings_sha256"] == first["ordered_bindings_sha256"]
    assert calls[0][1] == original
    assert b"known_form" not in original and b"boundary_review" not in original
    dev = dict(**head, **_rank(x, (THIRD,)), workers=2)
    assert r.run(**dev, send=True)["lane"] == "development"
    _rank(x, (KEY, LATER))
    assert r.run(**known, send=True)["selected"] == 1
    assert r.run(**known, send=True)["selected"] == 0
    assert [address(b) for b, _ in calls] == [KEY, THIRD, LATER]
    reviews = []
    for key, entries in r.recheck.index(x.rows).items():
        page, proposal = x.pages[key], x.proposals[key]
        row = r.recheck.replay(page, proposal, x.image, entries, [])
        assert row["decisions"] and not row["errors"]
        reviews.append(row)
        semantic = r.focused.resolution.analyze(page, proposal, row, [])
        expected = x.plan.authority[key]["annotation_lane"]
        assert semantic["refs"]["arm"] == expected
        assert ("restricted_arm:known_form" in semantic["review_reasons"]) == (key != THIRD)
        assert semantic["training_approved"] is semantic["reuse_approved"] is False
        job = r.focused.focus.plan(page, proposal, row, [], x.plan.authority[key])
        assert job["arm"] == expected and job["review_sha256"] == sha(encode(row))
    advanced = _parent(x, reviews=reviews)
    assert r.run(**(known | advanced), send=True)["selected"] == 0


def test_known_form_repair_same_parent_and_single_attempt(inventory, monkeypatch):
    x = inventory
    known_form(x)
    args = dict(**x.args(KEY), lane="known_form", send=True)
    calls = mock_sender(
        monkeypatch, x, [("answered", {"hidden": "PRIVATE"}), ("answered", synthetic(KEY)[2])]
    )
    assert r.run(**args)["selected"] == 1
    assert r.run(**args)["selected"] == 0
    assert r.run(**args, repair=True)["selected"] == 1
    assert r.run(**args, repair=True)["selected"] == 0
    assert [b["attempt"] for b, _ in calls] == [1, 2]
    assert b"schema_mismatch" in calls[1][1] and b"PRIVATE" not in calls[1][1]
    result = r.recheck.replay(x.page, x.p, x.image, r.recheck.index(x.rows)[KEY], [])
    assert result["previous_attempt"]["errors"] and result["decisions"]
    result["previous_attempt"]["errors"] = []
    with pytest.raises(ValueError):
        r.run(**(args | _parent(x, reviews=[result])), repair=True)


@pytest.mark.parametrize(
    "change",
    [
        "sparse",
        "development",
        "stratum",
        "exposed",
        "detached_pilot",
        "eligibility",
        "held",
        "shipment",
        "limited",
        "raster_only",
        "training",
        "transfer",
        "prior",
        "unpaired",
        "native",
        "owner",
        "reserve",
        "split",
        "pending",
        "wrong_lane",
        "other_lane_beyond_limit",
    ],
)
def test_known_form_refusals_before_any_request(inventory, change):
    x = inventory
    known_form(x)
    m, p = x.authority, x.p
    mutations = {
        "held": ("annotation_holds", ["possible_repeated_content"]),
        "shipment": ("shipment_boundaries", ["validation"]),
        "limited": ("limited_review_eligible", True),
        "raster_only": ("raster_only", True),
        "training": ("training_approved", True),
        "transfer": ("transfer_approved", True),
        "prior": ("prior_stage_status", "needs_review"),
        "eligibility": ("annotation_eligible", False),
    }
    if change in mutations:
        k, v = mutations[change]
        m[k] = v
    if change in ("sparse", "development", "owner", "reserve", "split"):
        values = {
            "sparse": dict(disposition="sparse_review"),
            "development": dict(disposition="development", development_eligible=True),
            "owner": dict(owner=list(THIRD)),
            "reserve": dict(disposition="transfer_reserve"),
            "split": dict(split="val"),
        }[change]
        p["split_binding"].update(values)
        m.update(values)
        if change == "sparse":
            m["annotation_lane"] = x.plan.pages[KEY] = p["stratum"] = "sparse_review"
    if change in ("stratum", "exposed"):
        p["stratum"] = "comparison" if change == "stratum" else "exposed"
    if change == "detached_pilot":
        x.plan.corpus.pilot[KEY] = "exposed"
    if change == "native":
        p["native_ref"] = dict(p["native_ref"], record_sha256="changed")
    seal(p)
    keys = [KEY]
    if change == "unpaired":
        keys.append(LATER)
    if change == "other_lane_beyond_limit":
        keys.append(THIRD)
    args = x.args(*keys)
    if change == "pending":
        x.rows.append((4, r.recheck.binding(x.page, p, b"data", 1), "pending", 1, None))
    lane = "development" if change == "wrong_lane" else "known_form"
    with pytest.raises(ValueError):
        r.run(**args, lane=lane, limit=1, send=True)


def test_known_form_crop_veto(inventory):
    x = inventory
    known_form(x)
    args = dict(**x.args(KEY), lane="known_form")
    parent = r._parent(x.rows, args["through"], args["sha256"])
    append(x, parent)
    for repair in (False, True):
        status = r.run(**args, repair=repair, send=True)
        assert not status["selected"] and status["dispositions"]["already_focused"] == 1


def test_diagnostic_replays_without_new_attempts(inventory):
    x = inventory
    x.p["stratum"] = "exposed"
    x.plan.corpus.pilot[KEY] = "exposed"
    seal(x.p)
    args = x.args(KEY)
    assert r.run(**args, send=True)["dispositions"] == {"diagnostic": 1}
    raw = r.recheck.payload(x.page, x.p, x.image, None)
    x.rows.append((4, r.recheck.binding(x.page, x.p, raw, 1), "answered", 1, _data({})))
    report = r.run(**args, repair=True, send=True)
    assert report["selected"] == 0
    assert report["dispositions"] == {"diagnostic": 1, "replayed": 1}


def test_invalid_lane_before_setup(monkeypatch):
    monkeypatch.setattr(r.scope, "snapshot", lambda: pytest.fail("unexpected ledger access"))
    for bad in ("sparse_review", "local", "fixed", "mixed", None):
        with pytest.raises(ValueError):
            r.run(3, "f" * 64, None, "b" * 64, 1, lane=bad)


def test_inventory_publication_replays_both_lanes_and_refuses_unsafe_membership(
    inventory, monkeypatch
):
    from types import SimpleNamespace

    x = inventory
    known_form(x)
    head = _parent(x)
    calls = mock_sender(monkeypatch, x, [("answered", synthetic(KEY)[2])] * 2)
    for k in (KEY, THIRD):
        r.run(
            **head,
            **_rank(x, (k,)),
            workers=2,
            send=True,
            lane=x.plan.authority[k]["annotation_lane"],
        )
    assert len(calls) == 2
    x.plan.original = {}
    ev = SimpleNamespace(panels={}, history=x.control, corpus=x.plan.corpus, inventory=lambda p: [])
    snapshots = []
    monkeypatch.setattr(r.scope, "snapshot", lambda through: x.rows[:through])
    monkeypatch.setattr(r.scope, "original", lambda: {"counts": {"calls": 0}})
    monkeypatch.setattr(review.release, "Evidence", lambda: ev)
    monkeypatch.setattr(review, "evaluate", lambda ev, plan, k, old, entries: (k, x.proposals[k]))
    monkeypatch.setattr(review.documents, "assemble", lambda *args: [{"n_proposals": 3}])
    monkeypatch.setattr(review.queues, "route", lambda *args: [])
    monkeypatch.setattr(review.release, "counts", lambda *args: dict(occurrences=4700, attempted=3))
    monkeypatch.setattr(review, "publish", lambda mode, root, data, **kw: snapshots.append(data))
    review.run("build", len(x.rows), workers=2, inventory=True)
    (data,) = snapshots
    assert {address(row["binding"]) for row in data["cell_reviews"]} == {KEY, THIRD}
    assert all(row["decisions"] and not row["training_approved"] for row in data["cell_reviews"])
    assert ev.panels[KEY] == "known_form"
    x.plan.authority[THIRD]["transfer_approved"] = True
    with pytest.raises(ValueError):
        review.run("verify", len(x.rows), workers=2, inventory=True)
    assert len(snapshots) == 1
