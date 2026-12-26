"""Private question queues against synthetic sealed snapshots. Forbid submissions."""

import json
from copy import deepcopy

import pytest

pytest.importorskip("cv2")
from test_r38_focused import packet as packet
from test_r38_focused import private as private
from test_r38_revisit import KEY, LATER, THIRD, _parent, known_form, pair, seal
from test_r38_revisit import inventory as inventory

from scripts.r38_refine import recovery_questions as q
from scripts.r38_refine import revisit
from scripts.r38_supervision.store import address, encode, publish, sha


def _evidence(full):
    box = [0, 0, 1, 0.12]
    local = {}
    for family in ("rules", "opens", "more", "ends", "paths"):
        edges = {}
        for side, x in zip(q.masks.SIDES, box, strict=True):
            yes = full and family == "rules"
            edges[side] = dict(
                coordinate_norm=x if yes else None,
                coordinate_mask=yes,
                status="observed",
                weight_mask=False,
                weight=None,
            )
        local[family] = dict(regions=[dict(id="R01", edges=edges)])
    return dict(local=local, screen=dict(boxes={"R01": box}))


def _snapshot(x, monkeypatch, *, focus=False):
    monkeypatch.setattr(q, "ROOT", x.root)
    monkeypatch.setattr(q.scope, "snapshot", lambda n: x.rows[:n])
    pair(x)
    for k, p in x.proposals.items():
        p["transport"] = "ocean"
        seal(p)
        x.plan.authority[k].update(benchmark24_block=True, prior_reader_block=False)

    # This failed call still retires the third page. The cover has a separate
    # attribute question only. Neither award nor failure creates eligibility.
    def review(k, task):
        p = x.proposals[k]
        b = dict(p["attempts"][0]["binding"], task=task, proposal_sha256=p["proposal_sha256"])
        x.rows.append((len(x.rows) + 1, b, "unconfirmed", 1, {}))
        return dict(
            binding=b,
            call_id=len(x.rows),
            status="unconfirmed",
            decisions=None,
            training_approved=False,
        )

    paid = review(THIRD, q.focused.TASK if focus else q.recheck.TASK)
    attr = review(KEY, q.recheck.ATTRIBUTE_TASK)
    _parent(x, reviews=[] if focus else [paid])
    n = len(x.rows)
    stage = f"extraction-{n:05d}"
    folder = x.root / stage
    meta = json.loads((folder / "summary.json").read_bytes())
    # Historical transport code is permitted to differ after a budget change.
    meta["code"]["scripts/r38_supervision/transport.py"] = "a" * 64
    for name, raw in (
        ("attribute_reviews", encode(attr)),
        ("focused_reviews", encode(paid) if focus else b""),
    ):
        filename = name + ".jsonl"
        (folder / filename).write_bytes(raw)
        meta["files"][filename] = sha(raw)
    (folder / "summary.json").write_bytes(encode(meta))
    parents = {stage: sha(encode(meta))}
    audit = f"audit-{n:05d}"
    parents[audit] = publish(
        "build",
        x.root / audit,
        {},
        use="private_measurements_only",
        parents={**parents, "membership": q.scope.MEMBERSHIP},
    )
    rows, items = [], []
    offset = 0
    for k, p in x.proposals.items():
        a = x.plan.authority[k]
        digest = p["proposal_sha256"]
        item = dict(
            _evidence(k == KEY),
            proposal_sha256=digest,
            training_approved=False,
            sha256=k[0],
            page_index=k[1],
            logical_index=a["logical_index"],
            pdf_id=a["pdf_id"],
            annotation_lane=a["annotation_lane"],
        )
        raw = encode(item)
        anchor = dict(proposal_sha256=digest, regions=[dict(id="R01", supported_role=None)])
        rows.append(
            dict(
                a,
                proposal_sha256=digest,
                role_anchor=anchor,
                blocks=["mis_staged_page", "page_role_evidence"] if k == LATER else [],
                observation=dict(
                    file="observations/0000.jsonl", offset=offset, length=len(raw), sha256=sha(raw)
                ),
                pair_call_id=x.pairs[0]["call_id"] if k == LATER else None,
                attribute_call_id=attr["call_id"] if k == KEY else None,
                review_call_id=paid["call_id"] if k == THIRD and not focus else None,
                warnings=[],
            )
        )
        offset += len(raw)
        items.append(item)
    obs = f"observations-{n:05d}"
    parents[obs] = publish(
        "build",
        x.root / obs,
        {"observations/0000": items},
        use="private_reconciled_observations",
        parents=parents,
    )
    digest = publish(
        "build",
        x.root / f"preview-{n:05d}",
        dict(manifest=rows),
        use="private_preview",
        through=n,
        final=False,
        parents=parents,
    )
    return n, digest


@pytest.mark.parametrize("focus, lane", [(False, "development"), (True, "known_form")])
def test_authenticated_selection_and_revisit_round_trip(
    inventory, monkeypatch, capsys, focus, lane
):
    x = inventory
    if lane == "known_form":
        known_form(x)
    n, digest = _snapshot(x, monkeypatch, focus=focus)
    q.run("build", n, digest)
    receipt = json.loads(capsys.readouterr().out)
    # A later paid call is outside the reproducible prefix. Live submitters
    # still apply revisit.schedule to their full ledger, including this call.
    x.rows.append((n + 1, {"task": "cell_review"}, "pending", 1, None))
    q.run("verify", n, digest)
    assert receipt == json.loads(capsys.readouterr().out)
    root = x.root / f"recovery-questions-{n:05d}"
    assert receipt["counts"] == {"paid": 1, "covers_" + lane: 1, "later_" + lane: 1}
    assert receipt["queued_flags"]["benchmark24_block"] == 2
    assert receipt["candidate_support"] == {
        "covers_" + lane: {"full_rectangle": 1},
        "later_" + lane: {"no_sides": 1},
    }
    for section, expected in (("covers", [KEY]), ("later", [LATER]), ("fresh", [KEY, LATER])):
        name = f"{section}_{lane}.jsonl"
        keys = revisit._shortlist(root / name, receipt["files"][name]["sha256"])
        assert list(keys) == expected
        assert list(keys.values()) == [x.proposals[k]["proposal_sha256"] for k in expected]
    (other,) = set(q.recheck.LANES) - {lane}
    assert (root / f"fresh_{other}.jsonl").read_bytes() == b""
    with pytest.raises(ValueError, match="Changed input"):
        q.prepare(n, "0" * 64)
    location = x.root / f"observations-{n:05d}" / "observations/0000.jsonl"
    location.write_bytes(location.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed input"):
        q.prepare(n, digest)


def test_failed_missing_and_detached_pairs(inventory):
    x = inventory
    pair(x)
    p = x.proposals[LATER]
    p["transport"] = None
    both = x.pairs[0]
    row = dict(
        x.plan.authority[LATER],
        pair_call_id=both["call_id"],
        warnings=[],
        blocks=["mis_staged_page", "entered_cargo_on_terms", "page_scope_unresolved"],
    )
    assert q._exclusion(row, p, KEY, both) is None
    assert q._exclusion(dict(row, pair_call_id=None), p, KEY, None) == "unstable_pair"
    assert q._exclusion(row, p, KEY, dict(both, parsed=None)) == "unstable_pair"
    assert q._exclusion(row, p, KEY, dict(both, errors=["bad"])) == "unstable_pair"
    with pytest.raises(ValueError, match="owner"):
        q._exclusion(row, p, THIRD, both)
    for change in ({"relationship": "repeat"}, {"same_shipment": False}, {"page_role": "other"}):
        assert q._exclusion(row, p, KEY, dict(both, parsed={**both["parsed"], **change}))
    assert q._exclusion(dict(row, warnings=["different_bill_citation"]), p, KEY, both)


def test_page_scope_and_local_disputes(inventory):
    row = inventory.authority
    row.update(pair_call_id=None, blocks=sorted(q._LOCAL | q._GEOMETRY))
    proposal = dict(inventory.p, transport="ocean")
    assert q._exclusion(row, proposal, KEY, None) is None
    for issue in (
        *q._ROLE,
        "bow",
        "angle_disagreement",
        "scope_or_transport",
        "borderless_conflict",
        "possible_copy",
        "different_shipment_claim",
        "unrecognized",
    ):
        assert q._exclusion(dict(row, blocks=[issue]), proposal, KEY, None)
    for change in (
        {"reader_errors": ["failed"]},
        {"regions": []},
        {"stratum": "exposed"},
        {"transport": "road"},
        {"transport": None},
        {"page_role": "other"},
    ):
        assert q._exclusion(row, {**proposal, **change}, KEY, None)
    assert q._exclusion(dict(row, annotation_holds=["protected"]), proposal, KEY, None)


def test_local_opportunity_ignores_affected_cells_and_existing_facts(inventory):
    p = inventory.p
    anchor = dict(
        proposal_sha256=p["proposal_sha256"], regions=[dict(id="R01", supported_role=None)]
    )
    row = _evidence(True)
    assert q._contribution(p, row, anchor, set()) == (8, 2, 2)
    assert q._contribution(p, row, anchor, {"R01"}) == (0, 0, 0)
    anchor["regions"][0]["supported_role"] = "page_number"
    assert q._contribution(p, row, anchor, set()) == (4, 1, 1)
    assert q._contribution(p, _evidence(False), anchor, set()) == (0, 0, 1)
    row["local"]["rules"]["regions"][0]["edges"]["right"]["coordinate_norm"] = 0.7
    with pytest.raises(ValueError, match="Misplaced physical edge"):
        q._contribution(p, row, anchor, set())
    p = deepcopy(p)
    p["regions"].extend(dict(id=k, ownership_confidence_mask={}) for k in "abcd")
    after = dict(substantial_overlap_pairs=[["a", "b"]], polygon_center_outside=[0])
    attr = dict(regions=[dict(id="d", basis="compound")])
    assert q._affected(p, after, attr) == {"R01", "a", "b", "d"}
    with pytest.raises(ValueError, match="Unbound"):
        q._affected(p, dict(after, polygon_center_outside=[99]), attr)


def test_rank_physical_tiers_split_role_and_isolation_rotation():
    def item(num, role, split, group, score):
        return dict(
            sha256=str(num) * 64,
            page_index=num,
            role=role,
            split=split,
            proposal_sha256="b" * 64,
            isolation_group_id=group,
        ), score

    rows = [
        item(1, "R", "train", "a", (16, 4, 4)),
        item(2, "R", "train", "a", (12, 3, 3)),
        item(3, "R", "train", "b", (8, 2, 2)),
        item(4, "R", "expansion", "b", (4, 1, 1)),
        item(5, "L", "train", "b", (4, 1, 1)),
        item(6, "L", "train", "b", (18, 0, 6)),
        item(7, "R", "train", "c", (0, 0, 9)),
    ]
    assert [r["page_index"] for r in q._rank(rows)] == [1, 5, 4, 3, 2, 6, 7]
    assert q._rank(rows) == q._rank(reversed(rows))
    assert len({address(r) for r in q._rank(rows)}) == len(rows)
