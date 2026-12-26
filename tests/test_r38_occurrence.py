"""Synthetic private-ledger checks. No actual corpus or payment records."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.r38_refine import audit, membership, occurrence, scope
from scripts.r38_supervision import store

FACE = ("a", 6)
BACK = ("a", 7)
REF = ("b", 9)
VAL = ("c", 1)


@pytest.fixture
def inventory(monkeypatch):
    db = SimpleNamespace(pages={}, selected={}, documents=[])
    s = SimpleNamespace(
        plan=SimpleNamespace(corpus=SimpleNamespace(db=db)),
        members={},
        pages={},
        docs={},
        proposals={},
        checks={},
        pairs={},
        focus={},
        attributes={},
    )
    manifest = {}
    source = []
    serial = 0

    def call(k, kind=None, first=None, previous=None, failed=False):
        nonlocal serial
        serial += 1
        m = s.members[k]
        binding = dict(
            sha256=k[0],
            page_index=k[1],
            selection=store.PARENT,
            raster=m["raster_sha256"],
            attempt=2 if previous else 1,
        )
        if first:
            binding["first_page"] = [*first, s.members[first]["raster_sha256"]]
        if kind:
            binding["task"] = kind
            if kind != "cell_review":
                binding["membership"] = scope.MEMBERSHIP
            if kind != "limited_read":
                binding["proposal_sha256"] = manifest[k]["proposal_sha256"]
        r = dict(
            call_id=serial,
            binding=binding,
            status="answered",
            training_approved=False,
            previous_attempt=previous,
            errors=["rejected"] if failed else [],
        )
        if first:
            r["parsed"] = None if failed else {"role": "L"}
        else:
            r["decisions"] = None if failed else {}
        return r

    def add(key, use, split, prior, form, roles):
        owner = None if roles == ["reference"] else list(key)
        h = key[0]
        native = dict(
            pdf_id=h,
            owner=owner,
            sequence_observed=owner is not None,
            use=use,
            split=split,
            training_approved=False,
            pages=[],
        )
        doc = dict(
            native, pages=[], n_occurrences=len(roles), split_group_id=h, isolation_group_id=form
        )
        db.documents.append(native)
        s.docs[h] = doc
        decision = dict(sha256=h, page_index=key[1], occurrences=[])
        source.append(decision)
        for pos, role in enumerate(roles):
            seq = key[1] + pos
            k = h, seq
            logical = seq if owner is None else pos
            artwork = role if role in {"repeat", "reserved"} else "primary"
            entry = dict(
                source_sha256=h,
                source_page_index=seq,
                role="L" if artwork != "primary" else role,
                artwork=artwork,
                page_index=logical,
            )
            native["pages"].append(entry)
            src = dict(
                sha256=h,
                page_index=seq,
                role=entry["role"],
                artwork=artwork,
                use=use,
                split=split,
                owner=owner,
                training_approved=False,
                raster_only=False,
                original_pixel_sha256=k,
                raster_sha256=f"{h}-{seq}",
            )
            decision["occurrences"].append(src)
            if artwork != "primary":
                src["original_pixel_sha256"] = BACK if artwork == "repeat" else VAL
                doc["pages"].append(
                    dict(entry, stage_status="sequence_only", controls={}, proposal_sha256=None)
                )
                continue
            entry["raster_sha256"] = src["raster_sha256"]
            db.selected[k] = src
            db.pages[k] = dict(record_sha256=f"record-{k}")
            held = split == "val" or prior in membership.RESERVES
            m = dict(
                src,
                logical_index=logical,
                pdf_id=h,
                split_group_id=h,
                isolation_group_id=form,
                family_verified=False,
                benchmark24_block=False,
                prior_reader_block=False,
                disposition=prior,
                development_eligible=prior == "development",
                collision_signals=[],
                shipment_boundaries=[prior] if held else [],
                isolation_boundaries=["val"] if form == "f" else [],
            )
            m.update(membership._permission(m, held, False))
            s.members[k] = m
            proposal = None
            if not held:
                limited = m["limited_review_eligible"]
                proposal = dict(
                    source_sha256=h,
                    source_page_index=seq,
                    training_approved=False,
                    proposal_sha256=f"proposal-{k}",
                    stage_status="needs_review",
                    reader_errors=[],
                    stratum=m["annotation_lane"],
                    attempts=[call(k, "limited_read" if limited else None)],
                )
                s.proposals[k] = proposal
            item = dict(
                entry,
                native_record_sha256=db.pages[k]["record_sha256"],
                stage_status=proposal["stage_status"] if proposal else "unrequested",
                proposal_sha256=proposal["proposal_sha256"] if proposal else None,
            )
            doc["pages"].append(item)
            s.pages[k] = dict(
                sha256=h,
                page_index=seq,
                native_ref=db.pages[k],
                training_approved=False,
                stage_status=item["stage_status"],
                proposal_sha256=item["proposal_sha256"],
            )
            a = audit.status(m, proposal, {} if m["annotation_eligible"] else None)
            route = a.pop("decision")
            row = dict(
                a,
                source_decision=route,
                route=route,
                raster_sha256=src["raster_sha256"],
                target=None,
                family_verified=False,
                benchmark24_block=False,
                prior_reader_block=False,
                native_record_sha256=item["native_record_sha256"],
                **dict.fromkeys(occurrence._DENIED, False),
            )
            if m["annotation_eligible"]:
                row.update(observation={}, route="review", blocks=["held"], joint_gaps=None)
            manifest[k] = row

    add(FACE, "bill", "train", "boundary_review", "f", ["F", "L", "repeat", "reserved"])
    add(REF, "fixed", "train", "limited_only", "g", ["reference"])
    add(("c", 0), "bill", "val", "historical_validation", "f", ["F", "L"])
    add(("d", 0), "bill", "expansion", "acceptance_reserve", "h", ["F"])
    add(("e", 0), "bill", "expansion", "transfer_reserve", "i", ["F"])
    add(("j", 0), "bill", "expansion", "sparse_review", "j", ["F"])
    add(("k", 0), "bill", "train", "development", "k", ["F"])
    add(("l", 0), "local", "train", "limited_only", "l", ["F"])
    previous = call(BACK, first=FACE, failed=True)
    pair = s.pairs[BACK] = call(BACK, first=FACE, previous=previous)
    s.proposals[BACK]["sequence_check"] = dict(
        call_id=pair["call_id"], evidence_sha256=store.sha(store.encode(pair))
    )
    manifest[BACK]["pair_call_id"] = pair["call_id"]
    s.checks[FACE] = call(FACE, "cell_review")
    manifest[FACE]["review_call_id"] = s.checks[FACE]["call_id"]
    s.focus[FACE] = call(FACE, "focus_review")
    s.attributes[FACE] = call(
        FACE, "attribute_review", previous=call(FACE, "attribute_review", failed=True)
    )
    manifest[FACE].update(
        attribute_call_id=s.attributes[FACE]["call_id"],
        route="measurements",
        target={"file": "measurements/0000.jsonl"},
        blocks=[],
        joint_gaps=["unknown"],
    )
    s.meta = {
        "counts": dict(
            documents=len(db.documents),
            pages=len(manifest),
            occurrences=len(manifest) + 2,
            attempted=len(s.proposals),
            calls=serial,
            calls_by_outcome={"answered": serial},
        )
    }
    monkeypatch.setattr(
        store, "selected", lambda name: source if name == "decisions" else pytest.fail(name)
    )
    return s, manifest, source


def test_complete_private_chain(inventory):
    s, manifest, _ = inventory
    before = deepcopy(manifest)
    rows, counts = occurrence.analyze(s, manifest, final=True)
    assert manifest == before
    assert counts["occurrences"] == 12 and counts["primaries"] == 10
    assert counts["pairs"] == {"parsed": 1, "not_required": 11}
    assert counts["attributes"] == {"parsed": 1, "unrequested": 11}
    assert counts["calls"] == {
        "pair": 2,
        "cell_review": 1,
        "focus_review": 1,
        "attribute_review": 2,
        "bill_read": 4,
        "limited_read": 2,
    }
    assert counts["isolation"]["known_validation_forms"] == 1
    assert counts["aliases"]["reserved_matches_restricted"] == 1
    assert rows[0]["target_present"] and not any(r["training_approved"] for r in rows)
    assert rows[0]["attribute_call_ids"] == [11, 12]
    assert rows[1]["pair_owner"] == list(FACE) and rows[1]["pair_call_ids"] == [7, 8]
    for r in rows[2:4]:
        assert r["route"] == "sequence_only" and r["pair_owner"] is None
        assert not r["primary_call_ids"] and not r["target_present"]
        assert "raster_sha256" not in r and "controls" not in r
    assert (
        rows[4]["logical_index"] == 9
        and rows[4]["sequence_index"] == 0
        and rows[4]["owner"] is None
    )
    assert rows[4]["route"] == "visible_print_only"
    assert sum(r["route"] == "withheld_by_scope" for r in rows) == 4


def test_joint_preview_and_final(inventory):
    s, manifest, _ = inventory
    manifest[FACE].update(route="joint", joint_gaps=[], target={"file": "joint/0000.jsonl"})
    assert occurrence.analyze(s, manifest, final=False)[0][0]["training_approved"] is False
    manifest[FACE]["training_approved"] = True
    assert occurrence.analyze(s, manifest, final=True)[0][0]["training_approved"] is True
    with pytest.raises(ValueError):
        occurrence.analyze(s, manifest, final=False)


def test_previous_preview_without_attributes_or_pair(inventory):
    s, m, _ = inventory
    s.attributes.clear()
    s.focus.clear()
    s.checks.clear()
    s.pairs.clear()
    del m[FACE]["review_call_id"], m[FACE]["attribute_call_id"], m[BACK]["pair_call_id"]
    del s.proposals[BACK]["sequence_check"]
    s.meta["counts"].update(calls=6, calls_by_outcome={"answered": 6})
    assert occurrence.analyze(s, m, final=False)[1]["pairs"]["awaiting"] == 1
    with pytest.raises(ValueError, match="comparison"):
        occurrence.analyze(s, m, final=True)


def test_failed_reviews_are_accounted_without_promoting(inventory):
    s, m, _ = inventory
    s.pairs[BACK].update(parsed=None, errors=["failed"])
    s.attributes[FACE].update(decisions=None, errors=["failed"])
    s.proposals[BACK]["sequence_check"]["evidence_sha256"] = store.sha(store.encode(s.pairs[BACK]))
    rows, counts = occurrence.analyze(s, m, final=True)
    assert counts["pairs"]["failed"] == counts["attributes"]["failed"] == 1
    assert not rows[1]["training_approved"]


def test_reader_failures_and_reserved_without_local_match(inventory):
    s, manifest, decisions = inventory
    decisions[0]["occurrences"][3]["original_pixel_sha256"] = "held elsewhere"
    for k in (BACK, REF):
        s.docs[k[0]]["pages"][int(k == BACK)]["stage_status"] = "reader_failed"
        s.proposals[k].update(reader_errors=["failure"], stage_status="reader_failed")
        s.pages[k]["stage_status"] = "reader_failed"
    manifest[BACK].update(source_decision="bill_reader_failed", blocks=["reader_errors"])
    manifest[REF].update(source_decision="limited_reader_failed", route="limited_reader_failed")
    rows, counts = occurrence.analyze(s, manifest, final=True)
    assert counts["aliases"]["reserved_no_primary"] == 1
    assert rows[1]["pair_status"] == "parsed" and rows[1]["route"] == "review"
    assert rows[4]["route"] == "limited_reader_failed"
    assert not any(rows[i]["target_present"] for i in (1, 4))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s, m, x: m.pop(BACK),
        lambda s, m, x: m[FACE].update(annotation_lane="development"),
        lambda s, m, x: m[BACK].update(pair_call_id=None),
        lambda s, m, x: m[FACE].update(attribute_call_id=None),
        lambda s, m, x: m[FACE].update(review_call_id=None),
        lambda s, m, x: m[VAL].update(target={"file": "joint/0000.jsonl"}),
        lambda s, m, x: m[REF].update(target={}, route="measurements"),
        lambda s, m, x: m[("j", 0)].update(
            target={}, route="measurements", blocks=[], joint_gaps=["x"]
        ),
        lambda s, m, x: m[("l", 0)].update(field_supervision_approved=True),
        lambda s, m, x: m[("d", 0)].update(training_approved=True),
        lambda s, m, x: m[("e", 0)].update(transfer_approved=True),
        lambda s, m, x: s.members[REF].update(annotation_eligible=True),
        lambda s, m, x: s.members[FACE].update(transfer_approved=True),
        lambda s, m, x: s.members[FACE].update(shipment_boundaries=["val"]),
        lambda s, m, x: s.members[FACE].update(collision_signals=["pixels"]),
        lambda s, m, x: s.members[("k", 0)].update(isolation_group_id="f"),
        lambda s, m, x: s.members[("k", 0)].update(split_group_id="c"),
        lambda s, m, x: s.members[("e", 0)].update(isolation_group_id="h"),
        lambda s, m, x: s.proposals[FACE].update(stratum="exposed"),
        lambda s, m, x: s.meta["counts"].update(occurrences=11),
        lambda s, m, x: s.meta["counts"].update(calls=13),
        lambda s, m, x: s.meta["counts"].update(calls_by_outcome={"incomplete": 12}),
        lambda s, m, x: s.pairs[BACK]["binding"].update(first_page=[*VAL, "c-1"]),
        lambda s, m, x: s.pairs[BACK]["previous_attempt"].update(status="pending"),
        lambda s, m, x: s.checks[FACE].update(call_id=1),
        lambda s, m, x: s.focus[FACE]["binding"].update(proposal_sha256="changed"),
        lambda s, m, x: s.attributes[FACE]["binding"].update(membership="changed"),
        lambda s, m, x: s.attributes[FACE]["binding"].pop("membership"),
        lambda s, m, x: s.attributes[FACE]["previous_attempt"]["binding"].update(
            task="cell_review"
        ),
        lambda s, m, x: s.attributes[FACE].update(training_approved=True),
        lambda s, m, x: s.proposals[REF]["attempts"][0]["binding"].update(task="cell_review"),
        lambda s, m, x: s.docs["a"]["pages"][2].update(native_record_sha256="forbidden"),
        lambda s, m, x: s.docs["a"]["pages"][2].update(controls={"proposal": True}),
        lambda s, m, x: s.docs["a"]["pages"][2].update(page_index=9),
        lambda s, m, x: s.docs["a"].update(n_occurrences=3),
        lambda s, m, x: x[0]["occurrences"][2].update(original_pixel_sha256=VAL),
        lambda s, m, x: x[0]["occurrences"][3].update(original_pixel_sha256=BACK),
        lambda s, m, x: x[0]["occurrences"][2].update(original_pixel_sha256=None),
        lambda s, m, x: x[0]["occurrences"][0].update(original_pixel_sha256=BACK),
        lambda s, m, x: x[0]["occurrences"].pop(),
    ],
)
def test_refuse_tampering_and_cross_boundary_links(inventory, mutate):
    mutate(*inventory)
    with pytest.raises(ValueError):
        occurrence.analyze(*inventory[:2], final=True)
