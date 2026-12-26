"""Negative controls for final read-back, release permissions and review ordering."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

pytest.importorskip("cv2")
from test_r38_layout_targets import payload, put

from scripts.r38_refine import certify, coverage, dataset, layout_targets, priorities
from scripts.r38_supervision.store import encode, sha


def sample(i=1):
    r = dict(
        sha256=str(i) * 64,
        page_index=0,
        logical_index=0,
        pdf_id="doc" + str(i),
        split="expansion",
        annotation_lane="development",
        split_group_id="s",
        isolation_group_id="g",
        proposal_sha256="q",
        benchmark24_block=False,
        prior_reader_block=False,
        training_approved=False,
        route="measurements",
        use="bill",
        role="F",
        annotation_holds=[],
        blocks=[],
        observation={"file": "w"},
        attribute_call_id=None,
        review_call_id=None,
    )
    d = payload()
    put(d["conditioning"], page_role="cover_bl")
    put(d["regions"][0], fill_style="none", semantic_role="shipper", x1=0.1)
    put(d["page"], aspect_ratio=0.6)
    r["joint_gaps"] = layout_targets.gaps(d)
    p = dict(
        {k: r[k] for k in certify._ID},
        **dict.fromkeys(certify._DENY, False),
        view=r["route"],
        training_approved=False,
        field_supervision_approved=True,
        missing_state="[UNLABELED]",
        loss_weight=1,
        protocol=dataset.PROTOCOL,
        targets=d,
    )
    raw = encode(p)
    r["target"] = dict(file="measurements/0000.jsonl", offset=0, length=len(raw), sha256=sha(raw))
    return r, p


@pytest.mark.parametrize(
    "change",
    [
        lambda r, p: p.update(text="extra"),
        lambda r, p: p.update(training_approved=True),
        lambda r, p: p.update(field_supervision_approved=False),
        lambda r, p: p.update(loss_weight=True),
        lambda r, p: p.update(loss_weight=0.5),
        lambda r, p: p.update(text_reuse_approved=True),
        lambda r, p: p.update(clerk_approved=True),
        lambda r, p: p.update(transfer_approved=True),
        lambda r, p: r.update(annotation_holds=["hold"]),
        lambda r, p: r.update(blocks=["geometry"]),
        lambda r, p: r.update(joint_gaps=[]),
        lambda r, p: r.update(role="L"),
        lambda r, p: p.update(page_index=1),
        lambda r, p: p.update(protocol="else"),
        lambda r, p: put(p["targets"]["regions"][2], x1=0.4),
        lambda r, p: p["targets"]["conditioning"]["mask"].update(has_freight_table=False),
    ],
)
def test_bad_publication(change):
    r, p = sample()
    assert certify.validate_record(r, p, True) is p["targets"]
    change(r, p)
    with pytest.raises(ValueError):
        certify.validate_record(r, p, True)


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("side", ["manifest", "payload", "both"])
@pytest.mark.parametrize(
    ("name", "valid", "injected"),
    [
        ("page_index", 0, False),
        ("page_index", 1, True),
        ("logical_index", 0, False),
        ("logical_index", 1, 1.0),
        ("prior_reader_block", False, 0),
        ("benchmark24_block", True, 1),
        ("benchmark24_block", False, 0.0),
    ],
)
def test_identifiers_keep_registered_types_even_if_both_copies_agree(
    final, side, name, valid, injected
):
    row, payload = sample()
    payload.update(field_supervision_approved=final, loss_weight=1 if final else None)
    row[name] = payload[name] = valid
    assert certify.validate_record(row, payload, final) is payload["targets"]
    if side != "manifest":
        payload[name] = injected
    if side != "payload":
        row[name] = injected
    assert row[name] == payload[name]
    with pytest.raises(ValueError, match="Unexpected or overprivileged supervision"):
        certify.validate_record(row, payload, final)


@pytest.mark.parametrize(
    "issue", ["offset", "length", "hash", "extra", "order", "observation", "unlisted"]
)
def test_verify_byte_ranges(tmp_path, issue):
    r, p = sample()
    k = r["sha256"], 0
    link = r["target"]

    def read(raw, files):
        path = tmp_path / link["file"]
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
        group = [(k, {}, dict(proposal_sha256="q"), {"file": "w"})]
        return list(certify.read_group(tmp_path, {link["file"]: sha(raw)}, files, 0, group, {k: r}))

    raw = encode(p)
    assert read(raw, {link["file"]})[0][-1] == p
    unread = {link["file"]}
    if issue == "offset":
        link["offset"] = 1
    if issue == "length":
        link["length"] -= 1
    if issue == "hash":
        link["sha256"] = "unknown"
    if issue == "extra":
        raw += raw
    if issue == "order":
        raw = encode(dict(p, page_index=1))
        link["sha256"] = sha(raw)
    if issue == "observation":
        r["observation"] = None
    if issue == "unlisted":
        unread.clear()
    with pytest.raises(ValueError):
        read(raw, unread)


def test_track_suffix_has_provenance_and_no_synthetic_start():
    slots = []
    for i in range(7):
        used = True if i < 2 else None
        values = dict(
            used=used,
            x_start=i / 10 if used else None,
            hdr_left_divider=None,
            body_left_divider=None,
        )
        slots.append(dict(k=i, **values, masks={k: v is not None for k, v in values.items()}))
    t = dict(status="supported_groups", slots=slots, header_id="R01")
    witness = dict(
        source_status=t["status"],
        status="closed_header",
        proof=dict(cells=[{}, {}], header_id="R01"),
        candidate_unused=list(range(2, 7)),
    )
    r = dict(
        proposal_sha256="p",
        local=dict(columns=dict(tables=dict(freight=t))),
        inventory=dict(
            scope="agreed_header_only",
            candidate_empty=[],
            proposal_sha256="p",
            training_approved=False,
            reuse_approved=False,
            tables=dict(freight=witness),
        ),
        absence=dict(
            proposal_sha256="p",
            training_approved=False,
            reuse_approved=False,
            absence_confirmed=False,
        ),
    )
    rows = layout_targets.project_tables(r)["freight"]
    assert rows[1]["values"]["x_start"] == 0.1
    assert all(
        c["values"]["x_start"] is None and c["values"]["body_left_divider"] == "[UNUSED]"
        for c in rows[2:]
    )
    for name, value in (
        ("candidate_unused", [1, 2]),
        ("status", "unresolved"),
        ("source_status", "header"),
    ):
        bad = deepcopy(r)
        bad["inventory"]["tables"]["freight"][name] = value
        with pytest.raises(ValueError):
            layout_targets.project_tables(bad)
    r["absence"]["absence_confirmed"] = True
    with pytest.raises(ValueError):
        layout_targets.project_tables(r)


def test_pooled_observed_classes_and_group_concentration():
    c = coverage.Coverage()
    for i in (1, 2, 3):
        r, p = sample(i)
        if i == 3:
            r["isolation_group_id"] = "B"
        c.add(r, p)
    d = c.report()["breakdown"]["all"]
    a = d["fields"]["region/fill_style"]
    assert (a["supported"], a["bills"], a["isolation_groups"]) == (3, 3, 2)
    assert a["effective_groups"] == 9 / 5 and a["class_histogram"]["none"] == 3
    assert d["fields"]["control/has_freight_table"]["class_histogram"]["False"] == 3
    assert d["fields"]["cargo/x_start"]["masked"] == 21
    assert d["pages"]["padding_masked"] == 153


def test_repetition_and_missing_attributes_are_separate_questions():
    manifest = {}
    s = SimpleNamespace(members={}, proposals={}, pairs={}, checks={}, attributes={}, focus={})
    for i in range(1, 9):
        r, _ = sample(i)
        k = r["sha256"], 0
        manifest[k] = r
        s.members[k] = dict(annotation_eligible=True, shipment_boundaries=[])
        p = s.proposals[k] = dict(
            use="bill",
            role="F",
            proposal_sha256="q",
            regions=[{}],
            stratum="comparison",
            reader_errors=[],
        )
        if i == 1:
            r["blocks"] = ["unresolved_semantic_repetition"]
        if i == 2:
            r["blocks"] = ["overlap"]
        if i == 3:
            s.checks[k] = {}
        if i == 4:
            s.attributes[k] = {}
        if i == 5:
            p["stratum"] = "exposed"
        if i == 6:
            p["role"] = "R"
        if i == 7:
            r["annotation_lane"] = "sparse_review"
    q, c = priorities.queues(manifest, s)
    assert len(q["attributes"]) == len(q["missing_attributes_development"]) == 2
    assert len(q["semantic_repetition_development"]) == 1
    assert c["other_blocks"] == c["diagnostic_or_held"] == c["no_stable_pair"] == c["outside"] == 1
    assert q == priorities.queues(dict(reversed(list(manifest.items()))), s)[0]


def test_role_evidence_is_separate_from_blind_jobs():
    s = SimpleNamespace(members={}, proposals={}, pairs={}, checks={}, attributes={}, focus={})
    manifest, evidence = {}, {}
    for i in range(1, 7):
        r, _ = sample(i)
        k = r["sha256"], 0
        manifest[k] = r
        r.update(role="R", blocks=["page_role_evidence"], pair_call_id=i)
        s.members[k] = dict(annotation_eligible=True, shipment_boundaries=[])
        s.pairs[k] = dict(parsed=True)
        s.proposals[k] = dict(
            use="bill",
            role="R",
            proposal_sha256="q",
            regions=[{}],
            stratum="comparison",
            reader_errors=[],
        )
        evidence[k] = dict(
            sha256=k[0],
            page_index=0,
            proposal_sha256="q",
            annotation_lane="development",
            cell_reviewed=i == 2,
            training_approved=False,
            reuse_approved=False,
            pair_call_id=i,
            blocks=r["blocks"].copy(),
            other_blocks=[],
            proof="private",
        )
        if i == 2:
            s.checks[k] = {}
        r["blocks"].append("page_scope_unresolved")
        if i == 3:
            r["blocks"].append("geometry")
        if i == 4:
            evidence[k]["other_blocks"] = ["geometry"]
        if i == 5:
            s.focus[k] = {}
        if i == 6:
            s.pairs[k]["parsed"] = False
    jobs, _ = priorities.queues(manifest, s)
    priorities.additional(manifest, s, evidence, jobs)
    assert jobs["remaining_development"] == [
        dict(sha256="1" * 64, page_index=0, proposal_sha256="q")
    ]
    assert len(jobs["role_evidence"]) == 6
    evidence[k]["proposal_sha256"] = "changed"
    with pytest.raises(ValueError, match="Detached role"):
        priorities.additional(manifest, s, evidence, jobs)
