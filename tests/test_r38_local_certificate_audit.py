"""All inputs are fictitious and all writes stay under pytest's temporary directory."""

import json
from collections import Counter, defaultdict
from types import SimpleNamespace as NS

import pytest
from test_r38_layout_targets import put
from test_r38_local_targets import _records

from scripts.r38_refine import local_certificate_audit as ca
from scripts.r38_refine import local_release as pub
from scripts.r38_supervision.store import PARENT, encode, publish, save, sha

KEY = ("a" * 64, 0)


def _fake(monkeypatch, *, hold=None, assigned=False, collateral=False):
    p, m, o, anc = _records(assigned=assigned)
    key = KEY
    fields = dict(
        sha256=key[0],
        page_index=key[1],
        pdf_id=p["pdf_id"],
        logical_index=0,
        split=p["split"],
        role=p["role"],
        use=p["use"],
        annotation_lane=m["annotation_lane"],
        split_group_id="h",
        isolation_group_id="g",
        proposal_sha256=p["proposal_sha256"],
    )
    flags = dict(
        family_verified=True,
        benchmark24_block=False,
        prior_reader_block=False,
        annotation_holds=[],
        raster_sha256="b" * 64,
        annotation_eligible=True,
        complete_primary_sequence=True,
        owner=list(key),
        complete_document_verified=False,
    )
    member = dict(**fields, **flags)
    rec = dict(
        page_index=0,
        source_sha256=key[0],
        source_page_index=key[1],
        artwork="primary",
        role="F",
        raster_sha256=flags["raster_sha256"],
        proposal_sha256=p["proposal_sha256"],
        native_record_sha256=p["native_ref"]["record_sha256"],
    )
    doc = dict(
        **fields,
        n_occurrences=1,
        pages=[rec],
        owner=list(key),
        sequence_observed=True,
        training_approved=False,
    )
    ev = NS(corpus=NS(page=lambda k: object()))
    s = NS(
        plan=object(),
        ev=ev,
        work=[key],
        proposals={key: p},
        checks={},
        attributes={},
        pairs={},
        members={key: member},
        pages={key: dict(native_ref=p["native_ref"])},
        docs={p["pdf_id"]: doc},
        meta=dict(counts=dict(documents=1, pages=1, occurrences=1)),
    )
    measurement = dict(offset=0, length=123, file="measurements/0000.jsonl", sha256="c" * 64)
    gate = dict(fields, decision="bill_measured", measurement=measurement)
    inputs = NS(s=s, blocks=[(key,)], pages={key: gate}, packets={p["pdf_id"]: object()})
    o["packet"] = {}
    ref = dict(file="observations/0000.jsonl", offset=0, length=23, sha256="d" * 64)
    if hold:
        o["scope"]["blocks"].append(hold)
    row = dict(
        **ca.dataset.source_info(inputs, key),
        **anc,
        route="review",
        target=None,
        stage2_screen=list(o["screen"]["blocks"]),
        blocks=sorted(set(o["screen"]["blocks"] + o["scope"]["blocks"])),
        observation=ref,
        attribute_call_id=None,
        review_call_id=None,
        pair_call_id=None,
        joint_gaps=None,
    )

    def isolate(p, m, o, page, excluded):
        blocked = excluded | ({"R01"} if collateral else set())
        return dict(
            proposal_sha256=p["proposal_sha256"],
            training_approved=False,
            reuse_approved=False,
            blocked_regions=sorted(blocked),
            reasons={
                rid: [dict(reason="requested" if rid in excluded else "touch")] for rid in blocked
            },
        )

    monkeypatch.setattr(ca.page_scope, "analyze", lambda *a: o["scope"])
    monkeypatch.setattr(ca.screen, "screen", lambda *a: o["screen"])
    monkeypatch.setattr(ca.page_resolution, "prepare", lambda *a: object())
    monkeypatch.setattr(
        ca.anchor_roles, "Index", lambda *a: NS(analyze=lambda *a: anc["role_anchor"])
    )
    monkeypatch.setattr(ca.local_isolation, "isolate", isolate)
    obs = NS(
        inputs=inputs,
        parents={"observations-00003": "d" * 64},
        rows=lambda: iter([(key, m, o, ref)]),
    )
    return obs, row


def _build(tmp_path, monkeypatch, *, final=False, hold=None, assigned=False, collateral=False):
    obs, row = _fake(monkeypatch, hold=hold, assigned=assigned, collateral=collateral)
    for module in (ca, pub, ca.dataset):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(ca.observations, "Observations", lambda through, digest: obs)
    monkeypatch.setattr(ca.dataset, "inventory", lambda *a: dict(pages=1))
    monkeypatch.setattr(ca, "code", lambda *a: {"synthetic.py": "e" * 64})
    base = ca.dataset.directory(3, final)
    local = pub.directory(3, final)
    cert = tmp_path / ("certificate-00003" if final else "inspection-00003")
    pin = dict(
        selection_sha256=PARENT, training_approved=False, through=3, final=final, code=ca.code()
    )
    first = dict(
        **pin,
        protocol=ca.dataset.PROTOCOL,
        census=dict(pages=1),
        counts={},
        parents=obs.parents,
        use="masked_layout_only" if final else "private_preview",
        unmasked_training_approved=False,
        routes={"review": 1},
        files={"manifest.jsonl": save("build", base / "manifest.jsonl", encode(row))},
    )
    base_pin = save("build", base / "summary.json", encode(first))
    cert_pin = publish(
        "build",
        cert,
        {k: [] for k in ("occurrences", "coverage", "agreement", "attributes")},
        code=ca.code(),
        parents={base.name: base_pin},
        counts={},
        population={},
        unrestricted_training=False,
        transfer_certified=False,
        use="scope_integrity_and_coverage_only",
        final=final,
    )
    files, routes, counts, _ = pub._process("build", base, first, obs, local, final)
    src = dict(
        **pin,
        protocol=pub.PROTOCOL,
        parents={base.name: base_pin, cert.name: cert_pin},
        files=files,
        routes=dict(routes),
        counts=counts,
        use="conditional_cells_only" if final else "private_preview",
        unrestricted_training=False,
        transfer_certified=False,
    )
    digest = save("build", local / "summary.json", encode(src))
    return local, src, digest


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize(
    "options", [{}, dict(assigned=True), dict(collateral=True), dict(hold="possible_copy")]
)
def test_audit_actual_writer_synthetic_release_and_replay(monkeypatch, tmp_path, final, options):
    source, src, pin = _build(tmp_path, monkeypatch, final=final, **options)

    # This second read must not defer to either decision or release assembly.
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected writer call")

    monkeypatch.setattr(pub, "_process", forbidden)
    monkeypatch.setattr(pub.local_decision.Processor, "evaluate", forbidden)
    monkeypatch.setattr(ca.local_targets, "restrict", forbidden)
    ca.run("build", 3, pin, final)
    ca.run("verify", 3, pin, final)
    summary = ca.directory(3, final) / "summary.json"
    d = json.loads(summary.read_bytes())
    assert d["files"] == {}
    assert d["parents"] == {source.name: pin, **src["parents"]}
    assert d["training_approved"] is d["field_supervision_approved"] is False
    assert d["counts"]["primary"] == d["counts"]["reviewed"] == 1
    assert d["counts"]["routes"] == ({"held": 1} if "hold" in options else {"local": 1})
    if "hold" not in options:
        tally = d["counts"]["local_counts"]
        assert tally["erased_cells"] == (
            4 if options.get("collateral") else 3 if options.get("assigned") else 2
        )
        assert tally["masked_page_role"] == int(bool(options.get("assigned")))
        assert tally["dependency_vetoed_page_role"] == int(bool(options.get("assigned")))
    summary.write_bytes(encode(dict(d, training_approved=True)))
    with pytest.raises(ValueError, match="Changed release"):
        ca.run("verify", 3, pin, final)


def _tamper(root, src, transfer):
    """Update every outer slice, target and membership pin after an inner substitution."""
    i = json.loads((root / "index.jsonl").read_bytes())
    t = json.loads((root / i["trace"]["file"]).read_bytes())
    payload = json.loads((root / i["target"]["file"]).read_bytes())
    transfer(payload, t["proof"])
    t["proof"]["target_sha256"] = sha(encode(payload["targets"]))
    payload["scope_sha256"] = sha(encode(t["proof"]))
    for label, record in (("trace", t), ("target", payload)):
        link = i[label]
        raw = encode(record)
        (root / link["file"]).write_bytes(raw)
        link.update(length=len(raw), sha256=sha(raw))
        src["files"][link["file"]] = sha(raw)
    (root / "index.jsonl").write_bytes(encode(i))
    src["files"]["index.jsonl"] = sha(encode(i))
    (root / "summary.json").write_bytes(encode(src))
    return sha(encode(src))


@pytest.mark.parametrize(
    "transfer",
    [
        lambda r, q: r.update(training_approved=True),
        lambda r, q: r.update(loss_weight=True),
        lambda r, q: r.update(transfer_approved=0),
        lambda r, q: r.update(whole_page=True),
        lambda r, q: r.update(field_supervision_approved=False),
        lambda r, q: r.update(packet_inheritance_approved=True),
        lambda r, q: r.update(inventory_approved=True),
        lambda r, q: r.update(proposal_sha256="z" * 64),
        lambda r, q: q["erased"].pop(),
        lambda r, q: q.update(retired=["multiple_table_anchors"]),
        lambda r, q: q["physical"].clear(),
        lambda r, q: q.update(permissions=True),
        lambda r, q: q["tables"].update(blocked_tracks=[]),
        lambda r, q: put(r["targets"]["page"], margin_top=0.25),
        lambda r, q: put(r["targets"]["regions"][2], x1=0.3),
        lambda r, q: put(r["targets"]["regions"][5], x1=0.2),
        lambda r, q: put(r["targets"]["regions"][5], semantic_role="shipper"),
        lambda r, q: put(r["targets"]["tables"]["freight"][0], used=True),
        lambda r, q: put(r["targets"]["tables"]["cargo"][0], x_start=0.09),
        lambda r, q: r["targets"]["region_order"].reverse(),
    ],
)
def test_no_complete_rehash_can_promote_a_disputed_field_or_wrong_permission(
    tmp_path, monkeypatch, transfer
):
    local, src, _ = _build(tmp_path, monkeypatch, final=True)
    pin = _tamper(local, src, transfer)
    with pytest.raises(ValueError, match=r"stale proof|overprivileged"):
        ca.run("build", 3, pin, True)
    assert not ca.directory(3, True).exists()


@pytest.mark.parametrize(
    "event",
    [
        "extra",
        "swap",
        "missing",
        "repeated",
        "partial",
        "cross",
        "offset_bool",
        "offset_skip",
        "offset_negative",
        "stale",
        "stale_owner",
        "local_to_base",
        "changed_role",
        "extra_rights",
        "fake_hold",
        "lost_trace",
        "attachment",
        "other_course",
        "edited_report",
        "wrong_parent",
        "unapproved_final",
        "stale_inventory",
    ],
)
def test_bad_provenance_never_becomes_an_authority(tmp_path, monkeypatch, event):
    local, src, _ = _build(tmp_path, monkeypatch)
    item = json.loads((local / "index.jsonl").read_bytes())

    def replace(name, content):
        (local / name).write_bytes(content)
        src["files"][name] = sha(content)

    link = item["target"]
    if event == "extra":
        replace(link["file"], (local / link["file"]).read_bytes() + b"\n")
    elif event == "swap":
        item["target"], item["trace"] = item["trace"], item["target"]
    elif event == "missing":
        (local / link["file"]).unlink()
    elif event == "partial":
        link["length"] -= 1
    elif event == "cross":
        link["file"] = "../preview-00003/manifest.jsonl"
    elif event == "offset_bool":
        link["offset"] = False
    elif event == "offset_skip":
        link["offset"] += 1
    elif event == "offset_negative":
        link["offset"] = -1
    elif event == "stale":
        link["sha256"] = "x" * 64
    elif event == "stale_owner":
        item["owner"] = "preview-00003"
    elif event == "local_to_base":
        item["scope"] = "base"
    elif event == "changed_role":
        item["role"] = "R"
    elif event == "extra_rights":
        item["field_supervision_approved"] = True
    elif event == "fake_hold":
        item.update(scope="held", owner=None, target=None, remaining=["fabricated"])
    elif event == "lost_trace":
        item["trace"] = None
    elif event == "attachment":
        replace("not-indexed.jsonl", b"{}\n")
    elif event == "other_course":
        item["annotation_lane"] = "known_form"
    elif event == "edited_report":
        replace("coverage.jsonl", b"{}\n")
    elif event == "wrong_parent":
        src["parents"]["preview-00003"] = "b" * 64
    elif event == "unapproved_final":
        src.update(final=True, use="conditional_cells_only")
    elif event == "stale_inventory":
        src["counts"]["all"]["erased_cells"] += 1
    replace("index.jsonl", encode(item) * (2 if event == "repeated" else 1))
    (local / "summary.json").write_bytes(encode(src))
    with pytest.raises(ValueError):
        ca.run("build", 3, sha(encode(src)), False)
    assert not ca.directory(3, False).exists()


@pytest.mark.parametrize("route", ["measurements", "joint", "withheld_by_scope"])
def test_parent_and_out_of_scope_records_keep_their_only_route(tmp_path, monkeypatch, route):
    _, r = _fake(monkeypatch)
    out = route == "withheld_by_scope"
    raw = encode(dict(sha256=KEY[0], page_index=KEY[1]))
    link = (
        None
        if out
        else dict(file=f"{route}/0000.jsonl", offset=0, length=len(raw), sha256=sha(raw))
    )
    r.update(route=route, target=link, training_approved=route == "joint")
    if out:
        r["source_decision"] = route
    i = pub._index(
        r,
        "held" if out else "base",
        None if out else "base-name",
        link,
        None,
        [route] if out else [],
    )
    ca._entry(r, i, "base-name", "local-name", not out)
    for field, value in [
        ("owner", "local-name"),
        ("scope", "local"),
        ("remaining", ["unproven"]),
        ("parent_route", "review"),
        ("parent_row_sha256", "x" * 64),
        ("training_approved", True),
        ("target", dict(offset=1)),
        ("page_index", False),
        ("trace", {}),
    ]:
        with pytest.raises(ValueError, match="Changed owner"):
            ca._entry(r, dict(i, **{field: value}), "base-name", "local-name", not out)


def test_one_complete_ordered_canonical_record_per_range(tmp_path):
    name = "proofs/0001.jsonl"
    first = encode(dict(sha256=KEY[0], page_index=KEY[1], unicode="船"))
    second = encode(dict(sha256=KEY[0], page_index=1))
    save("build", tmp_path / name, first + second)
    refs = [
        dict(file=name, offset=offset, length=len(raw), sha256=sha(raw))
        for raw, offset in [(first, 0), (second, len(first))]
    ]
    reader = ca._Slices(tmp_path, 1, {name: sha(first + second)})
    reader.read("proofs", KEY, refs[0])
    with pytest.raises(ValueError, match="trailing"):
        reader.finish()
    with pytest.raises(ValueError, match="overlapping"):
        reader.read("proofs", KEY, refs[0])
    reader.read("proofs", (KEY[0], 1), refs[1])
    reader.finish()
    with pytest.raises(ValueError, match="Unlisted"):
        reader.read("proofs", KEY, refs[0])
    reader = ca._Slices(tmp_path, 1, {name: sha(first + second)})
    with pytest.raises(ValueError, match="Substituted"):
        reader.read("proofs", (KEY[0], 1), refs[0])
    with pytest.raises(ValueError, match="Noncanonical"):
        ca._canonical(b'{"x":true,"x":false}\n')


def test_collateral_edges_link_unknown_secondary_grid_and_distinct_cargo(monkeypatch):
    obs, row = _fake(monkeypatch, collateral=True)
    inputs = obs.inputs
    k, m, o, _ = next(obs.rows())
    proof = {}
    pin = ca.anchor_roles.Index(inputs.s.plan, inputs.s.proposals)
    data, why = ca._review(inputs, None, pin, k, inputs.s.proposals[k], m, o, row, proof)
    assert not why
    assert proof["erased"] == ["R01", "R02", "R03", "R04"]
    assert proof["erased_tracks"] == ["cargo", "freight"]
    assert len(proof["physical"]) == 2 and all(
        not any(t["mask"].values()) for t in data["tables"]["cargo"]
    )
    assert data["regions"][4]["values"]["semantic_role"] == "shipper"
    # A misplaced centroid must be resolved by erasing its actual owner.
    m["allocation"]["after"]["polygon_center_outside"] = [120]
    with pytest.raises(ValueError, match="physical conflict"):
        ca._closure(inputs.s.proposals[k], m, o, None, proof, None, joint=False)


@pytest.mark.parametrize(
    "name",
    [
        "possible_copy",
        "competing_bill_values",
        "instance_fragment",
        "sparse_review_only",
        "unconfirmed_reasoning",
    ],
)
def test_unrelated_page_veto_survives_table_exceptions(monkeypatch, name):
    obs, row = _fake(monkeypatch, hold=name)
    k, m, o, _ = next(obs.rows())
    proof = {}
    data, pending = ca._review(
        obs.inputs, None, None, k, obs.inputs.s.proposals[k], m, o, row, proof
    )
    assert data is None and name in pending and "target_sha256" not in proof


def test_restricted_lane_or_exposure_never_enters_a_local_view(monkeypatch):
    obs, row = _fake(monkeypatch)
    k, m, o, _ = next(obs.rows())
    p = obs.inputs.s.proposals[k]
    proof = {}
    data, pending = ca._review(
        obs.inputs, None, None, k, dict(p, stratum="exposed"), m, o, row, proof
    )
    assert not proof and data is None and "exposed" in pending
    data, pending = ca._review(
        obs.inputs, None, None, k, p, m, dict(o, annotation_lane="sparse_review"), row, proof
    )
    assert not proof and data is None and "sparse_review_only" in pending


def _payload(role):
    return {
        "targets": {
            "conditioning": {"values": {"page_role": role}, "mask": {"page_role": role is not None}}
        }
    }


def _proof(role, veto):
    return dict(
        controls={"role": role},
        masked_role=veto,
        issues=["page_role_evidence"],
        erased_tracks=[],
        erased=["R01"] if veto else [],
    )


def test_dependency_veto_and_unknown_subtype_counts_are_distinct():
    stats = defaultdict(Counter)
    expected = Counter()
    row = dict(annotation_lane="development", role="R")
    for role, veto, unassigned in (
        ("continuation_rider", False, False),
        (None, False, True),
        (None, True, False),
        (None, True, True),
    ):
        proof = _proof(role, veto)
        if unassigned:
            proof.update(function=dict(function="continuation", resolved_role=None))
        ca._tally(stats, row, proof, [], _payload(role))
        expected.update(pub._counts(proof, []))
    assert expected["taken"] == 4 and expected["dependency_vetoed_page_role"] == 2
    assert expected["masked_page_role"] == 3
    assert set(stats) == {"all", "development", "R"}
    assert all(dict(v) == dict(expected) for v in stats.values())


def test_held_traces_never_count_as_issued_or_masked_roles():
    row = dict(annotation_lane="sparse_review", role="L")
    stats = defaultdict(Counter)
    why = ["sparse_review_only"]
    proof = _proof(None, True)
    ca._tally(stats, row, proof, why, None)
    expected = {"held/sparse_review_only": 1}
    assert dict(pub._counts(proof, why)) == expected
    assert all(dict(v) == expected for v in stats.values())
    for reasons, target in (([], None), (why, _payload(None))):
        with pytest.raises(ValueError, match="Held or missing target"):
            ca._tally(stats, row, proof, reasons, target)


@pytest.mark.parametrize("role,veto", [("cover_bl", True), (None, 0), (None, 1)])
def test_both_reporters_reject_inconsistent_dependency_flags(role, veto):
    proof = _proof(role, veto)
    row = dict(annotation_lane="development", role="F")
    with pytest.raises(ValueError, match="dependency veto"):
        pub._counts(proof, [])
    with pytest.raises(ValueError, match="dependency veto"):
        ca._tally(defaultdict(Counter), row, proof, [], _payload(role))


@pytest.mark.parametrize(
    "role,active", [(None, True), ("cover_bl", False), (None, 0), ("cover_bl", True)]
)
def test_role_counter_reads_the_delivered_mask_independently(role, active):
    target = _payload(role)
    target["targets"]["conditioning"]["mask"]["page_role"] = active
    row = dict(annotation_lane="development", role="F")
    with pytest.raises(ValueError, match="role mask"):
        ca._tally(defaultdict(Counter), row, _proof(None, False), [], target)
