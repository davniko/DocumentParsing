"""Private, synthetic component-only conditioning and receipt checks."""

import json
from copy import deepcopy
from types import SimpleNamespace as NS
from typing import get_args

import pytest

pytest.importorskip("cv2")
from scripts.r38_refine import cardinality, masks, rejected_cells
from scripts.r38_refine import component_context as c
from scripts.r38_supervision.store import PARENT, encode, sha

_REQUIRED = (
    "shipper",
    "consignee",
    "document_title",
    "bl_number",
    "port_loading",
    "port_discharge",
    "vessel_voyage",
)
_KEY = ("a" * 64, 0)
_ROLE = "cover_bl"
_FIELDS = (*masks.XY, "semantic_role", "region_kind")


def blank(schema):
    return masks.token(dict.fromkeys(schema), schema)


@pytest.fixture
def face(monkeypatch):
    """Seven anchors, one independent non-anchor and a disputed cargo canvas.

    Local types and the learning-view rectangles use a different order than
    the proposal. Cargo is a redundant citation, never a source of context.
    """
    ids = dict(
        sha256=_KEY[0],
        page_index=0,
        logical_index=0,
        pdf_id="pdf",
        split="train",
        annotation_lane="development",
        split_group_id="s",
        isolation_group_id="i",
        proposal_sha256="b" * 64,
        prior_reader_block=False,
        benchmark24_block=False,
    )
    row = dict(
        **ids,
        annotation_holds=[],
        attribute_call_id=88,
        alternate_sha256=None,
        role="F",
        native_record_sha256="c" * 64,
    )
    doc = dict(
        owner=list(_KEY),
        n_pages=2,
        n_occurrences=2,
        n_primary=2,
        sequence_observed=True,
        n_reader_failed=0,
        n_proposals=2,
        pages=[
            dict(
                source_sha256=_KEY[0],
                source_page_index=i,
                page_index=i,
                artwork="primary",
                proposal_sha256=ids["proposal_sha256"],
            )
            for i in (0, 1)
        ],
        **{k: ids[k] for k in ("split", "split_group_id", "isolation_group_id", "pdf_id")},
    )
    p = dict(
        role="F",
        page_role=_ROLE,
        page_index=0,
        n_pages=2,
        transport="ocean",
        use="bill",
        stratum="extension",
        reader_errors=[],
        training_approved=False,
        native_ref=dict(ids),
        split_binding=dict(owner=list(_KEY)),
        proposal_sha256=ids["proposal_sha256"],
        regions=[],
        diagnostics=dict(conflicting_native_ids=[]),
        reader_evidence={
            k: dict(line_ids=[8, i], observation="visible")
            for k, i in (("page_role", 2), ("transport", 6))
        },
        masks=dict(controls=dict(page_role="proposed", transport="proposed")),
    )
    sem = dict(
        page_role=dict(
            first=_ROLE, second=_ROLE, status="matched_proposal", canonical_mask="proposed"
        ),
        regions=[],
        spans=[],
    )
    m = dict(
        semantic=sem,
        targeted=None,
        variation=dict(evidence=[]),
        typography=dict(lines=[]),
        allocation=dict(allocation_px={}),
    )
    o = dict(
        **ids,
        alternate=None,
        packet=dict(
            owner=list(_KEY), role="F", bill=dict(packet_role="cited_face", packet_identity="cover")
        ),
        scope=dict(page_role=_ROLE, warnings=[], blocks=[]),
        local=dict(controls=dict(controls=dict(page_role=_ROLE), blocks=[]), owners=dict(spans=[])),
    )
    d = dict(
        missing=[],
        regions=[],
        has_freight_table=None,
        tables={k: dict(groups=None, present=None) for k in masks.TABLES},
    )
    review = dict(binding=dict(ids), call_id=88, decisions=d, errors=[], training_approved=False)
    names = (*_REQUIRED, "legal_prose", "cargo_canvas")
    kinds = (
        "party_box",
        "party_box",
        "brand_header",
        "ref_box",
        "route_box",
        "route_box",
        "route_box",
        "legal_clause",
        "cargo_canvas",
    )
    positions, boxes = {}, {}
    for i, (role, kind) in enumerate(zip(names, kinds, strict=True)):
        rid = f"R{i + 1:02d}"
        fields = dict(semantic_role=role, region_kind=kind)
        p["regions"].append(dict(id=rid, **fields))
        sem["regions"].append(
            dict(
                region_id=rid,
                first=dict(fields),
                second=dict(fields, instance="primary", peer=None),
                fields=dict.fromkeys(fields, "matched_proposal"),
            )
        )
        owner = dict(region_id=rid)
        sem["spans"].append(
            dict(
                native_idx=i,
                first=dict(owner),
                second=dict(owner),
                ownership_status="matched_proposal",
                placement_status="matched_proposal",
                reasons=[],
            )
        )
        o["local"]["owners"]["spans"].append(
            dict(
                native_idx=i,
                region_id=rid,
                kind="fixed" if i == 2 else "entry",
                layout_supported=True,
                reasons=[],
            )
        )
        d["regions"].append(dict(id=rid, basis="compound" if i == 8 else "mixed"))
        boxes[rid] = [0.1, i / 10, 0.9, i / 10 + 0.08]
        if i != 8:
            positions[rid] = fields | dict(zip(masks.XY, boxes[rid], strict=True))
    o["screen"] = dict(cardinality=cardinality.analyze(sem), boxes=boxes)
    data = dict(
        region_order=list(reversed(boxes)),
        regions=[blank(masks.REGION) for _ in range(masks.REGION_COUNT)],
        conditioning=blank(masks.CONDITION),
        page=blank(masks.PAGE),
        tables={n: [blank(masks.COLUMN) for _ in range(masks.TRACK_COUNT)] for n in masks.TABLES},
    )
    for i, k in enumerate(data["region_order"]):
        if k in positions:
            data["regions"][i] = masks.token(
                dict.fromkeys(masks.REGION)
                | {h: positions[k][h] for h in ("semantic_role", "region_kind")},
                masks.REGION,
            )
    masks.validate(data)
    proof = dict(
        cells=dict(
            page_objections=["compound_table_anchor"],
            independent_primaries=sorted(positions),
            blocked_regions=["R09"],
        ),
        erased=["R09"],
        alternate_sha256=None,
        masked_role=True,
    )
    frame = NS(
        moved=set(), eligible=set(positions), centers=dict.fromkeys(positions, True), boxes=boxes
    )
    s = NS(
        proposals={_KEY: p},
        docs={"pdf": doc},
        attributes={_KEY: review},
        ev=NS(corpus=NS(page=lambda key: {"key": key})),
    )
    monkeypatch.setattr(
        c.controls,
        "_raw_hash",
        lambda page: "c" * 64 if page["key"] == _KEY else pytest.fail("Unknown page"),
    )
    monkeypatch.setattr(c.first_sheet, "_complete", lambda key, n: key == _KEY and n == 2)
    monkeypatch.setattr(c.allocation_support, "prepare", lambda *args: frame)
    # Keep the fake producer seal independent of the working checkout. File,
    # record, parent and publication hashes below are real.
    monkeypatch.setattr(c, "code", lambda *modules: {"source": "7" * 64})
    item = dict(scope="local", trace=dict(sha256="d" * 64))
    obs = NS(inputs=NS(s=s))
    return NS(
        s=s,
        p=p,
        m=m,
        o=o,
        d=d,
        review=review,
        row=row,
        doc=doc,
        data=data,
        positions=positions,
        proof=proof,
        frame=frame,
        sem=sem,
        ids=ids,
        obs=obs,
        item=item,
    )


def decide(x):
    return c._witness(x.s, x.row, x.m, x.o, x.proof, x.data, x.positions)


def test_seven_anchors_only_live_cells_and_no_cargo(face):
    x = face
    before = deepcopy((x.p, x.m, x.o, x.proof, x.data, x.positions))
    result = decide(x)
    assert result == dict(
        region_ids=sorted(x.positions),
        anchors=dict(zip(_REQUIRED, list(x.positions)[:7], strict=True)),
        citations=dict(page_role=[2], transport=[6]),
    )
    assert before == (x.p, x.m, x.o, x.proof, x.data, x.positions)
    assert not any(x.data["conditioning"]["mask"].values())
    assert not x.positions.keys() & set(x.proof["erased"])


def test_vessel_alternate_and_supported_route_citation(face):
    x = face
    x.row["annotation_lane"] = x.o["annotation_lane"] = "known_form"
    x.o["scope"]["warnings"] = ["lane_known_form"]
    x.p["reader_evidence"]["transport"]["line_ids"] = [4, 5, 8]
    r = x.sem["regions"][6]
    for d in (
        r["first"],
        r["second"],
        x.p["regions"][6],
        x.positions["R07"],
        x.data["regions"][2]["values"],
    ):
        d["semantic_role"] = "vessel_only"
    r = decide(x)
    assert r["anchors"]["vessel_only"] == "R07"
    assert r["citations"]["transport"] == [4, 5]


@pytest.mark.parametrize("i", range(7))
def test_any_missing_anchor_refuses(face, i):
    face.positions.pop(f"R{i + 1:02d}")
    assert decide(face) is None


@pytest.mark.parametrize(
    "change", ["claim", "erased_duplicate", "second_vessel", "no_second", "incoming_peer"]
)
def test_claims_include_removed_peers(face, change):
    sem = face.sem
    last = sem["regions"][-1]
    if change == "claim":
        last["second"]["semantic_role"] = "document_title"
    elif change in ("erased_duplicate", "second_vessel"):
        last["second"]["semantic_role"] = last["first"]["semantic_role"] = (
            "bl_number" if change == "erased_duplicate" else "vessel_only"
        )
    elif change == "no_second":
        last["second"] = None
    else:
        last["second"].update(instance="distinct", peer="R08", semantic_role="legal_prose")
    assert c._anchors(sem, face.positions) is None


@pytest.mark.parametrize("name", ["withhold_page_role", "page_role_conflict"])
def test_prior_page_dissent_is_independent_of_new_agreement(face, name):
    x = face
    h = dict(
        proposal_sha256=x.p["proposal_sha256"],
        attempts=[{}],
        blocked_regions=[],
        blocked_tracks=[],
        withheld_fields={},
        page_role_conflict=False,
        withhold_page_role=False,
        training_approved=False,
    )
    h[name] = True
    x.o["cell_history"] = h
    assert decide(x) is None
    h["proposal_sha256"] = "e" * 64
    with pytest.raises(ValueError):
        decide(x)


@pytest.mark.parametrize("role", ["hybrid_rider", "continuation_rider", "cover_bl", None])
def test_prior_page_claim_applies_even_without_usable_cell_ids(face, role):
    x = face
    observation = dict(page_role=role, regions=[], splits=[])
    record = dict(call_id=2, response_sha256="e" * 64)
    history = rejected_cells._inspect(x.p, x.m, {}, [(record, observation)])
    x.o["cell_history"] = dict(
        history, proposal_sha256=x.p["proposal_sha256"], training_approved=False
    )
    dissent = role in ("hybrid_rider", "continuation_rider")
    assert history["page_role_conflict"] is history["withhold_page_role"] is dissent
    assert (decide(x) is None) is dissent


def test_previously_disputed_peer_cannot_return_as_primary(face):
    # R08 and R10 stand for R20 and R23 in the longer cover. Earlier they
    # were distinct. The latest reading calls the pair a repeat, switching
    # the primary. It is the changed relation, not the switch, that matters.
    x = face
    x.p["regions"].append(dict(x.p["regions"][7], id="R10"))
    x.d["regions"].append(dict(id="R10", basis="mixed"))
    secondary = deepcopy(x.sem["regions"][7])
    secondary["region_id"] = "R10"
    secondary["second"].update(instance="repeat", peer="R08")
    x.sem["regions"].append(secondary)
    x.o["screen"]["cardinality"] = cardinality.analyze(x.sem)
    x.o["screen"]["boxes"]["R10"] = [0.1, 0.9, 0.9, 0.98]
    x.data["region_order"].append("R10")
    fields = {k: [] for k in get_args(rejected_cells.adjudicate.Kind)}
    legal = dict(x.p["regions"][7], orientation=None, **fields)
    record = dict(call_id=2, response_sha256="e" * 64)
    prior = dict(
        page_role=_ROLE,
        splits=[],
        regions=[
            dict(legal, instance="distinct", peer="R10"),
            dict(legal, id="R10", instance="primary", peer=None),
        ],
    )
    history = rejected_cells._inspect(x.p, x.m, {}, [(record, prior)])
    assert history["objections"] == [dict(call_id=2, id="R08", peer="R10", reason="peer")]
    x.o["cell_history"] = dict(
        history, proposal_sha256=x.p["proposal_sha256"], training_approved=False
    )
    x.proof["cells"] = c.component_scope.isolate(
        x.p,
        x.m,
        x.o,
        dict(
            reasons={"R09": ["compound"]},
            blockers=["compound_table_anchor"],
            blocked_regions=["R09"],
            unknown_slots=[],
        ),
    )
    x.proof["erased"] = x.proof["cells"]["blocked_regions"]
    assert x.proof["erased"] == ["R08", "R09", "R10"]
    x.data["regions"][1] = blank(masks.REGION)
    masks.validate(x.data)
    # Even a detached six-field position cannot restore the disputed cell.
    assert "R08" in x.positions
    assert decide(x)["region_ids"] == sorted(x.positions)[:7]


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "unknown",
        "fragment",
        "extra",
        "not_compound",
        "overflow",
        "no_review",
        "unmasked",
        "erased_claim",
        "rejected_anchor",
    ],
)
def test_review_controls(face, bad):
    x = face
    if bad == "missing":
        x.d["missing"] = [dict(line_ids=[0])]
    elif bad == "unknown":
        x.d["missing"] = None
    elif bad in ("extra", "fragment", "not_compound"):
        x.d["regions"][-1]["basis"] = "mixed" if bad == "not_compound" else bad
    elif bad == "overflow":
        x.d["tables"]["cargo"]["groups"] = [[1]] * 8
    elif bad == "no_review":
        x.s.attributes.clear()
    elif bad == "unmasked":
        x.proof["masked_role"] = False
    elif bad == "erased_claim":
        x.d["regions"][1]["basis"] = "compound"
    elif bad == "rejected_anchor":
        x.o["attribute_history"] = dict(
            proposal_sha256=x.p["proposal_sha256"],
            training_approved=False,
            attempts=[dict(blocked_regions=["R03"])],
            blocked_regions=["R03"],
            blocked_tracks=[],
        )
    assert decide(x) is None


@pytest.mark.parametrize("index", [2, 6])
@pytest.mark.parametrize(
    "issue",
    [
        "blank",
        "not_proposed",
        "pdf",
        "ocr",
        "placement",
        "ownership",
        "ambiguous",
        "missing",
        "other_cell",
        "fine",
        "unobserved",
        "bad_part",
        "no_input",
        "stale_owner",
        "conflicted",
        "only_erased",
    ],
)
def test_whole_native_citations(face, index, issue):
    x = face
    name = "page_role" if index == 2 else "transport"
    owners = x.o["local"]["owners"]["spans"]
    atom = owners[index]
    claim = x.p["reader_evidence"][name]
    event = x.sem["spans"][index]
    if issue == "blank":
        claim["observation"] = "  "
    elif issue == "not_proposed":
        x.p["masks"]["controls"][name] = "unresolved"
    elif issue == "pdf":
        x.m["typography"]["lines"].append(dict(native_idx=index, pdf_status="text_disagrees"))
    elif issue == "ocr":
        x.m["variation"]["evidence"].append(
            dict(native_idx=index, peer_group_counts=["ocr_disagreement"])
        )
    elif issue == "placement":
        event["placement_status"] = "disputed"
    elif issue == "ownership":
        event["ownership_status"] = "disputed"
    elif issue == "ambiguous":
        atom["reasons"] = ["other"]
    elif issue == "missing":
        owners.pop(index)
    elif issue == "other_cell":
        atom["region_id"] = "R01"
    elif issue == "fine":
        atom["kind"] = "issuer"
    elif issue == "unobserved":
        atom["layout_supported"] = False
    elif issue == "bad_part":
        owners.append(dict(atom, kind="unresolved"))
    elif issue == "no_input":
        claim["line_ids"] = []
    elif issue == "stale_owner":
        event["reasons"] = ["different_boundaries"]
    elif issue == "conflicted":
        x.p["diagnostics"]["conflicting_native_ids"] = [index]
    elif issue == "only_erased":
        claim["line_ids"] = [8]
    assert decide(x) is None


@pytest.mark.parametrize(
    ("which", "field", "value"),
    [
        ("row", "annotation_lane", "sparse_review"),
        ("row", "annotation_holds", ["split"]),
        ("row", "alternate_sha256", "x"),
        ("row", "role", "R"),
        ("row", "role", "L"),
        ("row", "page_index", 1),
        ("row", "logical_index", 1),
        ("row", "split", "val"),
        ("p", "page_index", 1),
        ("p", "stratum", "exposed"),
        ("p", "reader_errors", ["parse"]),
        ("p", "transport", "air"),
        ("p", "use", "local"),
        ("p", "page_role", "hybrid_rider"),
        ("p", "n_pages", 1),
        ("p", "role", "R"),
        ("o", "alternate", {"changes": [1]}),
        ("m", "targeted", {"spans": [1]}),
        ("proof", "maritime", {}),
        ("proof", "function", {"function": "numbered_first"}),
        ("proof", "alternate_sha256", "x"),
        ("doc", "sequence_observed", False),
        ("doc", "n_reader_failed", 1),
        ("doc", "n_proposals", 1),
        ("scope", "page_role", "other"),
        ("scope", "blocks", ["mis_staged_page"]),
        ("scope", "warnings", ["packet_repeated_raster"]),
        ("controls", "blocks", ["page_role_evidence"]),
        ("packet", "role", "L"),
        ("packet", "owner", ["x", 0]),
        ("bill", "packet_identity", "conflict"),
        ("bill", "packet_role", "unresolved"),
        ("claimed", "second", "hybrid_rider"),
        ("claimed", "first", "other"),
        ("claimed", "canonical_mask", "unknown"),
        ("claimed", "status", "disputed"),
        ("cells", "localized_objections", ["instance_fragment"]),
    ],
)
def test_no_scope_inference(face, which, field, value):
    x = face
    options = dict(
        vars(x),
        scope=x.o["scope"],
        controls=x.o["local"]["controls"],
        packet=x.o["packet"],
        bill=x.o["packet"]["bill"],
        claimed=x.sem["page_role"],
        cells=x.proof["cells"],
    )
    options[which][field] = value
    assert not c._scope(x.row, x.p, x.m, x.o, x.proof) or decide(x) is None


@pytest.mark.parametrize(
    "event",
    [
        "address",
        "family",
        "page_count",
        "proposal",
        "gap",
        "call",
        "native",
        "canonical",
        "geometric",
        "frame_moved",
        "frame_center",
        "frame_eligible",
        "primary",
        "lost_support",
        "reopened_condition",
        "reopened_track",
        "second_kind",
        "role",
        "location",
    ],
)
def test_detached_or_corrupt_evidence_fails_closed(face, event):
    x = face
    if event == "address":
        x.doc["owner"] = [_KEY[0], 1]
    elif event == "family":
        x.doc["isolation_group_id"] = "changed"
    elif event == "page_count":
        x.doc["n_occurrences"] = 1
    elif event == "proposal":
        x.doc["pages"][0]["proposal_sha256"] = "f" * 64
    elif event == "gap":
        x.doc["pages"][1]["source_page_index"] = 2
    elif event == "call":
        x.row["attribute_call_id"] += 1
    elif event == "native":
        x.row["native_record_sha256"] = "0" * 64
    elif event == "canonical":
        x.sem["regions"][1]["fields"]["semantic_role"] = "candidate"
    elif event == "geometric":
        x.frame.boxes["R01"][0] += 0.01
    elif event == "frame_moved":
        x.frame.moved.add("R01")
    elif event == "frame_center":
        x.frame.centers.pop("R07")
    elif event == "frame_eligible":
        x.frame.eligible.remove("R04")
    elif event == "primary":
        x.sem["regions"][7]["second"]["instance"] = "distinct"
        x.o["screen"]["cardinality"] = cardinality.analyze(x.sem)
    elif event == "lost_support":
        x.proof["cells"]["blocked_regions"].append("R03")
    elif event == "reopened_condition":
        x.data["conditioning"]["mask"]["form_style"] = True
    elif event == "reopened_track":
        x.data["tables"]["cargo"][0]["mask"]["used"] = True
    elif event == "second_kind":
        x.sem["regions"][0]["second"]["region_kind"] = "execution_box"
    elif event == "role":
        x.positions["R07"]["semantic_role"] = "vessel_only"
    elif event == "location":
        x.positions["R02"]["y2"] += 0.1
    else:
        raise AssertionError(event)
    with pytest.raises(ValueError):
        decide(x)


def _records(tmp_path, x, *, alter=None):
    """Make an authenticated ML field shard in temporary storage."""
    root = tmp_path / "ml-release-00001"
    (root / "fields").mkdir(parents=True)
    data = deepcopy(x.data)
    for rid, v in x.positions.items():
        i = data["region_order"].index(rid)
        data["regions"][i] = masks.token(dict.fromkeys(masks.REGION) | v, masks.REGION)
    trace = "e" * 64
    p = dict(
        **x.ids,
        targets=data,
        view="conditional_fields",
        protocol=c.ml_postflight._PROTOCOL["ml"],
        training_approved=False,
        field_supervision_approved=True,
        loss_weight=1,
        missing_state="[UNLABELED]",
        transfer_approved=False,
        unmasked_training_approved=False,
        clerk_approved=False,
        text_reuse_approved=False,
        packet_inheritance_approved=False,
        inventory_approved=False,
        scope_sha256=trace,
        joint_conditioning_approved=False,
        bounds={},
        drawn={},
        border_present={k: dict.fromkeys(masks.SIDES) for k in data["region_order"]},
        divider_present={
            k: [dict.fromkeys(masks.DIVIDERS) for _ in range(masks.TRACK_COUNT)]
            for k in masks.TABLES
        },
    )
    ref = dict(**x.ids, scope="local", trace=dict(sha256=trace))
    if alter:
        alter(p, ref)
    raw = encode(p)
    ref["target"] = dict(file="fields/0000.jsonl", offset=0, length=len(raw), sha256=sha(raw))
    index = encode(ref)
    files = {"index.jsonl": sha(index), "fields/0000.jsonl": sha(raw)}
    meta = dict(files=files, counts=dict(all=dict(pages=1)), code=c.code(*c.ml_release.modules()))
    for name, value in (
        ("fields/0000.jsonl", raw),
        ("index.jsonl", index),
        ("summary.json", encode(meta)),
    ):
        (root / name).write_bytes(value)
    return root, meta, sha(raw)


@pytest.mark.parametrize("field", _FIELDS)
def test_one_missing_anchor_head_blocks_context(face, tmp_path, field):
    def omit(payload, ref):
        data = payload["targets"]
        slot = data["regions"][data["region_order"].index("R01")]
        slot["values"][field] = None
        slot["mask"][field] = False

    root, meta, _ = _records(tmp_path, face, alter=omit)
    picked = c._records(root, meta)
    assert "R01" not in picked[_KEY][2]
    face.positions = picked[_KEY][2]
    assert decide(face) is None


@pytest.mark.parametrize(
    "event", ["base", "secondary", "existing", "none", "review", "offset", "changed", "lost"]
)
def test_serialized_source_restrictions(face, tmp_path, event):
    def tamper(payload, ref):
        if event == "base":
            ref["scope"] = "base"
        elif event == "secondary":
            ref["logical_index"] = 1
        elif event == "existing":
            ctrl = payload["targets"]["conditioning"]
            ctrl["values"]["has_freight_table"] = False
            ctrl["mask"]["has_freight_table"] = True
        elif event == "none":
            payload["targets"]["regions"] = [blank(masks.REGION) for _ in range(masks.REGION_COUNT)]
        elif event == "review":
            payload["field_supervision_approved"] = False

    root, meta, _ = _records(tmp_path, face, alter=tamper)
    if event in {"base", "secondary", "existing", "none"}:
        assert c._records(root, meta) == {}
        return
    if event == "offset":
        item = json.loads((root / "index.jsonl").read_bytes())
        item["target"]["offset"] = 1
        raw = encode(item)
        (root / "index.jsonl").write_bytes(raw)
        meta["files"]["index.jsonl"] = sha(raw)
    if event == "changed":
        (root / "fields/0000.jsonl").write_bytes(b"{}\n")
    if event == "lost":
        meta["counts"]["all"]["pages"] = 2
    with pytest.raises(ValueError):
        c._records(root, meta)


def candidate(x):
    return {_KEY: (dict(x.ids), "f" * 64, dict(x.positions))}


def pages(x):
    return [(x.row, x.item, x.m, x.o, x.proof, x.data)]


def test_collect_no_foreign_candidates_or_lost_sources(face):
    x = face
    with pytest.raises(ValueError, match="Missing source"):
        c._collect(candidate(x), x.obs, [])
    for field in x.ids:
        stale = candidate(x)
        stale[_KEY][0][field] = "changed"
        with pytest.raises(ValueError, match="Detached context"):
            c._collect(stale, x.obs, pages(x))
    x.item["scope"] = "base"
    with pytest.raises(ValueError, match="Detached context"):
        c._collect(candidate(x), x.obs, pages(x))


def test_publish_verify_and_reject_stale_receipt(face, tmp_path, monkeypatch):
    x = face
    monkeypatch.setattr(c, "ROOT", tmp_path)
    for module, name in (
        (c.ml_postflight, "ml-postflight"),
        (c.ml_release, "ml-release"),
        (c.conditional_questions.audit, "local-certificate"),
    ):
        monkeypatch.setattr(
            module, "directory", lambda n, final, key=name: tmp_path / f"{key}-{n:05d}"
        )
    ml, _, target = _records(tmp_path, x)
    cert = c.conditional_questions.audit.directory(1, True)
    cert.mkdir()
    (cert / "summary.json").write_bytes(encode({}))
    meta = {ml.name: sha((ml / "summary.json").read_bytes()), cert.name: sha(encode({}))}
    post = c.ml_postflight.directory(1, True)
    post.mkdir()
    raw = encode(dict(selection_sha256=PARENT, parents=meta))
    (post / "summary.json").write_bytes(raw)
    digest = sha(raw)

    def verify(mode, n, pin, final):
        assert (mode, n, pin, final) == ("verify", 1, meta[ml.name], True)
        return digest

    def opened(n, pin, final):
        assert (n, pin, final) == (1, meta[cert.name], True)
        return None, x.obs, None, None, None, None

    monkeypatch.setattr(c.ml_postflight, "run", verify)
    monkeypatch.setattr(c.conditional_questions, "_open", opened)
    monkeypatch.setattr(c.conditional_questions, "_pages", lambda *a: pages(x))
    pin = c.run("build", 1, digest)
    assert pin == c.run("verify", 1, digest)
    directory = tmp_path / "component-context-00001"
    index = directory / "index.jsonl"
    row = json.loads(index.read_bytes())
    assert row == dict(
        **x.ids,
        target_sha256=target,
        local_proof_sha256=x.item["trace"]["sha256"],
        source_role="cover_bl",
        source_role_mask=True,
        component_context_approved=True,
        training_approved=False,
        joint_conditioning_approved=False,
        inventory_approved=False,
        packet_inheritance_approved=False,
        transfer_approved=False,
        text_reuse_approved=False,
        clerk_approved=False,
        **decide(x),
    )
    summary = json.loads((directory / "summary.json").read_bytes())
    assert summary["counts"] == dict(covers=1, regions=8, lanes={"development": 1}, groups=1)
    assert not summary["training_approved"] and summary["use"] == "listed_primary_regions_only"
    assert summary["parents"] == dict(meta, **{post.name: digest})
    with pytest.raises(ValueError):
        c.run("verify", 1, "0" * 64)
    with monkeypatch.context() as patch:
        patch.setattr(c, "code", lambda *modules: {"source": "8" * 64})
        with pytest.raises(ValueError, match="Stale learning producer"):
            c.run("verify", 1, digest)
    index.write_bytes(encode(dict(row, inventory_approved=True)))
    with pytest.raises(ValueError):
        c.run("verify", 1, digest)
