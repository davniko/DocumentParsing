"""Synthetic held covers. Stub only the lower-level pixel/line isolation pass."""

import json
from copy import deepcopy

import pytest
from test_r38_local_targets import _records

from scripts.r38_refine import cardinality, local_isolation
from scripts.r38_refine import isolated_rects as rect
from scripts.r38_supervision.store import encode, sha


def _seal(m, o, row):
    for k, item in (("measurement", m), ("observation", o)):
        raw = encode(item)
        row[k] = dict(file=k, offset=0, sha256=sha(raw), length=len(raw))


@pytest.fixture
def sample(monkeypatch):
    p, m, o, row = _records(defect="compound")
    p["raster_sha256"] = "c" * 64
    r = p["regions"][-1]
    r.update(semantic_role="port_loading", clerk_line_ids=[121])
    p["diagnostics"]["nonblank_count"] += 1
    del p["proposal_sha256"]
    h = p["proposal_sha256"] = sha(encode(p))
    sem = m["semantic"]
    sem["refs"]["call_id"] = 2
    q = sem["regions"][-1]
    q["first"]["semantic_role"] = q["second"]["semantic_role"] = r["semantic_role"]
    for q in sem["regions"]:
        q.update(
            canonical_mask="proposed",
            first_same_role=[],
            second_same_role=[],
            status="matched_proposal",
        )
    o["screen"]["cardinality"] = cardinality.analyze(sem)
    sem["spans"].append(dict(sem["spans"][-1], native_idx=121))
    lines = [dict(native_idx=i, text="") for i in range(122)]
    atoms = o["local"]["owners"]["spans"] = []
    for j, a in enumerate(sem["spans"]):
        i = a["native_idx"]
        text = {120: "PORT OF LOADING", 121: "PRIVATE ENTRY"}.get(i, "SOURCE")
        y = i // 20 * 50 + (25 if i == 121 else 5)
        lines[i].update(text=text, box_deskewed=[50, y, 150, y + 10])
        a.update(start=0, end=len(text))
        atoms.append(
            dict(
                native_idx=i,
                region_id=a["first"]["region_id"],
                semantic_index=j,
                start=0,
                end=len(text),
                layout_supported=True,
                reasons=[],
                kind="entry" if i == 121 else "fixed",
            )
        )
    for item in (
        o,
        m,
        o["screen"],
        o["inventory"],
        o["absence"],
        sem["refs"],
        m["allocation"],
        o["local"]["columns"],
        o["local"]["controls"],
        o["font"],
        row["role_anchor"],
    ):
        item["proposal_sha256"] = h
    row.update(
        **{
            k: o["screen"][k]
            for k in (
                "sha256",
                "page_index",
                "isolation_group_id",
                "split_group_id",
                "annotation_lane",
            )
        },
        **dict.fromkeys(rect._FORBIDDEN, False),
        route="review",
        target=None,
        blocks=list(o["screen"]["blocks"]),
        source_decision="bill_measured",
        annotation_holds=[],
        split=p["split"],
        role="F",
        use="bill",
        logical_index=0,
        pdf_id=p["pdf_id"],
        native_record_sha256=p["native_ref"]["record_sha256"],
        raster_sha256=p["raster_sha256"],
        stage2_screen=list(o["screen"]["blocks"]),
        proposal_sha256=h,
        review_call_id=2,
        attribute_call_id=None,
        benchmark24_block=False,
        prior_reader_block=False,
    )
    _seal(m, o, row)

    def isolate(p, m, o, page, excluded):
        assert {f"R{i:02d}" for i in range(1, 7)} <= excluded
        return dict(
            proposal_sha256=h,
            training_approved=False,
            reuse_approved=False,
            blocked_regions=sorted(excluded),
            reasons={k: [] for k in excluded},
        )

    monkeypatch.setattr(local_isolation, "isolate", isolate)
    return p, m, o, row, None, dict(ocr_lines=lines)


def test_positive_requires_local_ownership_and_all_sides(sample):
    original = deepcopy(sample)
    result = rect.analyze(*sample)
    assert result == json.loads(encode(result)) == rect.analyze(*sample)
    assert sample == original
    assert b"PRIVATE ENTRY" not in encode(result) and b"PORT OF LOADING" not in encode(result)
    assert result["blocks"] == sample[3]["blocks"]
    assert result["cell_blockers"] == ["compound_table_anchor"]
    assert all(
        result[key] is False
        for key in (*rect._FORBIDDEN, "field_supervision_approved", "loss_mask", "reuse_approved")
    )
    assert "targets" not in result and "loss_weight" not in result
    assert result["parent_row_sha256"] == sha(encode(original[3]))
    assert result["isolation"]["blocked"] == [f"R{i:02d}" for i in range(1, 7)]
    (c,) = result["cells"]
    assert c["id"] == "R07" and c["region_index"] == 6
    assert c["box"] == [0.1, 0.6, 0.9, 0.7]
    assert c["native_ids"] == [120, 121] and len(c["atom_indices"]) == 2
    assert c["literal_title"] and c["fixed_and_entry"] and not c["historical_role"]
    assert c["edges"] == dict(left=["rules"], top=["opens"], right=["more"], bottom=["ends"])
    assert rect in rect.modules()


@pytest.mark.parametrize(
    "reason",
    [
        "artifact",
        "attribute_fragment",
        "attribute_extra",
        "missing",
        "unknown_compound",
        "detached_core",
        "peerless_fragment",
        "candidate",
        "repeat",
        "owner",
        "incoming",
        "overhang",
        "foreign",
        "unobserved_edge",
        "rejected_stage",
        "unresolved",
        "slot",
        "blocked",
        "physical",
        "scope",
        "exposed",
    ],
)
def test_no_review_shortcut(sample, reason, monkeypatch):
    p, m, o, row, _, page = sample
    q = m["semantic"]["regions"]
    local = o["local"]
    if reason == "artifact":
        q[3]["second"]["instance"] = "artifact"
    elif reason in ("attribute_fragment", "attribute_extra", "missing"):
        d = dict(
            regions=[dict(id="R07", basis=reason.removeprefix("attribute_"))],
            missing=reason == "missing",
        )
        monkeypatch.setattr(rect.attribute_targets, "decide", lambda *a: (d, set(), set()))
    elif reason == "unknown_compound":
        q[3]["second"]["semantic_role"] = None
    elif reason == "detached_core":
        q[4]["second"]["semantic_role"] = q[4]["first"]["semantic_role"] = "document_title"
        # A detached first role must fail the stricter source check.
        with pytest.raises(ValueError):
            o["screen"]["cardinality"] = cardinality.analyze(m["semantic"])
            rect.analyze(*sample)
        return
    elif reason == "peerless_fragment":
        q[3]["second"]["instance"] = "fragment"
        o["screen"]["blocks"] = ["instance_fragment", "multiple_table_anchors"]
        row.update(stage2_screen=o["screen"]["blocks"], blocks=list(o["screen"]["blocks"]))
    elif reason == "candidate":
        q[-1]["status"] = "candidate"
    elif reason == "repeat":
        q[-1]["second_same_role"] = ["R01"]
    elif reason == "owner":
        local["owners"]["spans"][-1]["layout_supported"] = False
    elif reason == "incoming":
        local["owners"]["captions"][-1]["incoming_disputes"] = [0]
    elif reason == "overhang":
        page["ocr_lines"][121]["box_deskewed"][0] = 39
    elif reason == "foreign":
        page["ocr_lines"][0]["box_deskewed"] = [100, 301, 110, 310]
    elif reason == "unobserved_edge":
        local["rules"]["regions"][-1]["edges"]["left"].update(
            coordinate_mask=False, coordinate_norm=None, weight=None, weight_mask=False
        )
    elif reason == "rejected_stage":
        row["blocks"].append("angle_disagreement")
    elif reason == "unresolved":
        q[-1]["second"]["instance"] = "unresolved"
    elif reason == "slot":
        q[-1]["canonical_mask"] = "unresolved"
    elif reason == "blocked":
        row["blocks"].append("polygon_center_outside")
    elif reason == "physical":
        original = local_isolation.isolate
        monkeypatch.setattr(
            local_isolation,
            "isolate",
            lambda p, m, o, page, ids: original(p, m, o, page, ids | {"R07"}),
        )
    elif reason == "scope":
        o["scope"]["page_role"] = None
    elif reason == "exposed":
        p["stratum"] = "exposed"
    o["screen"]["cardinality"] = cardinality.analyze(m["semantic"])
    _seal(m, o, row)
    assert rect.analyze(*sample) is None


@pytest.mark.parametrize(
    "key",
    [
        *rect._FORBIDDEN,
        "route",
        "stage2_screen",
        "proposal_sha256",
        "review_call_id",
        "annotation_lane",
        "split",
        "role",
        "use",
        "source_decision",
        "attribute_call_id",
    ],
)
def test_rejects_unbound_or_privileged_input(sample, key):
    sample[3][key] = True
    with pytest.raises(ValueError):
        rect.analyze(*sample)


@pytest.mark.parametrize(
    "problem", ["owner", "missing_suffix", "historical", "stale_measurement", "stale_observation"]
)
def test_interval_and_receipt_integrity(sample, problem):
    _, _, o, row, _, _ = sample
    if problem == "owner":
        o["local"]["owners"]["spans"][-1]["region_id"] = "R04"
    elif problem == "missing_suffix":
        o["local"]["owners"]["spans"][-1]["end"] -= 1
    elif problem == "historical":
        row["role_anchor"]["regions"][-1].update(supported_role="port_loading", candidate=False)
    elif problem == "stale_measurement":
        row["measurement"]["length"] += 1
    else:
        row["observation"]["sha256"] = "unsafe"
    with pytest.raises(ValueError):
        rect.analyze(*sample)


def test_linked_fragment_retires_its_peer_and_quarantines_all_tables(sample):
    p, m, o, row, _, _ = sample
    q = m["semantic"]["regions"]
    q[3]["second"].update(instance="fragment", peer="R07")
    o["screen"]["blocks"] = ["instance_fragment", "multiple_table_anchors"]
    row.update(stage2_screen=o["screen"]["blocks"], blocks=list(o["screen"]["blocks"]))
    o["screen"]["cardinality"] = cardinality.analyze(m["semantic"])
    _seal(m, o, row)
    assert rect.analyze(*sample) is None
    q[3]["second"].update(peer="R03")
    o["screen"]["cardinality"] = cardinality.analyze(m["semantic"])
    _seal(m, o, row)
    assert rect.analyze(*sample)["cells"][0]["id"] == p["regions"][-1]["id"]


def test_absent_core_and_multiple_compounds_have_different_scopes(sample):
    p, m, o, *_ = sample
    card = o["screen"]["cardinality"]
    sem = m["semantic"]
    claims = rect.cell_scope._claims(sem, None)
    cells = rect.cell_scope.analyze(p, m, o, None)
    assert rect._seeds(claims, card, cells, sem, None, {}) == {f"R{i:02d}" for i in range(1, 7)}
    for q in claims["R05"]:
        q["semantic_role"] = "document_title"
    assert rect._seeds(claims, card, cells, sem, None, {}) is None


def test_historical_and_ordinary_citation_are_distinct(sample):
    p, m, o, row, _, _ = sample
    row["role_anchor"]["regions"][-1].update(
        candidate=True,
        proof=dict(native_idx=121, caption_idx=120),
        reasons=[],
        supported_role="port_loading",
    )
    cell = rect.analyze(*sample)["cells"][0]
    assert cell["historical_role"] and cell["literal_title"]
    d = dict(regions=[dict(id="R07", basis="compound", line_ids=[0, 121])], missing=[])
    cells = rect.cell_scope.analyze(p, m, o, d)
    seeds = rect._seeds(
        rect.cell_scope._claims(m["semantic"], None),
        o["screen"]["cardinality"],
        cells,
        m["semantic"],
        d,
        {0: "R01", 121: "R07"},
    )
    assert seeds == {f"R{i:02d}" for i in range(1, 8)}


def test_alternate_pointer_does_not_invent_an_unmeasured_edge(sample):
    o = sample[2]
    o["local"]["rules"]["regions"][-1]["edges"]["left"]["coordinate_mask"] = False
    with pytest.raises(ValueError, match="Unobserved"):
        rect._edges(o, 6, "R07", None)
    alt = dict(changes=[dict(region_id="R07", side="left")])
    assert rect._edges(o, 6, "R07", alt)["left"] == ["alternate/changes/0"]
