"""Direct checks of the scoped recovery and its independent certificate replay."""

from types import SimpleNamespace

import pytest
from test_r38_isolated_rects import sample as sample

from scripts.r38_refine import cardinality, cell_scope, defect_scope, local_targets, masks
from scripts.r38_refine import local_certificate_audit as ca
from scripts.r38_refine import local_decision as ld
from scripts.r38_supervision.store import encode, sha


def _sample(sample, monkeypatch, defect="fragment"):
    p, m, o, r, _, page = sample
    sem = m["semantic"]
    r["warnings"] = []
    sem["page_role"] = dict(first="cover_bl", second="cover_bl", status="matched_proposal")
    sem["regions"][3]["second"].update(
        instance=defect, peer="R03" if defect == "fragment" else None
    )
    for a in sem["spans"]:
        a["ownership_status"] = "matched_proposal"
    m["typography"] = dict(lines=[])
    m["variation"] = dict(evidence=[])
    p["diagnostics"]["conflicting_native_ids"] = []
    for q in p["regions"]:
        q["edge_details"] = {side: {} for side in masks.SIDES}
    del p["proposal_sha256"]
    h = p["proposal_sha256"] = sha(encode(p))
    for obj in (
        r,
        m,
        o,
        o["screen"],
        o["inventory"],
        o["absence"],
        sem["refs"],
        m["allocation"],
        o["local"]["columns"],
        o["local"]["controls"],
        o["font"],
        r["role_anchor"],
    ):
        obj["proposal_sha256"] = h
    o["screen"]["cardinality"] = cardinality.analyze(sem)
    r["blocks"] = r["stage2_screen"] = o["screen"]["blocks"] = [
        "instance_" + defect,
        "multiple_table_anchors",
    ]
    cells = cell_scope.analyze(p, m, o, None)
    proof = ld.local_isolation.isolate

    def rule(*args):
        return dict(proof(*args), proposal_sha256=h)

    monkeypatch.setattr(ld.local_isolation, "isolate", rule)
    inputs = SimpleNamespace(
        packets={p["pdf_id"]: {}},
        s=SimpleNamespace(ev=SimpleNamespace(corpus=SimpleNamespace(page=lambda k: page))),
    )
    index = SimpleNamespace(analyze=lambda *args: r["role_anchor"])
    issues = set(r["blocks"]) | set(cells["blockers"])
    return inputs, index, None, p, m, o, r, None, None, cells, issues, issues


@pytest.mark.parametrize("defect", ["fragment", "artifact"])
def test_scoped_exact_positive_and_independent_replay(sample, monkeypatch, defect):
    args = _sample(sample, monkeypatch, defect)
    before = encode(sample)
    data, proof = ld._separate(*args)
    assert encode((data, proof)) == encode(ca._check_separate(*args))
    assert before == encode(sample)
    assert proof["issues"] == sorted(args[-1])
    assert proof["retired"] == []
    assert proof["cells"]["localized_objections"] == ["instance_" + defect]
    assert "page_objections" not in proof["cells"]
    assert proof["erased"] == [f"R{i:02}" for i in range(1, 7)]
    assert proof["erased_tracks"] == sorted(masks.TABLES)
    assert proof["masked_role"] and proof["controls"]["role"] is None
    assert proof["counts"]["cells"] == proof["counts"]["typed_box"] == 1
    assert proof["counts"]["known_heads"] == len(local_targets.SHAPE)
    assert all(not any(data[k]["mask"].values()) for k in ("page", "conditioning"))
    assert all(not any(t["mask"].values()) for slots in data["tables"].values() for t in slots)
    assert "PRIVATE ENTRY" not in encode(proof).decode()
    assert data["regions"][6]["values"]["semantic_role"] == "port_loading"
    assert data["regions"][6]["values"]["caption_placement"] is None
    assert proof["cells"]["rectangle_candidates"][0]["native_ids"] == [120, 121]


@pytest.mark.parametrize(
    "other", ["attribute_missing_regions", "attribute_fragment", "unknown_future_hold"]
)
def test_unbounded_objections_unsuitable(sample, monkeypatch, other):
    args = _sample(sample, monkeypatch)
    p, m, o, r, _, _ = sample
    cells = args[9]
    assert not defect_scope.applies(p, m, o, r, dict(cells, blockers=cells["blockers"] + [other]))
    assert ld._separate(*args[:-1], args[-1] | {other}) is None
    assert ca._check_separate(*args[:-1], args[-1] | {other}) is None


def test_source_and_role_objections(sample, monkeypatch):
    args = _sample(sample, monkeypatch)
    p, m, o, r, _, _ = sample
    for why in defect_scope._UNSAFE:
        assert not defect_scope.applies(p, m, o, dict(r, warnings=[why]), args[9])
    assert not defect_scope.applies(p, dict(m, targeted={"regions": []}), o, r, args[9])
    assert not defect_scope.applies(dict(p, transport="other"), m, o, r, args[9])
    assert not defect_scope.applies(
        p, m, dict(o, scope=dict(o["scope"], warnings=["unresolved"])), r, args[9]
    )
    m["semantic"]["page_role"]["second"] = "hybrid_rider"
    assert ld._separate(*args) is None
    assert ca._check_separate(*args) is None


@pytest.mark.parametrize(
    "fault",
    [
        "line",
        "placement",
        "incoming",
        "ocr",
        "atom",
        "pdf",
        "geometry",
        "duplication",
        "mask",
        "edge",
        "span",
    ],
)
def test_other_disagreement_never_survives(sample, monkeypatch, fault):
    args = _sample(sample, monkeypatch)
    p, m, o, r, _, page = sample
    rec = m["semantic"]["regions"][-1]
    if fault == "line":
        m["semantic"]["spans"][-1]["ownership_status"] = "candidate"
    elif fault == "placement":
        m["semantic"]["spans"][-1]["placement_status"] = "disputed"
    elif fault == "incoming":
        o["local"]["owners"]["captions"][-1]["incoming_disputes"] = [0]
    elif fault == "ocr":
        m["variation"]["evidence"] = [
            dict(native_idx=120, peer_group_counts={"ocr_disagreement": 1})
        ]
    elif fault == "atom":
        o["local"]["owners"]["spans"][-1]["layout_supported"] = False
    elif fault == "pdf":
        m["typography"]["lines"] = [dict(native_idx=121, pdf_status="text_disagrees")]
    elif fault == "geometry":
        page["ocr_lines"][121]["box_deskewed"] = [100, 10, 110, 15]
    elif fault == "duplication":
        rec["first_same_role"] = ["R02"]
    elif fault == "mask":
        rec["canonical_mask"] = "unresolved"
    elif fault == "edge":
        p["regions"][-1]["edge_details"]["left"]["vector_conflict"] = True
    elif fault == "span":
        p["diagnostics"]["conflicting_native_ids"] = [121]
    assert defect_scope.prepare(p, m, o, r, page, None, args[9]) is None


def test_erasure_crosses_neighbor_relations_and_both_role_families():
    claims = {
        "a": [dict(semantic_role="A"), dict(semantic_role="B", instance="fragment", peer="b")],
        "b": [dict(semantic_role="C"), dict(semantic_role="B", instance="primary", peer=None)],
        "c": [dict(semantic_role="A"), dict(semantic_role="D", instance="primary", peer=None)],
        "d": [dict(semantic_role="E"), dict(semantic_role="E", instance="primary", peer=None)],
        "e": [dict(semantic_role="F"), dict(semantic_role="E", instance="primary", peer=None)],
        "f": [dict(semantic_role="Z"), dict(semantic_role="Z", instance="primary", peer=None)],
    }
    links = {k: set() for k in claims}
    links["c"].add("d")
    links["d"].add("c")

    def assess():
        return defect_scope._defects(claims, None, {}, links, {"instance_fragment"})

    assert assess() == ({"instance_fragment": ["a", "b"]}, set("abcde"))
    for peer in ("", "a", "c", "x", None):
        claims["a"][1]["peer"] = peer
        assert assess() is None
    claims["a"][1]["peer"] = "b"
    claims["b"][1]["peer"] = "a"
    assert assess() is None


def test_direct_extra_requires_bound_citation():
    claims = {
        k: [dict(semantic_role=k), dict(semantic_role=k, instance="primary", peer=None)]
        for k in "ab"
    }
    links = {k: set() for k in claims}

    def assess(ids, *, basis="extra", missing=None):
        decision = dict(regions=[dict(id="a", basis=basis, line_ids=ids)], missing=missing)
        return defect_scope._defects(claims, decision, {1: "a", 2: "b"}, links, {"attribute_extra"})

    assert assess([1]) == ({"attribute_extra": ["a"]}, {"a"})
    for ids in ([], [2], [1, 2]):
        assert assess(ids) is None
    assert assess([1], missing=[{"line_ids": []}]) is None
    assert assess([1], basis="fragment") is None
    claims["a"][1].update(instance="artifact", peer="b")
    assert assess([1]) is None


def test_late_physical_dependency_drops_candidate(sample, monkeypatch):
    args = _sample(sample, monkeypatch)
    fn = ld.local_isolation.isolate

    def contaminated(*a):
        proof = fn(*a)
        proof["blocked_regions"].append("R07")
        proof["reasons"]["R07"] = ["overlap"]
        return proof

    monkeypatch.setattr(ld.local_isolation, "isolate", contaminated)
    assert ld._separate(*args) is None
    assert ca._check_separate(*args) is None


@pytest.mark.parametrize(
    ("section", "name"),
    [
        ("conditioning", "page_role"),
        ("page", "aspect_ratio"),
        ("regions", "orientation"),
        ("tables", "x_start"),
    ],
)
def test_no_broader_activation(sample, monkeypatch, section, name):
    data, proof = ld._separate(*_sample(sample, monkeypatch))
    slot = data[section]
    if section == "regions":
        slot = slot[6]
    elif section == "tables":
        slot = slot["freight"][0]
    slot["mask"][name] = True
    with pytest.raises(ValueError):
        defect_scope.validate(
            data, proof["cells"], set(proof["erased"]), set(proof["erased_tracks"])
        )


def _visual_example():
    boxes = {
        "R01": [0.08, 0.08, 0.20, 0.20],
        "R02": [0.08, 0.42, 0.20, 0.50],
        "R03": [0.45, 0.08, 0.60, 0.20],
        "R04": [0.45, 0.42, 0.60, 0.50],
    }
    p = dict(
        regions=[
            dict(
                id=k,
                semantic_role=f"role{i}",
                box_norm_raw_vlm=b,
                box_norm_canonical=b,
                edge_details={s: {} for s in masks.SIDES},
                static_line_ids=[i],
                clerk_line_ids=[],
                mixed_line_ids=[],
                unresolved_line_ids=[],
                table_column_headers=[],
            )
            for i, (k, b) in enumerate(boxes.items())
        ],
        diagnostics=dict(nonblank_count=4),
        stratum="comparison",
        use="bill",
    )
    owners = {i: k for i, k in enumerate(boxes)}
    page = dict(
        deskew_wh=[1000, 1000],
        deskew_applied=False,
        ocr_lines=[
            dict(
                box_deskewed=[round(x * 1000) + 5 for x in b[:2]]
                + [round(x * 1000) - 5 for x in b[2:]]
            )
            for b in boxes.values()
        ],
    )
    claims = {}
    for j, key in owners.items():
        first = dict(semantic_role=f"role{j}", region_kind="route_box")
        claims[key] = [first, dict(first, instance="primary", peer=None)]
    o = dict(screen=dict(boxes=boxes), alternate=None)
    d = dict(
        regions=[
            dict(id=k, basis="fragment" if not i else "fixed", line_ids=[i])
            for i, k in owners.items()
        ],
        missing=[dict(box_1000=[300, 700, 400, 780], line_ids=[])],
    )
    return p, o, page, d, owners, claims


def test_reviewer_range_without_slot_and_unknown_peer_remove_orthogonal_candidates():
    args = _visual_example()
    _, _, _, d, owners, claims = args
    bounds = defect_scope._visual(*args)
    assert bounds["missing_px"] == [[299, 699, 401, 781]]
    starts, lost = defect_scope._defects(
        claims,
        d,
        owners,
        {k: set() for k in claims},
        {"attribute_missing_regions", "attribute_fragment"},
        visual=bounds,
    )
    assert starts == {"attribute_fragment": ["R01", "R02", "R03"], "attribute_missing_regions": []}
    assert lost == {"R01", "R02", "R03"}
    claims["R04"][1]["semantic_role"] = claims["R03"][0]["semantic_role"]
    _, lost = defect_scope._defects(
        claims,
        d,
        owners,
        {k: set() for k in claims},
        {"attribute_missing_regions", "attribute_fragment"},
        visual=bounds,
    )
    assert lost == set(claims)


@pytest.mark.parametrize(
    "event",
    [
        "unknown",
        "cropped",
        "deskew",
        "invalid",
        "populated",
        "center",
        "duplicate",
        "no_ids",
        "foreign",
        "peer",
        "mismatch",
        "partial",
    ],
)
def test_unbounded_or_uncited_range_remains_blocked(event):
    args = _visual_example()
    _, _, page, d, owners, claims = args
    v = d["missing"][0]
    f = d["regions"][0]
    if event == "unknown":
        d["missing"] = None
    elif event == "cropped":
        v["box_1000"][0] = 0
    elif event == "deskew":
        page.update(
            deskew_applied=True,
            deskew_M_inv=[[1, 0, 0], [0, 1, -800]],
            width_raw=1000,
            height_raw=1000,
        )
    elif event == "invalid":
        v["box_1000"][2] = v["box_1000"][0]
    elif event == "populated":
        v["line_ids"] = [1]
    elif event == "center":
        v["box_1000"] = [139, 139, 145, 145]
    elif event == "duplicate":
        d["missing"].append(v)
    elif event == "no_ids":
        f["line_ids"] = []
    elif event == "foreign":
        f["line_ids"] = [1]
    elif event == "peer":
        claims["R01"][1]["peer"] = "R02"
    elif event == "mismatch":
        claims["R01"][1]["region_kind"] = "execution_box"
    elif event == "partial":
        owners[1] = "R01"
    assert defect_scope._visual(*args) is None


@pytest.mark.parametrize(
    "frame", ["native", "raw", "canonical", "allocation", "alternate", "search"]
)
def test_full_frame_hull_expands_instead_of_trusting_rounded_coordinates(frame):
    args = _visual_example()
    p, o, page, d, owners, claims = args
    r = p["regions"][-1]
    if frame == "native":
        page["ocr_lines"][3]["box_deskewed"][0] = 200
    elif frame == "search":
        r["edge_details"]["left"]["search_px"] = [200, 458]
    elif frame == "alternate":
        o["alternate"] = dict(
            changes=[1],
            geometry=dict(alternate_boxes=dict(o["screen"]["boxes"], R04=[0.2, 0.42, 0.6, 0.5])),
        )
    elif frame == "allocation":
        o["screen"]["boxes"]["R04"] = [0.2, 0.42, 0.6, 0.5]
    else:
        r["box_norm_raw_vlm" if frame == "raw" else "box_norm_canonical"] = [0.2, 0.42, 0.6, 0.5]
    bounds = defect_scope._visual(*args)
    _, lost = defect_scope._defects(
        claims,
        d,
        owners,
        {k: set() for k in claims},
        {"attribute_missing_regions", "attribute_fragment"},
        visual=bounds,
    )
    # Touching either stripe is sufficient even with zero intersection area.
    assert "R04" in lost
