"""Restricted structural reader tests. No project data, database or API access."""

import base64
import io
import json
from copy import deepcopy
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image

from scripts.r38_refine import limited as m
from scripts.r38_refine import limited_schema as grammar
from scripts.r38_supervision import documents, queues

K = ("source", 1)


@pytest.fixture
def view():
    lines = []
    for i, (text, box) in enumerate(
        (
            ("Marks", [5, 5, 45, 13]),
            (" ", [45, 5, 55, 13]),
            ("other", [5, 20, 45, 30]),
            ("hidden_sheet", [4, 80, 40, 90]),
        )
    ):
        lines.append(dict(native_idx=i, text=text, box_raw=box, box_deskewed=box, conf=0.9))
    page = dict(
        source_sha256=K[0],
        source_page_index=K[1],
        raster_sha256="raster",
        role="F",
        page_index=0,
        training_approved=False,
        use="local",
        split="train",
        deskew_wh=[100, 100],
        ocr_lines=lines,
        secret="hidden_metadata",
    )
    window = dict(
        sha256=K[0],
        page_index=K[1],
        deskew_wh=[100, 100],
        raster="raster",
        visible_xyxy=[0, 0, 100, 60],
        excluded_line_ids=[3],
    )
    image = np.zeros((100, 100, 3), np.uint8)
    return page, image, window


@pytest.fixture
def cell():
    return dict(
        region_kind="cargo_header",
        semantic_role="cargo_header",
        orientation="horizontal",
        box_1000=[0, 0, 1000, 600],
        borders=dict.fromkeys(("left", "right", "top", "bottom")),
        static_chrome_kind="caption_only",
        caption_placement="top_left",
        static_line_ids=[0],
        unresolved_line_ids=[2],
        table_column_headers=[[0]],
        table_columns_resolved=False,
    )


def _entry(args, content, attempt=1, feedback=None):
    p, im, bounds = args
    binding = m.binding(p, m.payload(p, im, bounds, feedback), attempt)
    return (
        attempt,
        binding,
        "answered",
        50,
        dict(model=m.reader.MODEL_ID, content=content, finish_reason="stop", reasoning_tokens=3),
    )


def test_separated_window_excludes_pixels_and_ocr_before_both_views(view):
    p, im, w = view
    visible, pixels, bounds = m._visible(*view)
    assert visible["ocr_lines"][3]["text"] == "" and p["ocr_lines"][3]["text"] == "hidden_sheet"
    assert (im == 0).all() and (pixels[60:] == 255).all()
    data = m.payload(visible, pixels, bounds)
    assert b"hidden_" not in data and b"cargo_logical_records" not in data
    request = json.loads(data)
    assert request["provider"] == m.transport.routing(True)
    assert request["reasoning"] == {"effort": "xhigh"}
    assert (
        request["model"] == m.reader.MODEL_ID and request["max_tokens"] == m.transport.OUTPUT_LIMIT
    )
    assert request["response_format"]["json_schema"] == grammar.SCHEMA
    system, user = request["messages"]
    assert "[0, 0, 1000, 600]" in system["content"]
    text, *images = user["content"]
    assert [json.loads(line)[0] for line in text["text"].splitlines()[3:]] == [0, 2]
    assert len(images) == 2
    for image in images:
        jpeg = base64.b64decode(image["image_url"]["url"].split(",")[1])
        assert np.asarray(Image.open(io.BytesIO(jpeg)))[70:].min() == 255
    with pytest.raises(ValueError, match="cuts"):
        m._visible(p, im, dict(w, visible_xyxy=[0, 0, 100, 85]))
    with pytest.raises(ValueError, match="exclusion"):
        m._visible(p, im, dict(w, excluded_line_ids=[]))
    with pytest.raises(ValueError, match="Detached"):
        m._visible(p, im, dict(w, raster="changed"))


def test_physical_grammar_retains_original_ids_and_no_unsupported_claims(view, cell):
    p, _, bounds = m._visible(*view)
    v = grammar.validate(p, json.dumps(dict(regions=[cell])), bounds)
    assert v["errors"] == [] and v["diagnostics"]["covered_count"] == 2
    obs = v["parsed"]
    assert all(
        obs[x] is None and obs["evidence"][x] is None for x in grammar.PageEvidence.model_fields
    )
    assert obs["regions"][0]["ownership_confidence_mask"] == {"0": "proposed", "2": "unresolved"}
    assert not obs["regions"][0]["clerk_line_ids"]


@pytest.mark.parametrize(
    "extra",
    [
        {"doc_type": None},
        {"cargo_logical_records": []},
        {"page_role": "cover_bl"},
        {"shipment_values": "guess"},
        {"transport": "ocean"},
    ],
)
def test_full_answer_refused_even_for_null_claims(view, cell, extra):
    p, _, bounds = m._visible(*view)
    v = grammar.validate(p, json.dumps(dict(regions=[cell], **extra)), bounds)
    assert v["parsed"] is None and v["errors"] == ["schema:invalid_physical_page"]


@pytest.mark.parametrize(
    "patch",
    [
        {"clerk_line_ids": [1]},
        {"mixed_line_splits": []},
        {"caption": "guess"},
        {"unresolved_line_ids": [3]},
        {"unresolved_line_ids": [0, 2]},
        {"static_line_ids": [True]},
        {"table_column_headers": [[2]]},
        {"box_1000": [0, 0, 1000, 601]},
        {"box_1000": [5, 0, 4, 50]},
        {"static_line_ids": []},
    ],
)
def test_invalid_static_claim_or_detached_partition(view, cell, patch):
    p, _, bounds = m._visible(*view)
    v = grammar.validate(p, json.dumps(dict(regions=[cell | patch])), bounds)
    assert v["parsed"] is None and v["errors"]


def test_confirmed_lost_limited_result_repeats_same_scoped_request(view, cell, monkeypatch):
    args = m._visible(*view)
    plan = SimpleNamespace(view=lambda k: args, guard=lambda k: None, pages={K: {}}, windows={})
    _, binding, *_ = _entry(args, "{}")
    data = m.interruption.failure(9, binding)
    history = [(9, binding, "unconfirmed", m.transport.RESERVE, data)]
    monkeypatch.setattr(
        m.interruption,
        "report",
        lambda: {"failed": {"database_is_locked": {"9": data["binding_sha256"]}}},
    )
    [(key, errors)] = m.schedule(plan, history, True)
    assert key == K and errors == m.interruption.REPLAY
    second = _entry(args, json.dumps(dict(regions=[cell])), 2, errors)
    assert second[1]["request_sha256"] == binding["request_sha256"]
    row, attempts = m._replay(args, [*history, second])
    assert row["parsed"] and len(attempts) == 2


def test_replay_and_repair_are_scoped_and_bound(view, cell):
    args = m._visible(*view)
    plan = SimpleNamespace(view=lambda k: args, guard=lambda k: None, pages={K: {}}, windows={})
    first = _entry(args, '{"regions":[],"regions":[]}')
    assert m.schedule(plan, [], False) == [(K, None)]
    assert m.schedule(plan, [first], False) == []
    assert m.index([(1, {"task": "cell_review"}, None, None, None)]) == {}
    jobs = m.schedule(plan, [first], True)
    assert jobs == [(K, ["malformed_or_duplicate_json"])]
    second = _entry(args, json.dumps(dict(regions=[cell])), 2, jobs[0][1])
    assert m.schedule(plan, [first, second], True) == []
    result, attempts = m._replay(args, [first, second])
    assert result["parsed"] and len(attempts) == 2
    assert all(not a["training_approved"] and "content" not in a for a in attempts)
    good = _entry(args, json.dumps(dict(regions=[cell])))
    with pytest.raises(ValueError, match="Unjustified"):
        m._replay(args, [good, second])
    modified = deepcopy(first)
    modified[1]["raster"] = "changed"
    with pytest.raises(ValueError, match="Detached"):
        m._replay(args, [modified])
    with pytest.raises(ValueError, match="order"):
        m.index([second])
    with pytest.raises(ValueError, match="pending"):
        m.schedule(plan, [(1, first[1], "pending", 1, None)], True)
    assert m.schedule(plan, [(1, first[1], "unconfirmed", 1, {})], True) == []
    with pytest.raises(ValueError, match="Unexpected"):
        m.payload(*args, ["any untrusted repair text"])


@pytest.mark.parametrize(
    "change",
    [
        {"split": "val"},
        {"training_approved": True},
        {"limited_review_eligible": False},
        {"use": "bill"},
        {"transfer_approved": True},
        {"annotation_eligible": True},
        {"shipment_boundaries": ["protected"]},
        {"disposition": "transfer_reserve"},
        {"source_basis": "numbering"},
        {"annotation_holds": []},
    ],
)
def test_raster_only_permission_is_narrow(change):
    plan = m.Plan.__new__(m.Plan)
    item = dict(
        sha256=K[0],
        page_index=K[1],
        use="local",
        split="train",
        role="F",
        owner=list(K),
        training_approved=False,
        disposition="boundary_review",
    )
    selected = dict(item, raster_only=True, source_path=None, raster_sha256="h", artwork="primary")
    plan.pages = {
        K: dict(
            selected,
            annotation_eligible=False,
            limited_review_eligible=True,
            shipment_boundaries=[],
            prior_stage_status="unrequested",
            annotation_lane="local_only",
            transfer_approved=False,
            annotation_holds=["visible_evidence_only"],
            source_basis="rendered_face_only",
        )
    }
    plan.corpus = SimpleNamespace(
        groups={K: item}, db=SimpleNamespace(selected={K: selected}, pages={K: selected})
    )
    plan.windows = {}
    plan.guard(K)
    selected["source_path"] = "unapproved"
    with pytest.raises(ValueError):
        plan.guard(K)
    selected["source_path"] = None
    plan.pages[K].update(change)
    with pytest.raises(ValueError):
        plan.guard(K)


def test_scope_mask_and_packet_abstention(view):
    controls = {n: "unresolved" for n in grammar.PageEvidence.model_fields}
    result = dict(
        training_approved=False,
        review_reasons=["page_role:unknown", "R01:unknown_border"],
        reader_errors=[],
        pixel_audit=None,
        masks=dict(controls=controls, regions=["proposed"]),
        cargo_logical_records=[],
        base_font_family="Helvetica",
        **{name: [] for name in ("cargo_columns", "container_columns", "freight_columns")},
    )
    for field in ("cargo_columns", "container_columns", "freight_columns"):
        result["masks"][field] = ["unused"] * 7
    m._mask(result, view[2])
    assert result["cargo_logical_records"] is result["base_font_family"] is None
    assert result["masks"]["regions"] == ["unresolved"]
    assert not result["scope_limits"]["entered_values"]
    assert result["review_reasons"] == ["R01:unknown_border"]
    proposal = m.release.gate(result, [], ["restricted_scope:local"])
    p = dict(
        sha256=K[0],
        page_index=K[1],
        use="local",
        split="train",
        native_ref=dict(pdf_id="doc", logical_index=0),
        **proposal,
    )
    names = {q["queue"] for q in queues.route([p], {K: proposal})}
    assert names == {"review_restricted_scope", "ruling_and_fill", "independent_audit"}
    out = documents._controls(p, [dict(controls={}, role="F", review_reasons=[])], set())
    assert out["n_pages"] is out["page_role_sequence"] is None
    assert out["gold_r35_target"] is out["clerk_style_fingerprint"] is None


@pytest.mark.parametrize("outcome", ["parsed", "invalid", "unconfirmed", "wrong_model"])
def test_in_memory_dispatch_lifecycle(view, cell, monkeypatch, outcome):
    args = m._visible(*view)
    plan = SimpleNamespace(view=lambda k: args)
    requests, events = [], []

    def stub(url, *, content, follow_redirects):
        assert url == m.transport.URL and not follow_redirects
        assert requests == [m.binding(args[0], content, 1)]
        if outcome == "unconfirmed":
            raise httpx.ReadTimeout("fictitious")
        return object()

    def extract(response):
        if outcome == "wrong_model":
            return outcome, {}, 30
        content = json.dumps(dict(regions=[cell])) if outcome == "parsed" else "{}"
        return "answered", _entry(args, content)[4], 20

    monkeypatch.setattr(m.transport, "reserve", lambda binding: requests.append(binding) or 7)
    monkeypatch.setattr(m.transport, "finish", lambda *items: events.append(items))
    monkeypatch.setattr(m.transport, "extract", extract)
    assert m._work(None, plan, (K, None)) == m.sha(m.payload(*args))
    assert not events and not requests
    status, cost = m._work(SimpleNamespace(post=stub), plan, (K, None))
    assert status == outcome and len(events) == 1
    assert cost == (
        m.transport.RESERVE if outcome == "unconfirmed" else 30 if outcome == "wrong_model" else 20
    )
    serial, result, data, charge = events[0]
    assert serial == 7 and charge == cost
    assert result == ("answered" if outcome in ("parsed", "invalid") else outcome)
    if outcome == "unconfirmed":
        assert data == {"error_type": "ReadTimeout"}


@pytest.mark.parametrize(
    "patch",
    [
        {"model": "foreign"},
        {"provider": dict(m.transport.routing(True), zdr=False)},
        {"provider": dict(m.transport.routing(True), data_collection="allow")},
        {"response_format": dict(type="json_schema", json_schema=m.reader.JSON_SCHEMA_SPEC)},
        {"reasoning": {"effort": "low"}},
        {"other": 1},
    ],
)
def test_binding_rejects_altered_transport_before_reservation(view, monkeypatch, patch):
    args = m._visible(*view)
    plan = SimpleNamespace(view=lambda k: args)
    body = json.loads(m.payload(*args)) | patch
    monkeypatch.setattr(m, "payload", lambda *a: json.dumps(body).encode())
    monkeypatch.setattr(m.transport, "reserve", lambda _: pytest.fail("unexpected reservation"))
    with pytest.raises(ValueError, match="unauthorized limited"):
        m._work(object(), plan, (K, None))
