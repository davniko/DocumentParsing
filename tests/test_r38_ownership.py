from copy import deepcopy

import pytest

from scripts.r38_refine import ownership


def source(
    proposal="fixed",
    fine="fixed",
    local=None,
    *,
    proof=False,
    ordinal=False,
    flags=(),
    number=False,
    mask="proposed",
    rid="R1",
):
    root = dict(
        first=dict(kind=proposal, region_id="R1", mask=mask),
        second=dict(kind=fine, region_id=rid) if fine else None,
        reasons=[],
    )
    focus = {"focus": dict(region_id="R1", kind=local)} if local else None
    return ownership._state(root, focus, proof, ordinal, set(flags), number)


@pytest.mark.parametrize(
    "old,new,expected",
    [
        ("fixed", "fixed", "fixed"),
        ("fixed", "issuer", "issuer"),
        ("entry", "entry", "entry"),
        ("entry", "counter", "counter"),
        ("entry", "status", "status"),
        ("entry", "notice", "notice"),
        ("fixed", "counter", "unresolved"),
        ("entry", "fixed", "unresolved"),
        ("entry", None, "unresolved"),
        ("entry", "unresolved", "unresolved"),
        ("unresolved", "issuer", "unresolved"),
    ],
)
def test_preliminary_labels_do_not_settle_fine_categories(old, new, expected):
    kind, basis, usable, reasons = source(old, new)
    assert kind == expected
    assert usable == (not reasons) == (basis == "reread")


@pytest.mark.parametrize("kind", ["counter", "status", "notice"])
def test_two_supporting_dynamic_readings_remove_static_label(kind):
    assert source("fixed", kind, kind)[:3] == (kind, "reread", True)


@pytest.mark.parametrize(
    "change",
    [
        dict(mask="unresolved"),
        dict(flags=["ocr_disagreement_on_identical_ink"]),
        dict(flags=["static_on_changed_print"]),
        dict(number=True),
        dict(local="counter"),
        dict(rid="R2"),
        dict(local="unresolved"),
    ],
)
def test_underdetermined_layout_assignment(change):
    assert source(**change)[2] is False


def test_stronger_witnesses_are_local_and_do_not_create_cell_assignments():
    assert source(proof=True)[:3] == ("entry", "historical_entry", False)
    assert source(ordinal=True)[:3] == ("counter", "changing_ordinal", True)
    assert source(proof=True, ordinal=True)[:3] == ("unresolved", "contradiction", False)


def test_disputed_destination_invalidates_its_caption_only(monkeypatch):
    def caption(report, region, kinds):
        return dict(
            masks={"n_static_lines_bucket": True, "caption_h_norm": True, "orientation": True},
            source="ocr_whole_line",
            caption_h_norm=0.02,
            n_static_lines_bucket="1",
            reasons=[],
        )

    monkeypatch.setattr(ownership.verified_style, "caption", caption)
    m, p, page, owner, styles = inputs()
    m["semantic"]["spans"][0]["second"]["region_id"] = "R2"
    p["regions"].append(dict(id="R2"))
    styles["regions"]["R2"] = {}
    out = ownership.analyze(m, p, page, owner, styles)
    dest = out["captions"][1]
    assert dest["incoming_disputes"] == [1]
    assert dest["masks"]["orientation"] and not dest["masks"]["n_static_lines_bucket"]
    assert dest["source"] is dest["n_static_lines_bucket"] is dest["caption_h_norm"] is None


def inputs():
    loc = dict(sha256="key", page_index=7)
    body = dict(**loc, proposal_sha256="q", training_approved=False)
    span = dict(
        native_idx=1,
        start=0,
        end=8,
        first=dict(kind="fixed", mask="proposed", region_id="R1"),
        second=dict(kind="fixed", region_id="R1"),
        proof_indices=[],
        reasons=[],
    )
    owner = dict(
        **loc,
        native_record_sha256="n",
        caption_cleared=False,
        facts=[dict(kind="changing_ordinal", span=[7, 8], native_idx=1, witness=3)],
    )
    page = dict(ocr_lines=[dict(native_idx=0, text=" "), dict(native_idx=1, text="Þ Page 1")])
    styles = dict(proposal_sha256="q", regions={"R1": {}})
    p = dict(**body, native_ref=dict(**loc, record_sha256="n"), regions=[dict(id="R1")])
    measured = dict(
        **body,
        semantic=dict(spans=[span], refs=dict(proof_spans=[])),
        targeted=None,
        variation=dict(flags=[], evidence=[]),
    )
    return measured, p, page, owner, styles


def test_unicode_offsets_refine_counter(monkeypatch):
    def caption(report, region, kinds):
        assert kinds == {1: [(0, 7, "fixed"), (7, 8, "counter")]}
        return dict(
            masks={"n_static_lines_bucket": True, "caption_h_norm": False, "orientation": True},
            source=None,
        )

    monkeypatch.setattr(ownership.verified_style, "caption", caption)
    args = inputs()
    original = deepcopy(args)
    out = ownership.analyze(*args)
    assert args == original
    assert len(out["spans"]) == 2 and out["spans"][1]["witnesses"] == [3]
    assert out["reuse_approved"] is out["training_approved"] is False
    assert all("text" not in x for x in out["spans"])


@pytest.mark.parametrize(
    "case", ["index", "missing", "witness", "positive", "proposal", "offset", "failed"]
)
def test_unbound_intervals(case):
    m, p, page, owner, styles = inputs()
    if case == "index":
        owner["page_index"] = 8
    elif case == "missing":
        m["semantic"]["spans"] = []
    elif case == "witness":
        owner["facts"][0]["native_idx"] = 0
    elif case == "positive":
        m["semantic"]["spans"][0]["proof_indices"] = [0]
    elif case == "proposal":
        p["proposal_sha256"] = "other"
    elif case == "offset":
        owner["facts"][0]["span"] = [6, 10]
    else:
        m["semantic"] = None
        assert ownership.analyze(m, p, page, owner, styles)["spans"] is None
        return
    with pytest.raises(ValueError):
        ownership.analyze(m, p, page, owner, styles)
