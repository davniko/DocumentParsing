"""Synthetic, sealed A1 evidence. No private releases or model calls."""

from __future__ import annotations

from copy import deepcopy

import pytest

from scripts.r38_refine import font_family as family
from scripts.r38_refine import font_family_audit as audit
from scripts.r38_supervision import store


@pytest.mark.parametrize(("canonical", "names"), family.FAMILIES.items())
def test_closed_rendering_families(canonical, names):
    for base in names:
        assert family.classify(base) == (base, canonical, "mapped")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ABCDEF+ArialMT", "Helvetica"),
        ("ABERAA弫Arial", "Helvetica"),
        ("ABCDEF+MAPArialUnicodeMS_0_100_11", "Helvetica"),
        ("*Arial-Bold-15050", "Helvetica"),
        ("428E3fccVerdana", "Helvetica"),
        ("Arial#20Narrow,Italic", "Helvetica"),
        ("Arial,Unicode MS", "Helvetica"),
        ("DejaVuSansCondensed-Bold", "Helvetica"),
        ("Arial+2", "Helvetica"),
        ("AvantGardeITCbyBT-Book", "Helvetica"),
        ("CenturyGothic-BoldOblique", "Helvetica"),
        ("CourierNewPS-BoldMT", "Courier"),
        ("CourierNewPSMT", "Courier"),
        ("PEXPAA弫CourierNewPSMT", "Courier"),
        ("MAPLucidaConsole_0_0_12", "Courier"),
        ("CourierStd-Bold", "Courier"),
        ("NimbusMono-Reg", "Courier"),
        ("Times,New#20Roman", "Times-Roman"),
        ("Bookman-Light", "Times-Roman"),
        ("Times New Roman,Bold", "Times-Roman"),
        ("MinionPro-Regular", "Times-Roman"),
    ],
)
def test_only_documented_normalizations(raw, expected):
    assert family.classify(raw)[1:] == (expected, "mapped")


@pytest.mark.parametrize(
    ("category", "names"),
    [
        (
            "opaque",
            ["CIDFont+F1", "fon0", "ABC", "ABC-Bold", "F0", "T1_Arial", "ABCDEF+CIDFont+F5"],
        ),
        (
            "cjk",
            ["NSimSun", "SimSun,Bold", "MicrosoftYaHei", "MingLiU", "FZHTJW--GB1-0", "DotumChe"],
        ),
        ("unavailable", [None, "", {"bytes_hex": "abcd"}]),
        (
            "unrecognized",
            [
                "HelveticaNeue",
                "Arialish",
                "MyArial",
                "Arial-123",
                "arial",
                "Arial-Black",
                "DejaVuSansMono",
            ],
        ),
    ],
)
def test_unknown_names_do_not_fall_back_to_a_nearby_face(category, names):
    for name in names:
        assert family.classify(name)[1:] == (None, category)


def _key():
    return dict(sha256="doc", page_index=7)


def _font(raw, n, clipped=0):
    return dict(
        native=dict(base=raw, family="Helvetica", embedded=0, flags=4, weight=0),
        declared_base=family._SUBSET.sub("", raw) if isinstance(raw, str) else None,
        nonspace_chars=n,
        clipped_chars=clipped,
    )


def _seal(proposal, measurement):
    digest = store.sha(store.encode({k: v for k, v in proposal.items() if k != "proposal_sha256"}))
    proposal["proposal_sha256"] = measurement["proposal_sha256"] = digest


def _case():
    # No individual base has a majority. Two aliases jointly have 6 of 10,
    # while one clipped character and three unsupported chars remain in scope.
    fonts = [_font("ABCDEF+ArialMT", 4, 1), _font("Tahoma", 3), _font("CIDFont+F3", 3)]
    group = dict(
        **_key(),
        split="train",
        use="bill",
        role="F",
        disposition="development",
        split_group_id="g",
        isolation_group_id="i",
        owner=["doc", 7],
        training_approved=False,
    )
    page = dict(
        **group,
        primitive_sha256="v",
        raster_sha256="r",
        fonts=fonts,
        projection={"nonspace_chars": {"unsupported": 10}},
        observed_base_majority=None,
        declared_family=None,
        reason="no_supported_runs",
    )
    p = dict(
        source_sha256="doc",
        source_page_index=7,
        split_binding=group,
        native_ref=dict(**_key(), raster_sha256="r"),
        primitive_sha256="v",
        raster_sha256="r",
        training_approved=False,
        split="train",
        use="bill",
        role="F",
        stratum="comparison",
        font_audit=page["projection"],
        reader_errors=[],
        regions=[{}],
        stage_status="needs_review",
        reader_font_family="Helvetica",
        capture_profile="clean_scan",
        page_index=0,
        pdf_id="unit",
        base_font_family=None,
        masks=dict(controls=dict(base_font_family="unresolved")),
    )
    line = dict(
        native_idx=4,
        pdf_status="exact_sequence",
        runs=[dict(object_index=i) for i in [3, 6, 9]],
        pieces=[
            dict(nonspace_chars=4, font_chars={"0": 3, "1": 1}),
            dict(nonspace_chars=5, font_chars={"1": 2, "2": 3}),
        ],
    )
    t = dict(training_approved=False, fonts=deepcopy(fonts), lines=[line])
    measurement = dict(
        **_key(),
        logical_index=0,
        pdf_id="unit",
        stage_status="needs_review",
        annotation_lane="development",
        training_approved=False,
        typography=t,
    )
    _seal(p, measurement)
    return page, p, measurement


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    page, p, m = _case()
    monkeypatch.setattr(store, "ROOT", tmp_path)
    pin = store.publish(
        "build",
        tmp_path / "fonts",
        dict(pages=[page]),
        parents={"vectors": family.VECTORS},
        strata=dict(all=dict(pages=1)),
    )
    monkeypatch.setattr(family, "FONTS", pin)
    return family.Index(), p, m


def test_strict_vote_exact_provenance_and_capture_tension(snapshot):
    index, p, m = snapshot
    before = deepcopy((p, m))
    row = index.analyze(p, m)
    assert (p, m) == before and row["training_approved"] is False
    assert row["observed_base_majority"] is None
    assert row["family_mask"] and row["capture_tension"] and not row["reader_conflict"]
    assert (
        row["base_font_family"] == row["mapped_majority"] == row["visible_majority"] == "Helvetica"
    )
    assert row["counts"] == dict(
        in_frame_chars=10,
        clipped_chars=1,
        mapped_chars={"Helvetica": 6},
        unmapped_unclipped_chars=3,
        matched_chars=9,
        unmatched_unclipped_chars=0,
        matched_unmapped_chars=3,
        visible_chars={"Helvetica": 6},
    )
    assert row["fonts"][0]["native"]["base"] == "ABCDEF+ArialMT"
    row["fonts"][0]["native"]["base"] = "altered"
    assert index.analyze(p, m)["fonts"] == m["typography"]["fonts"]


def test_exact_half_after_excluding_unmatched_is_masked(snapshot):
    index, p, m = snapshot
    piece = m["typography"]["lines"][0]["pieces"][0]
    piece["nonspace_chars"] -= 1
    piece["font_chars"]["0"] -= 1
    row = index.analyze(p, m)
    assert row["mapped_majority"] == "Helvetica" and row["visible_majority"] is None
    assert row["counts"]["unmatched_unclipped_chars"] == 1
    assert row["reason"] == "insufficient_visible_majority"
    assert row["base_font_family"] is None and not row["family_mask"]


def test_clipped_and_non_latin_in_denominator():
    page, _, _ = _case()
    page["fonts"] = [_font("Courier", 6, 1), _font("SimSun", 4)]
    page["observed_base_majority"] = "Courier"
    row = family.votes(page, None)
    assert row["mapped_majority"] is None
    assert row["counts"]["mapped_chars"] == {"Courier": 5}
    assert row["counts"]["unmapped_unclipped_chars"] == 4
    assert row["counts"]["visible_chars"] is None


def test_reader_disagreement_blocks_even_a_strict_visible_majority(snapshot):
    index, p, m = snapshot
    p["reader_font_family"] = "Courier"
    _seal(p, m)
    row = index.analyze(p, m)
    assert row["visible_majority"] == "Helvetica" and row["reader_conflict"]
    assert row["reason"] == "reader_conflict" and row["base_font_family"] is None
    assert not row["family_mask"]
    p["reader_font_family"] = None
    _seal(p, m)
    assert index.analyze(p, m)["family_mask"]


@pytest.mark.parametrize("reason", ["nonpainting_only", "pdf_no_text_objects", "image"])
def test_no_reader_only_font(snapshot, reason):
    index, p, m = snapshot
    page = index.pages["doc", 7]
    page.update(fonts=[], reason=reason, projection={"nonspace_chars": {}})
    p["font_audit"] = page["projection"]
    m["typography"].update(fonts=[], lines=[])
    _seal(p, m)
    row = index.analyze(p, m)
    assert row["reason"] == reason and row["reader_font_family"] == "Helvetica"
    assert row["base_font_family"] is None and not row["family_mask"]


def test_failure_and_restricted_scope_have_no_field_claim(snapshot):
    index, p, m = snapshot
    p.update(
        reader_errors=["rejected"],
        regions=None,
        reader_font_family=None,
        stage_status="reader_failed",
    )
    m.update(typography=None, stage_status=p["stage_status"])
    _seal(p, m)
    assert index.analyze(p, m)["reason"] == "reader_failed"
    p["use"] = p["split_binding"]["use"] = index.pages["doc", 7]["use"] = "fixed"
    _seal(p, m)
    row = index.analyze(p, None)
    assert not row["family_mask"] and row["reason"] == "restricted_scope"
    with pytest.raises(ValueError, match="Detached"):
        index.analyze(p, m)


@pytest.mark.parametrize(
    "bad", ["hash", "lane", "run", "order", "counts", "duplicate", "unmatched", "font"]
)
def test_invalid_link_or_piece_throws_instead_of_granting_a_vote(snapshot, bad):
    index, p, m = snapshot
    t = m["typography"]
    line = t["lines"][0]
    if bad == "hash":
        p["capture_profile"] = "digital"
    elif bad == "lane":
        m["annotation_lane"] = "known_form"
    elif bad == "run":
        line["runs"].append(line["runs"][0])
    elif bad == "order":
        t["fonts"].reverse()
    elif bad == "counts":
        line["pieces"][0]["font_chars"] = {"0": 4}
    elif bad == "duplicate":
        t["lines"].append(line)
    elif bad == "unmatched":
        line.update(runs=[], pdf_status="no_candidates")
    elif bad == "font":
        line["pieces"][0]["font_chars"] = {"4": 4}
    with pytest.raises(ValueError):
        index.analyze(p, m)


def test_full_aggregate_cli_pins_and_names(snapshot):
    _, p, m = snapshot
    parent = store.publish(
        "build",
        store.ROOT / "extraction-00001",
        dict(proposals=[p]),
        use="private_review_only",
        counts=dict(calls=1, attempted=1),
        parents={"vectors": family.VECTORS, "membership": "m"},
    )
    root = store.ROOT / "audit-00001"
    raw = store.encode(m)
    ref = dict(file="measurements/0000.jsonl", offset=0, length=len(raw), sha256=store.sha(raw))
    page = dict(
        **_key(),
        annotation_lane="development",
        training_approved=False,
        measurement=ref,
        proposal_sha256=p["proposal_sha256"],
    )
    receipt = store.publish(
        "build",
        root,
        {"pages": [page], "measurements/0000": [m]},
        use="private_measurements_only",
        parents={"extraction-00001": parent, "membership": "m"},
    )
    report = audit.run(1, receipt)
    assert report["groups"]["all"]["active"] == report["inventory"]["mapped_majority"] == 1
    assert report["inventory"]["pooled_without_named_majority"] == 1
    assert "ABCDEF" not in str(report)
    assert len(audit.run(1, receipt, True)["raw_bases"]) == 3
    (root / ref["file"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Detached"):
        audit.run(1, receipt)
    with pytest.raises(ValueError, match="Changed input"):
        audit.run(1, "bad")


def test_every_opaque_and_new_name_remains_in_private_inventory():
    page, _, _ = _case()
    page["fonts"] = [_font("Unknown-Book", 6), _font({"bytes_hex": "ff"}, 2), _font("ABC", 2)]
    page["observed_base_majority"] = "Unknown-Book"
    report, rows, names = audit.inventory([page])
    assert report["named_unrecognized"] == 1 and not report["mapped_majority"]
    assert names == {"Unknown-Book": 1}
    assert {r["category"] for r in rows} == {"unrecognized", "unavailable", "opaque"}
    assert all(r["family"] is None for r in rows)
