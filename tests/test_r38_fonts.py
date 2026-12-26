import json
from types import SimpleNamespace

import pytest

from scripts.r38_supervision import fonts, store


def page(*runs):
    objects = []
    faces = []
    for i, (base, text, clipped, mode) in enumerate(runs):
        faces.append(dict(base=base, family="Chrom Serif OTF", embedded=0))
        objects.append(
            dict(
                kind="text",
                active=True,
                font_index=i,
                text=text,
                clipped=clipped,
                render_mode=mode,
                fill_rgba=[0, 0, 0, 255],
                quad_raster=[[0, 0], [1, 0], [1, 1], [0, 1]],
            )
        )
    return dict(
        width_raw=10,
        height_raw=10,
        objects=objects,
        fonts=faces,
        source_kind="pdf",
        counts=dict(
            text=len(objects), fonts=len(faces), invisible_text=sum(x[3] == 3 for x in runs)
        ),
    )


def test_declared_evidence():
    p = page(
        ("ABCDEF+Times-Roman", "ab", False, 0),
        ("Times-Bold", "cd", False, 0),
        ("Arial", "xyz", False, 0),
        ("Courier", "ignored", False, 3),
    )
    p["fonts"][1].update(embedded=1, family=None)
    d = fonts.evidence(p)
    assert d["declared_family"] == "Times-Roman" and d["family_mask"]
    assert d["observed_base_majority"] is None
    assert d["unembedded_winner_chars"] == d["substitute_signal_winner_chars"] == 2
    assert d["fonts"][0]["native"]["base"] == "ABCDEF+Times-Roman"
    assert d["projection"]["nonspace_chars"] == {"Times-Roman": 4, "unsupported": 3}
    assert d["fonts"][3]["nonspace_chars"] == 0


@pytest.mark.parametrize(
    ("runs", "reason", "observed"),
    [
        ([], "pdf_no_text_objects", None),
        ([("Courier", "x", False, 3)], "nonpainting_only", None),
        ([("Courier", " ", False, 0)], "all_excluded", None),
        ([("Courier", None, False, 0)], "undecodable_text", None),
        ([(None, "x", False, 0)], "no_supported_runs", None),
        ([(dict(bytes_hex="ff"), "x", False, 0)], "no_supported_runs", None),
        ([("Arial", "x", False, 0)], "no_supported_runs", "Arial"),
        ([("Courier", "x", True, 0)], "no_supported_runs", "Courier"),
        ([("Courier", "x", False, 0), ("Arial", "x", False, 0)], "insufficient_support", None),
        (
            [("Courier", "x", False, 0), ("Helvetica", "x", False, 0)],
            "mixed_without_majority",
            None,
        ),
    ],
)
def test_masks(runs, reason, observed):
    d = fonts.evidence(page(*runs))
    assert d["reason"] == reason and not d["family_mask"]
    assert d["observed_base_majority"] == observed
    if runs and runs[0][2]:
        assert d["fonts"][0]["clipped_chars"] == 1


@pytest.mark.parametrize(
    "family",
    ["Chrome Sans MM", "Chrome Serif MM", "Chrom Sans OTF", "Chrom Serif OTF", "Chrom Fixed OTF"],
)
def test_substitute_signal_keeps_unsupported_declaration_masked(family):
    p = page(("Arial", "abc", False, 0))
    p["fonts"][0]["family"] = family
    result = fonts.evidence(p)
    assert result["fonts"][0]["substitute_family_signal"]
    assert not result["family_mask"] and result["substitute_signal_winner_chars"] == 0


def test_bad_references():
    p = page(("Helvetica", "x", False, 0))
    p["objects"][0]["font_index"] = -1
    with pytest.raises(ValueError, match="font reference"):
        fonts.evidence(p)
    p["objects"].clear()
    with pytest.raises(ValueError, match="counts"):
        fonts.evidence(p)


def test_private_release(monkeypatch, tmp_path):
    p = dict(
        sha256="a" * 64,
        page_index=0,
        owner=None,
        role="reference",
        use="local",
        split="train",
        disposition="limited_only",
        isolation_group_id="g",
        training_approved=False,
    )
    m = dict(
        **p,
        counts={},
        primitive_sha256="b" * 64,
        raster_sha256="c" * 64,
        review_reasons=[],
        source_kind="image",
    )
    s = dict(**p, benchmark24=True, prior_study_pages=[], r34_source_exposure=None)
    index = SimpleNamespace(pages={store.address(p): m})
    monkeypatch.setattr(fonts, "_inputs", lambda: (index, [p], {p["sha256"]: s}, set()))
    monkeypatch.setattr(fonts, "OUT", tmp_path)
    assert fonts.run("build") == fonts.run("verify")
    path = tmp_path / "pages.jsonl"
    row = json.loads(path.read_text())
    assert row["reason"] == "image" and row["benchmark24_group"]
    assert not row["training_approved"] and not row["family_mask"]
    path.write_text("changed")
    with pytest.raises(ValueError, match="Changed release"):
        fonts.run("verify")
    p["training_approved"] = True
    with pytest.raises(ValueError, match="permission"):
        fonts.run("verify")
