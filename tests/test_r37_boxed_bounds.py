"""Opt-in fixed cover fitting in the production browser, before PDF capture."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from test_html_realizer import _sample_blueprint, _sample_r35_scenario

from document_ocr.synthesis.direct_layout.boxed_bounds import BOXED_MARKER
from document_ocr.synthesis.direct_layout.html_realizer import (
    compile_flow_document_to_html,
    load_carrier_phrase_bank,
)
from document_ocr.synthesis.evidence.fit import fit_rejection, fit_summary
from scripts.r37_dom_evidence import capture
from scripts.run_pillar1_validation_batch import _PersistentChromiumCDP


@pytest.fixture(scope="module")
def browser() -> Iterator[_PersistentChromiumCDP]:
    if not shutil.which("chromium-browser"):
        pytest.skip("Requires production Chromium")
    with (
        tempfile.TemporaryDirectory(dir=Path.home()) as root,
        closing(_PersistentChromiumCDP(0, Path(root))) as renderer,
    ):
        yield renderer


def _cover(zone: str = "", *, table: bool = False, crowded: bool = False) -> str:
    frt = (
        '<table class="mini-frt">'
        + "".join(f"<tr><td>CHARGE {i}</td><td>UNIT</td></tr>" for i in range(4))
        + "</table>"
        if table
        else "<div>DECLARED TOTALS</div>"
    )
    cargo = "CARGO" + ("<br/>COLUMN" * 11 if crowded else "")
    return f"""<!doctype html>
        <style>
        @page {{ size:158.8mm 201.1mm; margin:0 }}
        * {{ box-sizing:border-box }}
        body {{ margin:0; font:12px/16px sans-serif }}
        .page {{ position:relative; width:158.8mm; height:201.1mm; overflow:hidden }}
        .page > div {{ position:absolute; left:20px; width:560px; overflow:hidden }}
        .cargo-body-box {{ top:220px; height:200px }}
        .totals-band {{ top:422px; height:75px }}
        .mini-frt {{ border-collapse:collapse }}
        td {{ padding:2px 3px }}
        </style>
        <div class="page">{zone}
            <div class="cargo-body-box">{cargo}</div>
            <div class="totals-band" {BOXED_MARKER}><div>TERMS</div>{frt}</div>
        </div>"""


def _render(browser: _PersistentChromiumCDP, path: Path, text: str) -> dict[str, Any]:
    browser.render_html_to_pdf(text, path)
    assert path.is_file()
    return capture(browser)[0]


def _clipped(page: dict[str, Any]) -> list[str]:
    return [
        line["text"]
        for line in page["lines"]
        if set(line["flags"]) & {"clipped_x", "clipped_y", "no_area", "hidden"}
    ]


def _geometry(page: dict[str, Any]) -> list[tuple[str, list[float]]]:
    return [(line["text"], line["box"]) for line in page["lines"]]


@pytest.mark.parametrize("engine", ["flow_boxed_liner", "jinja_pool"])
def test_only_new_flow_covers_opt_in(engine: str) -> None:
    scenario: dict[str, Any] = _sample_r35_scenario()
    scenario["render_options"].update(structural_engine=engine)
    text, meta = compile_flow_document_to_html(
        _sample_blueprint(), [], scenario, seed=7, phrase_bank=load_carrier_phrase_bank()
    )
    assert text.count(BOXED_MARKER) == int(engine == "flow_boxed_liner")
    assert meta.get("boxed_fit_protocol") == (1 if engine == "flow_boxed_liner" else None)


def test_clean_layout_and_archived_html_preserve_exact_geometry(
    browser: _PersistentChromiumCDP, tmp_path: Path
) -> None:
    html = _cover()
    before = _render(browser, tmp_path / "marked.pdf", html)
    receipt = browser.last_boxed_fit
    assert receipt and receipt["requested"] == receipt["realized"]
    assert not receipt["violations"]
    original = _render(browser, tmp_path / "archive.pdf", html.replace(BOXED_MARKER, ""))
    assert browser.last_boxed_fit is None
    assert browser.last_jinja_fit is None
    assert _geometry(before) == _geometry(original)


@pytest.mark.parametrize("crowded", [False, True])
def test_freight_uses_free_cargo_space_and_preserves_every_row(
    browser: _PersistentChromiumCDP, tmp_path: Path, crowded: bool
) -> None:
    html = _cover(table=True, crowded=crowded)
    original = _render(browser, tmp_path / "original.pdf", html.replace(BOXED_MARKER, ""))
    assert "CHARGE 3" in _clipped(original)
    fitted = _render(browser, tmp_path / "fit.pdf", html)
    assert not _clipped(fitted)
    assert [n["text"] for n in fitted["nodes"]] == [n["text"] for n in original["nodes"]]
    report = browser.last_boxed_fit
    assert report and report["requested"]["clipped"] > 0 and not report["violations"]
    again = _render(browser, tmp_path / "replay.pdf", html)
    assert report == browser.last_boxed_fit
    assert _geometry(again) == _geometry(fitted)


def test_projected_sliver_reflows_as_one_owned_box_with_no_neighbor_overlap(
    browser: _PersistentChromiumCDP, tmp_path: Path
) -> None:
    html = _cover("""
        <div class="zone" style="top:15px;height:60px;left:260px;width:320px">UPPER</div>
        <div class="zone" style="top:76px;height:20px;left:120px;width:460px">
          <div class="cap">NOTIFY</div>
          <div class="val">COMPANY<br/>STREET<br/>CITY<br/>COUNTRY</div>
        </div>
        <div class="zone" style="top:97px;height:80px;left:260px;width:320px">LOWER</div>""")
    original = _render(browser, tmp_path / "old.pdf", html.replace(BOXED_MARKER, ""))
    assert "COUNTRY" in _clipped(original)
    fitted = _render(browser, tmp_path / "new.pdf", html)
    assert not _clipped(fitted)
    boxes = [c["box"] for c in fitted["containers"] if c["classes"] == ["zone"]]
    assert boxes[1][2] <= min(boxes[0][0], boxes[2][0])
    assert boxes[1][1] <= 86 <= boxes[1][3]
    assert [n["text"] for n in fitted["nodes"]] == [n["text"] for n in original["nodes"]]


def test_fitted_leading_and_banner_padding_keep_both_edges_visible(
    browser: _PersistentChromiumCDP, tmp_path: Path
) -> None:
    html = _cover("""
        <div class="zone banner-plain" style="top:5px;height:32px;padding-top:3px">
          <div>TITLE</div><div>LEGAL NAME</div>
        </div>
        <div class="zone" style="top:90px;height:48px">
          <div class="cap" style="margin-bottom:3px">DATE OF ISSUE</div>
          <div class="val" style="line-height:20px">CITY<br/>DATE</div>
        </div>""")
    original = _render(browser, tmp_path / "old.pdf", html.replace(BOXED_MARKER, ""))
    assert set(_clipped(original)) == {"LEGAL NAME", "DATE"}
    fitted = _render(browser, tmp_path / "new.pdf", html)
    assert not _clipped(fitted)
    boxes = [c["box"] for c in fitted["containers"] if "zone" in c["classes"]]
    assert boxes == [c["box"] for c in original["containers"] if "zone" in c["classes"]]


def test_impossible_attempt_records_failure_and_next_render_is_independent(
    browser: _PersistentChromiumCDP, tmp_path: Path
) -> None:
    html = _cover("""
        <div class="zone" style="top:20px;height:100px">
          <span style="white-space:nowrap;font-size:80px">UNBREAKABLE IDENTIFIER</span>
          <div style="opacity:0">HIDDEN</div>
        </div>""")
    failed = _render(browser, tmp_path / "failed.pdf", html)
    assert _clipped(failed)
    report = browser.last_boxed_fit
    assert report and set(report["violations"]) == {"clipped_text", "hidden_text"}
    assert report["realized"]["clipped"] >= 1
    assert report["realized"]["hidden_nodes"] == 1
    meta = {
        "fit_protocol": 1,
        "boxed_fit_protocol": 1,
        "structural_engine": "flow_boxed_liner",
        "total_pages": 1,
        "page_w_mm": 158.8,
        "page_h_mm": 201.1,
    }
    summary = fit_summary(meta, [{"source": "chromium_pdf", "boxed_fit": report}])
    assert fit_rejection({**meta, "layout_fit": summary}, 1) == "physical_fit:boxed_fit:page:0"
    _render(browser, tmp_path / "next.pdf", _cover())
    assert browser.last_boxed_fit and browser.last_boxed_fit["violations"] == []
    summary = fit_summary(meta, [{"source": "chromium_pdf", "boxed_fit": browser.last_boxed_fit}])
    assert fit_rejection({**meta, "layout_fit": summary}, 1) is None
