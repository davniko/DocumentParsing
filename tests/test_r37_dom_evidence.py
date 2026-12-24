"""Printed positions and independent replay controls for ordinary DOM receipts."""

from __future__ import annotations

import shutil
import tempfile
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from scripts import r37_dom_evidence as dom
from scripts.run_pillar1_validation_batch import _PersistentChromiumCDP


@pytest.fixture(scope="module")
def browser() -> Iterator[_PersistentChromiumCDP]:
    if not shutil.which("chromium-browser"):
        pytest.skip("Requires the ordinary Chromium renderer")
    with (
        tempfile.TemporaryDirectory(dir=Path.home()) as root,
        closing(_PersistentChromiumCDP(0, Path(root))) as c,
    ):
        yield c


_SHEET = """<!doctype html><meta charset="utf-8"><style>
@page {size:400px 500px; margin:0}
body{margin:0;font:14px sans-serif}
.page{position:relative;width:400px;height:500px;overflow:hidden;break-after:page}
.page:last-child{break-after:auto}
</style>"""


def test_capture_preserves_dom_and_print_raster(
    browser: _PersistentChromiumCDP, tmp_path: Path
) -> None:
    html = (
        _SHEET
        + """
    <div class="page"><div data-slot="slotA" class="test-cap">Field</div>
    <div class="val"><b>📦 Item</b><br>Another<wbr>Value</div>
    <table><tr><th>Title</th></tr><tr><td colspan="2"><b>Unit</b></td></tr></table>
    <span>opaque</span></div>
    <div class="page"><div style="width:60px">multi line wrapped words</div></div>"""
    )
    before = browser.render_html_to_pdf(html, tmp_path / "before.pdf")
    html_before = browser.evaluate_print_layout("document.documentElement.outerHTML")
    pages = dom.capture(browser)
    assert browser.evaluate_print_layout("document.documentElement.outerHTML") == html_before
    after = tmp_path / "after.pdf"
    browser.print_loaded_pdf(after)
    row = {"documentId": "test", "seed": 44, "render_meta": {"scan_profile": "digital", "dpi": 96}}
    assert [h for h, _ in dom._raster(row, before, "BMP")] == [
        h for h, _ in dom._raster(row, after, "BMP")
    ]
    first, second = pages
    assert (first["index"], second["index"]) == (0, 1)
    assert second["origin"] == [0, 500]
    assert len(second["lines"]) > 1
    assert second["lines"][0]["box"][1] < 20
    keys = set()
    for page in pages:
        nodes = {n["id"]: n for n in page["nodes"]}
        for line in page["lines"]:
            assert line["key"] not in keys
            keys.add(line["key"])
            assert line["text"] == nodes[line["node"]]["raw"][line["start"] : line["end"]]
    by_text = {line["text"]: line for line in first["lines"]}
    elements = {e["id"]: e for e in first["containers"]}
    assert by_text["Field"]["role"] == "caption"
    assert elements[by_text["Field"]["parent"]]["attrs"]["data-slot"] == "slotA"
    assert by_text["📦 Item"]["role"] == "value"
    assert by_text["Title"]["role"] == "table_header"
    assert by_text["opaque"]["role"] is None
    item = by_text["Unit"]
    assert item["role"] == "table_data"
    assert elements[item["row"]]["tag"] == "tr"
    assert elements[item["cell"]]["attrs"]["colspan"] == "2"
    assert (
        browser.evaluate_print_layout("""(()=>{
      const r=document.createRange(); r.selectNodeContents(document.querySelector('td b'));
      const b=r.getBoundingClientRect();return [b.left,b.top,b.right,b.bottom]
    })()""")
        == item["box"]
    )


def test_disjoint_visibility_and_surface_flags(browser: _PersistentChromiumCDP) -> None:
    browser.load_print_document(
        _SHEET
        + """
    <div class="page">
     <div style="width:8px;overflow:hidden;white-space:nowrap">CutText</div>
     <div style="display:none">Absent</div>
     <div style="visibility:hidden">Hidden</div>
     <div style="opacity:0"><b>Faded</b></div>
     <div style="transform:rotate(2deg)">Tilted</div>
     <div style="text-transform:uppercase">lower</div>
     <div style="position:absolute;top:501px">Outside</div>
    </div><div class="page">Next</div>"""
    )
    page, _ = dom.capture(browser)
    by_text = {line["text"]: line for line in page["lines"]}
    assert "Absent" not in by_text
    assert [n["raw"] for n in page["nodes"] if n["unboxed"]] == ["Absent"]
    assert "clipped_x" in by_text["CutText"]["flags"]
    assert by_text["CutText"]["visible_box"][2] == 8
    for name in ("Hidden", "Faded"):
        assert by_text[name]["visible_box"] is None
        assert "hidden" in by_text[name]["flags"]
    assert "transformed_or_masked" in by_text["Tilted"]["flags"]
    assert "changed_surface" in by_text["LOWER"]["flags"]
    assert {"cross_page", "outside_page", "no_area"} <= set(by_text["Outside"]["flags"])


@pytest.mark.parametrize(
    "snippet",
    [
        "<div>No page</div>",
        '<div class="page"><div class="page">Nested</div></div>',
        '<div class="page" hidden>Invisible</div>',
        '<style>b:before{content:"generated"}</style><div class="page"><b>Visible</b></div>',
    ],
)
def test_unassignable_ink_is_rejected(browser: _PersistentChromiumCDP, snippet: str) -> None:
    browser.load_print_document(_SHEET + snippet)
    with pytest.raises(ValueError):
        dom.capture(browser)


def test_codepoint_ranges() -> None:
    assert dom._offsets("A😀BC", 1, 2) == (1, 2)
    assert dom._offsets("A😀BC", 3, 2) == (2, 4)
    for i, n in ((0, 0), (-1, 1), (1, 1), (3, 3)):
        with pytest.raises(ValueError):
            dom._offsets("A😀BC", i, n)
    with pytest.raises(ValueError):
        dom._offsets("abc", 1, 3)


@pytest.mark.parametrize("change", ["none", "frame", "fit", "raster"])
@pytest.mark.parametrize("kind", ["jinja_fit", "boxed_fit", "continuation_fit"])
def test_only_verified_replay_allows_pairing(change: str, kind: str) -> None:
    page = {"containers": [], "lines": [], "nodes": [], "fit": {kind: {"index": 0}}}
    if change == "fit":
        page["fit"] = {}
    original = {
        "pages": [
            {
                "transform": {"pdf_sha256": "old", "dpi": 150, kind: {"index": 0}},
                "native": {"lines": []},
                "page_sha256": "ordered",
                "native_sha256": "native",
                "raster_sha256": "original",
            }
        ]
    }
    replay = [
        (
            "changed" if change == "raster" else "original",
            {"pdf_sha256": "new", "dpi": 200 if change == "frame" else 150},
        )
    ]
    counts: dict[str, Counter[str]] = {"totals": Counter()}
    result = dom._bind({"pages": [page]}, original, replay, counts)
    assert result["pages"][0]["verified"] == (change == "none")
    assert counts["totals"]["verified_bills"] == int(change == "none")
    if change != "none":
        assert counts["totals"][change + "_mismatch"] == 1


def test_output_and_option_guards(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        dom.run(tmp_path, tmp_path)
    with pytest.raises(ValueError, match="options"):
        dom.run(tmp_path, tmp_path / "new", workers=0)
    with pytest.raises(ValueError, match="options"):
        dom.run(tmp_path, tmp_path / "new", image_format="JPEG")


def test_columns_and_svg_use_live_span_geometry(browser: _PersistentChromiumCDP) -> None:
    browser.load_print_document(
        _SHEET
        + """
      <div class="page">
        <div style="columns:2;column-gap:20px;line-height:20px;width:300px">
          <div class="val">One red apple and three green pears grow on opposite sides of a
          little garden in the morning.</div>
        </div>
        <svg width="200" height="70" viewBox="0 0 400 140">
          <text x="12" y="52">Scaled letters</text>
        </svg>
      </div>"""
    )
    (page,) = dom.capture(browser)
    container = next(c for c in page["containers"] if c["classes"] == ["val"])
    assert len(container["fragments"]) == 2
    body = [line for line in page["lines"] if line["role"] == "value"]
    assert body[0]["box"][0] < 150 < body[-1]["box"][0]
    svg = next(line for line in page["lines"] if line["text"] == "Scaled letters")
    expected = browser.evaluate_print_layout("""(()=>{
        const r=document.createRange(),n=document.querySelector('svg text').firstChild;
        r.setStart(n,0);r.setEnd(n,n.length);
        const b=r.getBoundingClientRect();return [b.left,b.top,b.right,b.bottom]
    })()""")
    assert svg["box"] == expected


def test_boxed_fit_is_bound_to_authored_html_and_does_not_persist(
    browser: _PersistentChromiumCDP, tmp_path: Path
) -> None:
    from document_ocr.synthesis.direct_layout.boxed_bounds import BOXED_MARKER

    body = (
        '<div class="page"><div class="cargo-body-box">Cargo</div>'
        '<div class="totals-band" ' + BOXED_MARKER + ">Totals</div></div>"
    )
    html = _SHEET + body
    browser.render_html_to_pdf(html, tmp_path / "new.pdf")
    measured = browser.last_boxed_fit
    assert measured is not None
    fit = {"boxed_fit": measured}
    obs = {"pages": [{"transform": fit}]}
    meta = {"structural_engine": "flow_boxed_liner", "boxed_fit_protocol": 1}
    assert dom._cover_fit(browser, html, meta, obs) == fit
    with pytest.raises(ValueError, match="provenance"):
        dom._cover_fit(browser, html, meta, {"pages": [{"transform": {}}, {"transform": fit}]})
    with pytest.raises(ValueError, match="protocol"):
        dom._cover_fit(browser, html, dict(meta, boxed_fit_protocol=True), obs)
    with pytest.raises(ValueError, match="provenance"):
        dom._cover_fit(browser, html, {}, obs)
    old = html.replace(BOXED_MARKER, "")
    browser.render_html_to_pdf(old, tmp_path / "old.pdf")
    assert dom._cover_fit(browser, old, {}, {"pages": [{"transform": {}}]}) == {}
    with pytest.raises(ValueError, match="provenance"):
        dom._cover_fit(browser, old, meta, obs)
