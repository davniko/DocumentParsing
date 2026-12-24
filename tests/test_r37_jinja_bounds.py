"""Verify Jinja ink, printing and CDP controls against the production browser."""

from __future__ import annotations

import random
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_jinja_template_engine import _sample_clean_bp

from document_ocr.synthesis.direct_layout.engines.physical_effects import (
    PhysicalSheetFrame,
    sample_physical_sheet_frame,
)
from document_ocr.synthesis.direct_layout.html_realizer import (
    compile_flow_document_to_html,
    load_carrier_phrase_bank,
)
from document_ocr.synthesis.direct_layout.jinja_bounds import JINJA_MARKER, MIN_BASE_PT
from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec
from scripts.run_pillar1_validation_batch import _PersistentChromiumCDP, _SimpleCDPWebSocket


def test_real_sheet_dimensions_drive_normalized_hull_and_all_four_margins() -> None:
    def frame(w: float, h: float) -> PhysicalSheetFrame:
        return sample_physical_sheet_frame(
            hull_x1=0.04,
            hull_x2=0.96,
            hull_y1=0.025,
            hull_y2=0.98,
            page_w_mm=w,
            page_h_mm=h,
            scan_profile="digital",
            rng=random.Random(12),
        )

    short, tall = frame(210, 238.6), frame(230, 362.1)
    for r in (short, tall):
        assert r.margin_left_mm + r.content_w_mm + r.margin_right_mm == pytest.approx(r.page_w_mm)
        assert r.margin_top_mm + r.content_h_mm + r.margin_bottom_mm == pytest.approx(r.page_h_mm)
    assert short.margin_top_mm < tall.margin_top_mm
    assert short.margin_bottom_mm < tall.margin_bottom_mm
    assert short.margin_left_mm < tall.margin_left_mm
    assert short.margin_right_mm < tall.margin_right_mm
    with pytest.raises(ValueError, match="writable extent"):
        frame(210, 3)


@pytest.mark.parametrize("size", [0, 1, 2, 3, 4, 125, 126, 127, 65535, 65536, 65537])
def test_cdp_text_frame_round_trip_including_word_tails(size: int) -> None:
    client = _SimpleCDPWebSocket.__new__(_SimpleCDPWebSocket)
    client.sock = Mock()
    payload = "章" * (size // 3) + "x" * (size % 3)
    client.send_text(payload)
    (frame,) = client.sock.sendall.call_args.args
    assert frame[0] == 0x81 and frame[1] & 0x80
    length = frame[1] & 0x7F
    offset = 2 if length < 126 else 4 if length == 126 else 10
    assert (length if offset == 2 else int.from_bytes(frame[2:offset], "big")) == size
    mask = frame[offset : offset + 4]
    decoded = bytes(c ^ mask[i % 4] for i, c in enumerate(frame[offset + 4 :]))
    assert decoded == payload.encode()


@pytest.fixture(scope="module")
def browser() -> Iterator[_PersistentChromiumCDP]:
    if not shutil.which("chromium-browser"):
        pytest.skip("Requires the production Chromium executable")
    # Snap Chromium cannot see the caller's private /tmp.
    with (
        tempfile.TemporaryDirectory(dir=Path.home()) as root,
        closing(_PersistentChromiumCDP(0, Path(root))) as renderer,
    ):
        yield renderer


def _sheet(body: str, gap: int = 0) -> str:
    return f"""<!doctype html><style>
    @page {{size: 400px 340px; margin:0}}
    body {{margin:0}}
    .page {{width:400px; height:340px; position:relative; overflow:hidden}}
    .jt-sheet {{position:absolute; inset:10px; overflow:hidden; font:9pt/20px sans-serif}}
    .wrap {{display:flex; flex-direction:column; height:100%; overflow:hidden; row-gap:{gap}px}}
    .wrap > div {{flex:none; position:relative}}
    </style><div class="page"><div class="jt-sheet" {JINJA_MARKER}>
    <div class="wrap">{body}</div></div></div>"""


def _printed(pdf: Path) -> str:
    import pypdfium2 as pdfium

    with pdfium.PdfDocument(pdf) as doc:
        assert len(doc) == 1
        text = doc[0].get_textpage().get_text_bounded()
        assert isinstance(text, str)
        return text


@pytest.mark.parametrize(
    ("engine", "sheet"),
    [
        ("preprinted_form_overlay", "po-sheet"),
        ("open_boutique_bulk", "ob-sheet"),
        ("flowing_html_table", "ft-sheet"),
        ("jinja_pool", "jt-sheet"),
    ],
)
def test_print_margin_tracks_actual_page_height_across_engines(
    browser: _PersistentChromiumCDP, engine: str, sheet: str
) -> None:
    pb = load_carrier_phrase_bank()
    _, scenario, _ = sample_r35_document_spec(seed=77136, phrase_bank=pb)
    scenario["render_options"]["structural_engine"] = engine
    heights = []
    for aspect in (0.88, 0.58):
        bp = _sample_clean_bp().model_copy(update={"page_aspect_ratio": aspect})
        html, meta = compile_flow_document_to_html(bp, [], scenario, seed=78008, phrase_bank=pb)
        assert meta["structural_engine"] == engine
        assert (JINJA_MARKER in html) == (engine == "jinja_pool")
        browser.load_print_document(html)
        height, bottom = browser.evaluate_print_layout(
            f"""(() => {{
                const s = document.querySelector('.{sheet}');
                s.style.transform = "none";
                return [s.getBoundingClientRect().height,
                        s.closest('.page').getBoundingClientRect().bottom
                        - s.getBoundingClientRect().bottom];
            }})()"""
        )
        assert 0 < bottom < 9 * 96 / 25.4
        heights.append(height)
    assert heights[0] < heights[1]


def test_print_honors_live_measurement_and_archived_html_has_no_fit(
    browser: _PersistentChromiumCDP, tmp_path: Path
) -> None:
    html = _sheet('<div style="height:300px">HEADER</div><div>FINAL123</div>', gap=30)
    pdf = tmp_path / "page.pdf"
    browser.render_html_to_pdf(html, pdf)
    report = browser.last_jinja_fit
    assert report and not report["violations"]
    assert report["requested"]["clipped_y"] == 1
    assert report["constrained"]["row_gap"] == "0px"
    assert report["constrained"]["zoom"] == 1
    assert report["realized"]["clipped_y"] == 0
    assert "FINAL123" in _printed(pdf)
    with pytest.raises(RuntimeError, match="already applied"):
        browser.fit_jinja_page()
    browser.render_html_to_pdf(html.replace(JINJA_MARKER, ""), pdf)
    assert browser.last_jinja_fit is None
    assert "FINAL123" not in _printed(pdf)


def test_measured_reflow_preserves_content_and_rejects_infeasible_sheets(
    browser: _PersistentChromiumCDP, tmp_path: Path
) -> None:
    for count in (18, 60):
        html = _sheet("".join(f"<div>LINE{i:03}</div>" for i in range(count)))
        browser.load_print_document(html)
        fit = browser.fit_jinja_page()
        assert fit["requested"]["clipped_y"] > 0
        assert MIN_BASE_PT / 9 <= fit["constrained"]["zoom"] < 1
        if count == 18:
            assert not fit["violations"]
            pdf = tmp_path / "fitted.pdf"
            browser.print_loaded_pdf(pdf)
            assert _printed(pdf).split() == [f"LINE{i:03}" for i in range(count)]
        else:
            assert "clipped_y" in fit["violations"]
            assert fit["realized"]["clipped_y"] > 0


def test_zero_width_stamp_anchor_and_adjacent_cargo_keep_their_ink(
    browser: _PersistentChromiumCDP, tmp_path: Path
) -> None:
    html = _sheet("""
        <div style="height:140px">
          <div style="position:absolute;right:0;bottom:0">CARGO123</div>
          <div style="position:absolute;right:0;bottom:0">
            <div class="cargo-corner-stamp" style="position:absolute;right:0;bottom:0;width:30%">
              <div style="transform:rotate(5deg)">STAMP456</div>
            </div>
          </div>
        </div>""")
    pdf = tmp_path / "stamped.pdf"
    browser.render_html_to_pdf(html, pdf)
    fit = browser.last_jinja_fit
    assert fit and not fit["violations"]
    assert fit["requested"]["clipped_stamp"] == 1
    assert fit["realized"]["clipped_stamp"] == 0
    assert sorted(_printed(pdf).split()) == ["CARGO123", "STAMP456"]


def test_browser_errors_are_visible(browser: _PersistentChromiumCDP) -> None:
    browser.load_print_document("<!doctype html><p>control</p>")
    assert browser.evaluate_print_layout("Promise.resolve(matchMedia('print').matches)") is True
    with pytest.raises(ValueError, match="JSON result"):
        browser.evaluate_print_layout("undefined")
    with pytest.raises(RuntimeError, match="Expected one Jinja root"):
        browser.fit_jinja_page()


def test_hidden_ink_and_decorative_bleed_are_different_dispositions(
    browser: _PersistentChromiumCDP,
) -> None:
    html = _sheet(
        '<div>VISIBLE</div><div style="opacity:0">HIDDEN</div>'
        '<div style="visibility:hidden">HIDDEN</div><div style="display:none">HIDDEN</div>'
    )
    decoration = '<span style="position:absolute;left:401px">WATERMARK</span>'
    browser.load_print_document(
        html.replace('<div class="page">', '<div class="page">' + decoration)
    )
    fit = browser.fit_jinja_page()
    assert fit["violations"] == ["hidden_text"]
    assert fit["realized"]["hidden_nodes"] == 3
    assert fit["realized"]["decorative_bleed"] == 1
