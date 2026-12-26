"""Clean isolated local PP-OCRv6 Gate 2 runner (zero PyTorch import -> zero cuDNN conflict).

Reads the 78 digital + 78 simulated-photocopy rasters and expected field traces emitted by
`scripts/train_flow_v8_stage2.py --eval-only --skip-ocr`, runs local PP-OCRv6 on GPU,
updates `artifacts/flow_v8/stage2_flow_dit/stage2_gate_report.json`, and asserts all Gate 2
OCR survival thresholds loudly.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from paddleocr import PaddleOCR
from PIL import Image

from document_ocr.synthesis.flow_v8.evaluate import score_ocr_survival_against_traces
from document_ocr.synthesis.flow_v8.renderer import ExpectedFieldTrace


def _run_ppocr_text(ocr_engine: Any, img_path: Path) -> str:
    arr = np.asarray(Image.open(img_path).convert("RGB"))
    results = ocr_engine.predict(arr)
    texts: list[str] = []
    for res in results:
        if isinstance(res, dict) and "rec_texts" in res:
            texts.extend(str(t) for t in res["rec_texts"])
        elif hasattr(res, "rec_texts"):
            texts.extend(str(t) for t in res.rec_texts)
    return " ".join(texts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated PP-OCRv6 Gate 2 on 78 covers")
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path("artifacts/flow_v8/stage2_flow_dit/ocr_bundle_78"),
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("artifacts/flow_v8/stage2_flow_dit/stage2_gate_report.json"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    raw_traces = json.loads((args.bundle_dir / "traces.json").read_text(encoding="utf-8"))
    n = len(raw_traces)
    traces: list[list[ExpectedFieldTrace]] = []
    for page_tr in raw_traces:
        traces.append(
            [
                ExpectedFieldTrace(
                    region_id=str(t["region_id"]),
                    role=str(t["role"]),
                    expected_caption=t["expected_caption"],
                    expected_value=t["expected_value"],
                    rendered_lines=tuple(t["rendered_lines"]),
                    box=(0.0, 0.0, 1.0, 1.0),
                    fit_result=None,
                    is_equipment_id=bool(t["is_equipment_id"]),
                    is_bl_number=bool(t["is_bl_number"]),
                )
                for t in page_tr
            ]
        )

    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang="en",
    )
    print(f"[Gate 2 PP-OCRv6] Scoring {n} digital + {n} photocopy generated covers...")
    dig_texts = [_run_ppocr_text(ocr, args.bundle_dir / f"dig_{i:02d}.png") for i in range(n)]
    photo_texts = [_run_ppocr_text(ocr, args.bundle_dir / f"photo_{i:02d}.png") for i in range(n)]

    dig_m = score_ocr_survival_against_traces(dig_texts, traces)
    photo_m = score_ocr_survival_against_traces(photo_texts, traces)

    # Also split Mode A (0..38) vs Mode B (39..77)
    dig_a = score_ocr_survival_against_traces(dig_texts[:39], traces[:39])
    dig_b = score_ocr_survival_against_traces(dig_texts[39:], traces[39:])
    photo_a = score_ocr_survival_against_traces(photo_texts[:39], traces[:39])
    photo_b = score_ocr_survival_against_traces(photo_texts[39:], traces[39:])

    print(
        f"[Gate 2 Digital ALL] ord={dig_m.ordinary_rate:.4f} "
        f"({dig_m.ordinary_recovered}/{dig_m.ordinary_total}) "
        f"bl={dig_m.bl_number_rate:.4f} ({dig_m.bl_number_recovered}/{dig_m.bl_number_total}) "
        f"eq={dig_m.equipment_id_rate:.4f} "
        f"({dig_m.equipment_id_recovered}/{dig_m.equipment_id_total}) "
        f"cap={dig_m.caption_rate:.4f}"
    )
    print(
        f"[Gate 2 Photocopy ALL] ord={photo_m.ordinary_rate:.4f} "
        f"({photo_m.ordinary_recovered}/{photo_m.ordinary_total}) "
        f"bl={photo_m.bl_number_rate:.4f} "
        f"({photo_m.bl_number_recovered}/{photo_m.bl_number_total}) "
        f"eq={photo_m.equipment_id_rate:.4f} "
        f"({photo_m.equipment_id_recovered}/{photo_m.equipment_id_total}) "
        f"cap={photo_m.caption_rate:.4f}"
    )
    print(
        f"  Mode A Digital: ord={dig_a.ordinary_rate:.4f} "
        f"bl={dig_a.bl_number_rate:.4f} eq={dig_a.equipment_id_rate:.4f} | "
        f"Mode B Digital: ord={dig_b.ordinary_rate:.4f} "
        f"bl={dig_b.bl_number_rate:.4f} eq={dig_b.equipment_id_rate:.4f}"
    )

    report = json.loads(args.report_path.read_text(encoding="utf-8"))
    report["generated_78_covers_gate2"]["ppocrv6_digital"] = dig_m.to_dict()
    report["generated_78_covers_gate2"]["ppocrv6_photocopy"] = photo_m.to_dict()
    report["generated_78_covers_gate2"]["ppocrv6_mode_a_digital"] = {
        "ordinary_rate": round(dig_a.ordinary_rate, 5),
        "bl_number_rate": round(dig_a.bl_number_rate, 5),
        "equipment_id_rate": round(dig_a.equipment_id_rate, 5),
        "caption_rate": round(dig_a.caption_rate, 5),
    }
    report["generated_78_covers_gate2"]["ppocrv6_mode_b_digital"] = {
        "ordinary_rate": round(dig_b.ordinary_rate, 5),
        "bl_number_rate": round(dig_b.bl_number_rate, 5),
        "equipment_id_rate": round(dig_b.equipment_id_rate, 5),
        "caption_rate": round(dig_b.caption_rate, 5),
    }
    report["generated_78_covers_gate2"]["ppocrv6_mode_a_photocopy"] = {
        "ordinary_rate": round(photo_a.ordinary_rate, 5),
        "bl_number_rate": round(photo_a.bl_number_rate, 5),
        "equipment_id_rate": round(photo_a.equipment_id_rate, 5),
    }
    report["generated_78_covers_gate2"]["ppocrv6_mode_b_photocopy"] = {
        "ordinary_rate": round(photo_b.ordinary_rate, 5),
        "bl_number_rate": round(photo_b.bl_number_rate, 5),
        "equipment_id_rate": round(photo_b.equipment_id_rate, 5),
    }
    report["ocr_eval_elapsed_s"] = round(time.perf_counter() - t0, 2)
    args.report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[DONE] Updated {args.report_path} in {time.perf_counter() - t0:.1f}s")

    # Hard Exit Gate 2 OCR Assertions!
    assert dig_m.ordinary_rate >= 0.95, f"Digital ordinary {dig_m.ordinary_rate} < 0.95"
    assert dig_m.bl_number_rate >= 0.95, f"Digital B/L {dig_m.bl_number_rate} < 0.95"
    assert dig_m.equipment_id_rate >= 0.98, f"Digital equip {dig_m.equipment_id_rate} < 0.98"
    assert photo_m.ordinary_rate >= 0.95, f"Photocopy ordinary {photo_m.ordinary_rate} < 0.95"
    assert photo_m.bl_number_rate >= 0.95, f"Photocopy B/L {photo_m.bl_number_rate} < 0.95"
    assert photo_m.equipment_id_rate >= 0.98, f"Photocopy equip {photo_m.equipment_id_rate} < 0.98"
    print("[ALL STAGE 2 PP-OCRv6 HARD GATES PASSED!]")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[GATE 2 OCR FAILURE] {exc}", file=sys.stderr)
        raise
