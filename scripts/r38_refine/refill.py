"""Reproduce a private occurrence challenge on the sealed 00822 development panel.

Run with the Paddle interpreter. Build runs the original images through the local
GPU backend before any substitutions. Verify re-renders from the source PDF,
replays the sealed OCR deltas and reruns the real training input path on CPU.
Verify is not a second GPU run. A repeated build requires exact GPU replay.
The only files retained are private observations, comparisons and a receipt.
No edited forms, synthetic training examples or supervisory approvals result.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from document_ocr.paddle_ocr import backend
from document_ocr.paddle_ocr.config import load_config
from scripts.r38_supervision import native, vectors, vectors_native
from scripts.r38_supervision.store import PARENT, ROOT, check, code, encode, read_checked, save, sha

from . import refill_encoder, refill_pdf
from .refill_pdf import MARKER, PINS, challenge, intersects, original, panel

OUT = ROOT / "refill-00822"
OCR_CONFIG = Path("configs/paddle_ocr.all_originals.local.yaml")
TRAIN = Path.home() / ".local/share/venvs/documentparsing-train/bin/python"


def _codes():
    return code(
        sys.modules[__name__], refill_pdf, refill_encoder, native, vectors, vectors_native, backend
    )


def _start(settings):
    # The four full-resolution faces peaked at 3.8 GiB reserved by Paddle.
    # Allow 5,500 MiB for this single serial worker, leaving at least as much
    # available to other work. Require sustained room before loading weights.
    cap = 5500
    check(settings.device == "gpu:0", "Only the measured local GPU is supported")
    for _ in range(3):
        gpu = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
        )
        available = Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
        check(int(gpu) > 2 * cap and int(available) > 5 * (1 << 20), "Insufficient pilot headroom")
        time.sleep(2)
    os.environ.update(
        FLAGS_gpu_memory_limit_mb=str(cap),
        FLAGS_allocator_strategy="auto_growth",
        FLAGS_fraction_of_gpu_memory_to_use="0.05",
        FLAGS_eager_delete_tensor_gb="0.0",
        FLAGS_fast_eager_deletion_mode="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    return backend.PaddleBackend(settings)


def _observe(reader, image):
    bgr = np.ascontiguousarray(image[:, :, ::-1])
    (result,) = reader.engine.predict_iter(bgr)
    check(
        "error" not in result and np.array_equal(bgr, result["doc_preprocessor_res"]["output_img"]),
        "Unexpected preprocessor result",
    )
    normalized = backend.normalize_result(result.json["res"], image.shape[1], image.shape[0])
    return list(native.read_lines(normalized))


def _delta(source, lines):
    # Dictionary references are for lossless compression only, not ownership
    # or reading order. Even repeated identical strings remain separate rows.
    by_text = {x["text"]: i for i, x in enumerate(source)}
    rows = []
    for line in lines:
        j = by_text.get(line["text"])
        base = source[j] if j is not None else {}
        rows.append([j, {k: v for k, v in line.items() if k not in base or base[k] != v}])
    return dict(rows=rows, observed_sha256=sha(encode(lines)))


def _restore(source, delta):
    lines = []
    for j, diff in delta["rows"]:
        check(j is None or (type(j) is int and 0 <= j < len(source)), "Bad delta index")
        lines.append((source[j] if j is not None else {}) | diff)
    check(sha(encode(lines)) == delta["observed_sha256"], "Observation delta changed")
    return lines


def _compare(case, kind, after, ink):
    src = case.lines
    i = case.proof["citation"]["native_idx"]
    old = src[i]["text"]
    removed = ink["source"]["box_px"]
    box = removed if kind == "blank" else ink[kind]["box_px"]
    local = [t for t in after if intersects(t["box_raw"], box)]
    check(
        not any(old in t["text"] and intersects(t["box_raw"], removed) for t in after),
        "Old reading still present at removed occurrence",
    )
    occurrences = sum(t["text"].count(MARKER) for t in after)
    hit = None
    if kind == "blank":
        check(not local and not occurrences, "A removed occurrence was read")
    else:
        check(
            occurrences == len(local) == 1 and local[0]["text"] == MARKER,
            "Replacement missing, duplicated, merged or read at another location",
        )
        hit = local[0]["native_idx"]
    before = [t for t in src if t["native_idx"] != i]
    others = [t for t in after if t["native_idx"] != hit]

    def sequence(lines):
        return [(t["text"], t["box_raw"], t["polygon_raw"]) for t in lines]

    left = [t["text"] for t in before]
    right = [t["text"] for t in others]
    return dict(
        hit=hit,
        detections=len(after),
        old_elsewhere=sum(t["text"].count(old) for t in after),
        same_other_text_order=left == right,
        same_other_text_multiset=Counter(left) == Counter(right),
        same_other_text_boxes_polygons=sequence(before) == sequence(others),
        missing_other_text=(Counter(left) - Counter(right)).total(),
        added_other_text=(Counter(right) - Counter(left)).total(),
    )


def _align(queue):
    # Paddle and the training package have separate dependency environments.
    # The only transfer is a private pipe, never argv or a plaintext temp file.
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    proc = subprocess.run(
        [str(TRAIN), "-m", refill_encoder.__name__],
        input=encode(queue),
        capture_output=True,
        env=env,
    )
    if proc.returncode:
        # A failed tokenizer may include a source substring in its exception.
        raise RuntimeError(f"Local encoder worker failed (exit {proc.returncode})")
    return json.loads(proc.stdout)


def _inputs(records, queue):
    result = _align(queue)
    observations = [v for r in records for v in r["views"].values()]
    for view, item in zip(observations, result.pop("items"), strict=True):
        view["encoder"] = item
    hashes = set()
    for r in records:
        views = r["views"]
        check(
            len({v["encoder"]["input_sha256"] for v in views.values()}) == 4,
            "An edit was invisible at the encoder input",
        )
        a = views["anchor"]["encoder"]["target"]
        b = views["shifted"]["encoder"]["target"]
        hashes.update([a["token_sha256"], b["token_sha256"]])
        shifts = r["physical"]["displacement_px"]
        check(
            all(
                (y - x) * d > 0
                for u, v in zip(a["centers_normalized"], b["centers_normalized"], strict=True)
                for x, y, d in zip(u, v, shifts, strict=True)
            ),
            "Token displacement disagrees with ink",
        )
    check(len(hashes) == 1, "Replacement IDs differ across positions or faces")
    return result


def _measure(cases, reader, saved):
    records, queue, deltas = [], [], []
    check((reader is None) != (saved is None), "Choose live inference or sealed replay")
    for case in cases:
        if reader is not None:
            check(_observe(reader, original(case)) == case.lines, "Original Paddle output changed")
        records.append(dict(**case.proof, original_sha256=sha(encode(case.lines))))
    for case, record in zip(cases, records, strict=True):
        physical, images = challenge(case)
        record["physical"] = physical
        h, w = images["blank"].shape[:2]
        hit = case.proof["citation"]["native_idx"]
        queue.append(dict(w=w, h=h, hit=hit, lines=case.lines))
        record["views"] = {"source": dict(hit=hit, detections=len(case.lines))}
        for kind, image in images.items():
            idx = len(deltas)
            lines = (
                _observe(reader, image)
                if reader is not None
                else _restore(case.lines, saved[idx]["delta"])
            )
            delta = _delta(case.lines, lines)
            check(_restore(case.lines, delta) == lines, "Lossy delta")
            deltas.append(
                dict(
                    source=case.proof["sha256"],
                    page_index=case.proof["page_index"],
                    kind=kind,
                    image_sha256=sha(memoryview(image)),
                    delta=delta,
                )
            )
            view = _compare(case, kind, lines, physical["ink"])
            view["delta_index"] = idx
            record["views"][kind] = view
            queue.append(dict(w=w, h=h, hit=view["hit"], lines=lines))
    check(saved is None or saved == deltas, "Changed edit order or presentation")
    return records, queue, deltas


def run(mode, digest):
    pins = _codes()
    saved = None
    if mode == "verify":
        receipt = json.loads(read_checked(OUT / "summary.json", digest))
        check(receipt["code"] == pins and receipt["parents"] == PINS, "Wrong refill receipt")
        saved = [
            json.loads(v)
            for v in read_checked(
                OUT / "deltas.jsonl", receipt["files"]["deltas.jsonl"]
            ).splitlines()
        ]
    else:
        check(mode == "build" and digest is None, "Invalid build mode")
    cases, counts = panel()
    settings = load_config(OCR_CONFIG).paddle
    identity = dict(
        config_sha256=sha(OCR_CONFIG.read_bytes()),
        versions=backend.runtime_identity(),
        models=backend.model_identity(settings),
    )
    reader = _start(settings) if mode == "build" else None
    try:
        records, queue, deltas = _measure(cases, reader, saved)
    finally:
        if reader is not None:
            reader.close()
    encoder = _inputs(records, queue)
    counts.update(
        original_detections=sum(len(c.lines) for c in cases),
        removals=len(cases),
        replacements=len(deltas) - len(cases),
        blanks_old_elsewhere=sum(r["views"]["blank"]["old_elsewhere"] > 0 for r in records),
        encoder_inputs=len(queue),
    )
    for k in (
        "same_other_text_order",
        "same_other_text_multiset",
        "same_other_text_boxes_polygons",
        "missing_other_text",
        "added_other_text",
    ):
        counts[k] = sum(v[k] for r in records for tag, v in r["views"].items() if tag != "source")
    check(pins == _codes(), "Refill code changed during execution")
    files = {
        f: save(mode, OUT / f, b"".join(map(encode, rows)))
        for f, rows in (("deltas.jsonl", deltas), ("pages.jsonl", records))
    }
    result = dict(
        selection_sha256=PARENT,
        parents=PINS,
        code=pins,
        files=files,
        training_approved=False,
        reuse_approved=False,
        use="private_one_occurrence_face_diagnostic_only",
        counts=counts,
        marker=MARKER,
        encoder=encoder,
        paddle=identity,
    )
    receipt = save(mode, OUT / "summary.json", encode(result))
    print(json.dumps(dict(receipt=receipt, counts=counts, mode=mode)))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--sha256", dest="digest")
    args = parser.parse_args()
    if (args.mode == "verify") != bool(args.digest):
        parser.error("Provide the original --sha256 for verify only")
    run(**vars(args))
