"""Stage 3 End-to-End Flow V8 Multi-Page R35 Dataset Builder (Isolated PyTorch & PP-OCRv6 Phases).

Usage:
  1. Phase 1 (PyTorch GPU, zero Paddle import):
     python scripts/build_flow_v8_stage3_dataset.py --phase generate \
         --out-dir artifacts/flow_v8/stage3_pilot40 --n-raw 48 --base-seed 800001 --gallery-limit 12
  2. Phase 2 (Isolated GPU PP-OCRv6, zero PyTorch import):
     python scripts/build_flow_v8_stage3_dataset.py --phase ocr \
         --out-dir artifacts/flow_v8/stage3_pilot40 --target-clean 40 --ocr-workers 3 --device gpu:0
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import os
import queue
import shutil
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
VAL60_PATH = (
    REPO_ROOT / "data" / "curated" / "mpci-bl-r35-paddle-spatial-v1" / "validation-r35.jsonl"
)
EXT89_PATH = (
    REPO_ROOT / "data" / "curated" / "mpci-bl-r35-paddle-spatial-v1" / "validation-ext-r35.jsonl"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rasterize_and_degrade_worker(task: tuple[Any, ...]) -> tuple[str, list[dict[str, Any]]]:
    """Rasterize one PDF byte payload to RGB PNGs + calibrated scan degradation in a worker."""
    doc_id, pdf_bytes, dpi, scan_profile, seed, png_dir_str, gallery_dir_str, save_gallery = task
    import pypdfium2 as pdfium

    from document_ocr.synthesis.vector_pdf.scan_profiles import apply_calibrated_scan_profile
    from document_ocr.synthesis.vector_pdf.schema import ScanDegradationSpec

    png_dir = Path(png_dir_str)
    gallery_dir = Path(gallery_dir_str) if save_gallery else None
    scale = float(dpi) / 72.0

    pdf_doc = pdfium.PdfDocument(pdf_bytes)
    page_infos: list[dict[str, Any]] = []
    try:
        for p_idx in range(len(pdf_doc)):
            page = pdf_doc[p_idx]
            try:
                pil_raw = page.render(scale=scale).to_pil().convert("RGB")
            finally:
                page.close()
            spec = ScanDegradationSpec(
                profile=scan_profile,  # type: ignore[arg-type]
                dpi=dpi,
                seed=seed + p_idx * 97,
            )
            img, receipt = apply_calibrated_scan_profile(pil_raw, spec)
            out_png = png_dir / f"{doc_id}_p{p_idx}.png"
            img.save(out_png, format="PNG")
            if gallery_dir is not None:
                gal_png = gallery_dir / f"{doc_id}_p{p_idx}_{scan_profile}.png"
                img.save(gal_png, format="PNG")
            page_infos.append(
                {
                    "page_index": p_idx,
                    "png_path": str(out_png),
                    "width": img.width,
                    "height": img.height,
                    "scan_profile": receipt.profile,
                    "dpi": receipt.dpi,
                }
            )
    finally:
        pdf_doc.close()
    return doc_id, page_infos


def _apply_optional_linguistics(
    raw_specs: list[tuple[str, int, Any, dict[str, Any], dict[str, Any]]],
    args: argparse.Namespace,
) -> tuple[list[tuple[str, int, Any, dict[str, Any], dict[str, Any]]], dict[str, Any] | None]:
    """Run or replay coupled LLM linguistic enrichment (`r35_llm_linguistics.py`) when enabled."""
    ling_model = str(args.linguistics_model or "").strip()
    if not ling_model or ling_model.lower() in ("none", "off", "false", "disabled"):
        return raw_specs, None
    from document_ocr.synthesis.direct_layout.r35_llm_linguistics import (
        complete_r35_linguistics_batch,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = (
        Path(args.linguistics_cache)
        if args.linguistics_cache is not None
        else (out_dir / "llm_linguistics_cache.jsonl")
    )
    summary_path = out_dir / "llm_linguistics_summary.json"
    print(
        f"  [LINGUISTICS] Running/replaying {len(raw_specs)} scenarios via model={ling_model} "
        f"reasoning={args.linguistics_reasoning} cache={cache_path}...",
        flush=True,
    )
    ling_inputs = [(doc_seed, scen, rmeta) for _did, doc_seed, _cond, scen, rmeta in raw_specs]
    updated_scens, stats = complete_r35_linguistics_batch(
        ling_inputs,
        model=ling_model,
        reasoning_effort=str(args.linguistics_reasoning),
        concurrency=int(args.linguistics_concurrency),
        temperature=0.85,
        max_tokens=3600,
        max_attempts=int(args.linguistics_max_attempts),
        use_strict_schema=True,
        cache_path=cache_path,
        summary_path=summary_path,
    )
    stats_dict = stats.to_summary_dict()
    print(f"  [LINGUISTICS DONE] {json.dumps(stats_dict)}", flush=True)
    enriched_specs = [
        (doc_id, doc_seed, cond, upd_scen, rmeta)
        for (doc_id, doc_seed, cond, _old_scen, rmeta), upd_scen in zip(
            raw_specs, updated_scens, strict=True
        )
    ]
    return enriched_specs, stats_dict


def run_phase_enrich(args: argparse.Namespace) -> None:
    """Phase 0 (CPU + OpenRouter only): Pre-populate resumable LLM linguistic cache cleanly."""
    from document_ocr.synthesis.direct_layout.r35_scenario_sampler import (
        load_carrier_phrase_bank,
        sample_r35_document_spec,
    )

    t0 = time.perf_counter()
    pb = load_carrier_phrase_bank()
    raw_specs: list[tuple[str, int, Any, dict[str, Any], dict[str, Any]]] = []
    for idx in range(args.n_raw):
        doc_seed = args.base_seed + idx * 17
        doc_id = f"fv8_{args.base_seed}_{idx:05d}"
        cond, scen, rmeta = sample_r35_document_spec(seed=doc_seed, phrase_bank=pb)
        raw_specs.append((doc_id, doc_seed, cond, scen, rmeta))
    print(
        f"[PHASE 0 ENRICH] Sampled {len(raw_specs)} scenarios in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    _, stats_dict = _apply_optional_linguistics(raw_specs, args)
    if stats_dict is None:
        raise ValueError("--phase enrich requires a non-empty --linguistics-model (not 'none')")


def run_phase_generate(args: argparse.Namespace) -> None:
    """Phase 1: Generate multi-page Flow V8 packets + R35 Clerk PDFs + degraded rasters."""
    from document_ocr.synthesis.direct_layout.r35_scenario_sampler import (
        load_carrier_phrase_bank,
        sample_r35_document_spec,
    )
    from document_ocr.synthesis.flow_v8.clerk import clerk_fill_r35_packet
    from document_ocr.synthesis.flow_v8.packets import (
        FlowV8PacketGenerator,
        MultiPagePacketBlueprint,
        PacketRequest,
        build_packet_request_from_r35,
    )
    from document_ocr.synthesis.vector_pdf.renderer import render_vector_document_pdf_bytes

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    png_dir = out_dir / "png"
    gallery_dir = out_dir / "gallery"
    png_dir.mkdir(parents=True, exist_ok=True)
    if args.gallery_limit > 0:
        gallery_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[PHASE 1 GENERATE] Loading phrase bank & Flow V8 models on {args.gen_device}...",
        flush=True,
    )
    pb = load_carrier_phrase_bank()
    pkt_gen_kwargs: dict[str, Any] = {
        "device": args.gen_device,
        "load_compositional": True,
        "snap_spines": True,
    }
    if args.topo_ckpt is not None:
        pkt_gen_kwargs["topo_lm_path"] = Path(args.topo_ckpt)
    if args.flow_ckpt is not None:
        pkt_gen_kwargs["flow_dit_path"] = Path(args.flow_ckpt)
    if args.compiled_dataset_dir is not None:
        pkt_gen_kwargs["dataset_dir"] = Path(args.compiled_dataset_dir)
    pkt_gen = FlowV8PacketGenerator(**pkt_gen_kwargs)

    # 1. Sample scenarios, apply coupled LLM linguistic enrichment (if enabled), then build requests
    raw_specs: list[tuple[str, int, Any, dict[str, Any], dict[str, Any]]] = []
    for idx in range(args.n_raw):
        doc_seed = args.base_seed + idx * 17
        doc_id = f"fv8_{args.base_seed}_{idx:05d}"
        cond, scen, rmeta = sample_r35_document_spec(seed=doc_seed, phrase_bank=pb)
        raw_specs.append((doc_id, doc_seed, cond, scen, rmeta))

    raw_specs, ling_stats = _apply_optional_linguistics(raw_specs, args)

    scenarios: list[tuple[str, int, dict[str, Any], dict[str, Any], PacketRequest]] = []
    for doc_id, doc_seed, cond, scen, rmeta in raw_specs:
        req = build_packet_request_from_r35(
            packet_id=doc_id,
            condition=cond,
            target=scen["target"],
            render_options=scen["render_options"],
            render_meta=rmeta,
            seed=doc_seed,
            mode_a_ratio=float(args.mode_a_ratio),
        )
        scenarios.append((doc_id, doc_seed, scen, rmeta, req))

    t_scen = time.perf_counter()
    print(
        f"  Sampled {len(scenarios)} R35 scenarios in {t_scen - t0:.1f}s; generating layouts...",
        flush=True,
    )

    packets = pkt_gen.assemble_packets_batch(
        [item[4] for item in scenarios],
        steps=args.flow_steps,
        batch_size=64,
    )
    t_flow = time.perf_counter()
    print(
        f"  Generated {len(packets)} multi-page blueprints in {t_flow - t_scen:.1f}s; clerking...",
        flush=True,
    )

    # Dynamic overflow rider factory backed by our live GPU FlowV8PacketGenerator
    def _extra_rider_cb(pkt: MultiPagePacketBlueprint, sd: int) -> Any:
        return pkt_gen.sample_extra_rider(
            packet=pkt, rider_role="continuation_rider", seed=sd, steps=args.flow_steps
        )

    clerk_records: list[dict[str, Any]] = []
    raster_tasks: list[tuple[Any, ...]] = []
    conserved_count = 0
    geom_fail_count = 0
    overflow_docs = 0
    gallery_saved = 0

    for _idx, ((doc_id, doc_seed, scen, rmeta, _req), pkt) in enumerate(
        zip(scenarios, packets, strict=True)
    ):
        try:
            bundle = clerk_fill_r35_packet(
                pkt,
                scen["target"],
                scen["render_options"],
                rmeta,
                document_id=doc_id,
                seed=doc_seed,
                extra_rider_factory=_extra_rider_cb,
                validate=True,
            )
        except Exception as exc:
            geom_fail_count += 1
            print(
                f"  [WARN] geom/clerk failure on {doc_id}: {type(exc).__name__}: {exc}", flush=True
            )
            continue

        if bundle.conservation.conservation_ok:
            conserved_count += 1
        if bundle.overflow_riders_added > 0:
            overflow_docs += 1
        if not bundle.conservation.conservation_ok:
            # Skip un-conserved records before rasterization (never pass silent drops downstream!)
            continue

        pdf_bytes = render_vector_document_pdf_bytes(bundle.document_spec)
        dpi = int(rmeta.get("dpi") or 200)
        scan_profile = str(rmeta.get("scan_profile") or "digital")

        save_gal = False
        if gallery_saved < args.gallery_limit:
            # Prioritize multi-page packets (riders/legal) and diverse capture profiles.
            if gallery_saved < args.gallery_limit // 2:
                save_gal = bundle.pages_rendered >= 2
            else:
                save_gal = True
            if save_gal:
                gallery_saved += 1

        raster_tasks.append(
            (
                doc_id,
                pdf_bytes,
                dpi,
                scan_profile,
                doc_seed,
                str(png_dir),
                str(gallery_dir),
                save_gal,
            )
        )
        clerk_records.append(
            {
                "documentId": doc_id,
                "seed": doc_seed,
                "target": bundle.target,
                "render_options": scen["render_options"],
                "disjoint_verbatim_segments": bundle.disjoint_verbatim_segments,
                "clerk_meta": bundle.clerk_meta,
                "conservation": {
                    "conservation_ok": bundle.conservation.conservation_ok,
                    "total_facts": bundle.conservation.total_facts,
                    "placed_facts": bundle.conservation.placed_facts,
                    "overflow_facts": bundle.conservation.overflow_facts,
                    "missing_facts": list(bundle.conservation.missing_facts),
                },
                "carrier_contradictions": bundle.carrier_contradictions,
            }
        )

    t_clerk = time.perf_counter()
    print(
        f"  Clerked {len(clerk_records)}/{len(scenarios)} docs "
        f"(conserved={conserved_count}, geom_fail={geom_fail_count}, overflow={overflow_docs}) "
        f"in {t_clerk - t_flow:.1f}s; rasterizing with {args.raster_workers} CPU workers...",
        flush=True,
    )

    pages_by_doc: dict[str, list[dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=max(1, args.raster_workers)) as pool:
        for doc_id, p_infos in pool.map(_rasterize_and_degrade_worker, raster_tasks, chunksize=4):
            pages_by_doc[doc_id] = p_infos

    manifest_path = out_dir / "generated_manifest.jsonl"
    total_pages = 0
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in clerk_records:
            rec["rendered_pages"] = pages_by_doc[rec["documentId"]]
            total_pages += len(rec["rendered_pages"])
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    t_end = time.perf_counter()
    eq_modes = collections.Counter(
        str((r.get("clerk_meta") or {}).get("equipment_disclosure_mode") or "unknown")
        for r in clerk_records
    )
    car_styles = collections.Counter(
        str((r.get("clerk_meta") or {}).get("carrier_placement_style") or "unknown")
        for r in clerk_records
    )
    casings = collections.Counter(
        str((r.get("clerk_meta") or {}).get("doc_caption_casing") or "unknown")
        for r in clerk_records
    )
    gen_stats = {
        "n_raw_requested": args.n_raw,
        "n_conserved_generated": len(clerk_records),
        "n_geom_failures": geom_fail_count,
        "n_dynamic_overflow_docs": overflow_docs,
        "total_pages_rasterized": total_pages,
        "gallery_packets_saved": gallery_saved,
        "equipment_disclosure_modes": dict(eq_modes),
        "carrier_placement_styles": dict(car_styles),
        "doc_caption_casings": dict(casings),
        "linguistics": ling_stats,
        "elapsed_seconds": round(t_end - t0, 2),
    }
    (out_dir / "generate_stats.json").write_text(json.dumps(gen_stats, indent=2), encoding="utf-8")
    print(f"[PHASE 1 DONE] {json.dumps(gen_stats)}", flush=True)


def _ocr_worker_proc(
    worker_id: int,
    n_workers: int,
    task_q: Any,
    result_q: Any,
    init_lock: Any,
    device: str,
    cpu_threads: int,
    unlink_png: bool,
) -> None:
    """Isolated PP-OCRv6 worker (zero PyTorch imports)."""
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif device.startswith("gpu:"):
        os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
        os.environ.setdefault("FLAGS_fraction_of_gpu_memory_to_use", "0.05")
        os.environ.setdefault("FLAGS_eager_delete_tensor_gb", "0.0")
        os.environ.setdefault("FLAGS_fast_eager_deletion_mode", "1")
        cap_mb = 4200 if n_workers >= 4 else (5500 if n_workers == 3 else 7500)
        os.environ.setdefault("FLAGS_gpu_memory_limit_mb", str(cap_mb))
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

    from document_ocr.paddle_ocr.backend import PaddleBackend, normalize_result
    from scripts.run_pillar1_validation_batch import _build_paddle_settings

    try:
        # Serialize Paddle static model file loading across spawned workers so simultaneous
        # NTFS/9P reads never trigger Paddle's `Cannot read tensor desc size` race.
        with init_lock:
            backend = PaddleBackend(_build_paddle_settings(device=device, cpu_threads=cpu_threads))
        while True:
            item = task_q.get()
            if item is None:
                break
            doc_id, p_idx, png_str, exp_w, exp_h = item
            img_p = Path(png_str)
            it = iter(backend.engine.predict_iter(str(img_p)))
            res_obj = next(it, None)
            extra = next(it, None)
            if res_obj is None or extra is not None or "error" in res_obj:
                raise RuntimeError(f"PP-OCRv6 failed on {img_p}")
            native = res_obj.json["res"]
            coord_arr = res_obj["doc_preprocessor_res"]["output_img"]
            h_img, w_img = coord_arr.shape[:2]
            if (exp_w, exp_h) != (w_img, h_img):
                raise RuntimeError(
                    f"OCR dimension drift on {img_p}: {(w_img, h_img)} vs {(exp_w, exp_h)}"
                )
            norm = normalize_result(native, w_img, h_img)
            regions = [
                {
                    "index": r_i,
                    "text": str(ln["text"]),
                    "box": [float(v) for v in ln["bbox"]],
                }
                for r_i, ln in enumerate(norm["lines"])
                if str(ln.get("text") or "").strip()
            ]
            if unlink_png:
                img_p.unlink(missing_ok=True)
            result_q.put(
                (
                    "ok",
                    {
                        "doc_id": doc_id,
                        "page": {
                            "index": p_idx,
                            "width": float(w_img),
                            "height": float(h_img),
                            "regions": regions,
                        },
                    },
                )
            )
    except BaseException as exc:
        result_q.put(("err", f"Worker {worker_id} crashed: {type(exc).__name__}: {exc}"))


def _load_protected_eval_hashes() -> tuple[set[str], set[str]]:
    """Collect text SHA-256 and B/L numbers from Val-60 & Ext-89 to guarantee zero leakage."""
    shas: set[str] = set()
    bls: set[str] = set()
    for p in (VAL60_PATH, EXT89_PATH):
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("joinedRawTextSha256"):
                    shas.add(str(row["joinedRawTextSha256"]))
                bl = str((row.get("target") or {}).get("billOfLadingNumber") or "").strip().upper()
                if bl:
                    bls.add(bl)
    return shas, bls


def _run_ocr_stream_to_disk(
    out_dir: Path,
    gen_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[dict[str, dict[int, dict[str, Any]]], float]:
    """Run pinned PP-OCRv6, streaming every page to `raw_ocr_pages.jsonl` (resumable, crash-safe).

    Never imports PyTorch or Gate-0/Jinja2 modules and never deletes PNGs before persistence.
    """
    t0 = time.perf_counter()
    raw_ocr_path = out_dir / "raw_ocr_pages.jsonl"
    pages_collected: dict[str, dict[int, dict[str, Any]]] = collections.defaultdict(dict)

    # Resume seamlessly from any already-persisted OCR pages
    if raw_ocr_path.is_file():
        with raw_ocr_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                pg = row["page"]
                pages_collected[str(row["doc_id"])][int(pg["index"])] = pg

    pending_items: list[tuple[str, int, str, int, int]] = []
    for rec in gen_rows:
        did = rec["documentId"]
        for p_info in rec["rendered_pages"]:
            p_idx = int(p_info["page_index"])
            if p_idx in pages_collected.get(did, {}):
                continue
            pending_items.append(
                (did, p_idx, p_info["png_path"], int(p_info["width"]), int(p_info["height"]))
            )

    total_pages = sum(len(r["rendered_pages"]) for r in gen_rows)
    already_done = total_pages - len(pending_items)
    print(
        f"[PHASE 2 OCR] Running pinned PP-OCRv6 on {len(gen_rows)} docs "
        f"({len(pending_items)} pending / {total_pages} total pages, {already_done} resumed) "
        f"with {args.ocr_workers} workers on {args.device}...",
        flush=True,
    )
    if not pending_items:
        return pages_collected, 0.0

    errors: list[str] = []
    with raw_ocr_path.open("a", encoding="utf-8") as ocr_fh:
        if args.ocr_workers <= 1:
            if args.device == "cpu":
                os.environ["CUDA_VISIBLE_DEVICES"] = ""
            elif args.device.startswith("gpu:"):
                os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
                os.environ.setdefault("FLAGS_fraction_of_gpu_memory_to_use", "0.05")
                os.environ.setdefault("FLAGS_eager_delete_tensor_gb", "0.0")
                os.environ.setdefault("FLAGS_fast_eager_deletion_mode", "1")
                os.environ.setdefault("FLAGS_gpu_memory_limit_mb", "7500")
            os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
            from document_ocr.paddle_ocr.backend import PaddleBackend, normalize_result
            from scripts.run_pillar1_validation_batch import _build_paddle_settings

            backend = PaddleBackend(
                _build_paddle_settings(device=args.device, cpu_threads=args.cpu_threads)
            )
            for done_now, (doc_id, p_idx, png_str, exp_w, exp_h) in enumerate(
                pending_items, start=1
            ):
                img_p = Path(png_str)
                it = iter(backend.engine.predict_iter(str(img_p)))
                res_obj = next(it, None)
                extra = next(it, None)
                if res_obj is None or extra is not None or "error" in res_obj:
                    raise RuntimeError(f"PP-OCRv6 failed on {img_p}")
                native = res_obj.json["res"]
                coord_arr = res_obj["doc_preprocessor_res"]["output_img"]
                h_img, w_img = coord_arr.shape[:2]
                if (exp_w, exp_h) != (w_img, h_img):
                    raise RuntimeError(
                        f"OCR dimension drift on {img_p}: {(w_img, h_img)} vs {(exp_w, exp_h)}"
                    )
                norm = normalize_result(native, w_img, h_img)
                regions = [
                    {
                        "index": r_i,
                        "text": str(ln["text"]),
                        "box": [float(v) for v in ln["bbox"]],
                    }
                    for r_i, ln in enumerate(norm["lines"])
                    if str(ln.get("text") or "").strip()
                ]
                pg_obj = {
                    "index": p_idx,
                    "width": float(w_img),
                    "height": float(h_img),
                    "regions": regions,
                }
                pages_collected[doc_id][p_idx] = pg_obj
                ocr_fh.write(
                    json.dumps({"doc_id": doc_id, "page": pg_obj}, ensure_ascii=False) + "\n"
                )
                ocr_fh.flush()
                if done_now % 25 == 0 or done_now == len(pending_items):
                    dt = time.perf_counter() - t0
                    print(
                        f"  [OCR PROGRESS] {already_done + done_now}/{total_pages} pages "
                        f"({done_now / max(dt, 1e-3):.1f} pg/s)",
                        flush=True,
                    )
        else:
            ctx = mp.get_context("spawn")
            task_q: Any = ctx.Queue(maxsize=max(16, args.ocr_workers * 8))
            result_q: Any = ctx.Queue()
            init_lock: Any = ctx.Lock()

            workers = [
                ctx.Process(
                    target=_ocr_worker_proc,
                    args=(
                        wid,
                        args.ocr_workers,
                        task_q,
                        result_q,
                        init_lock,
                        args.device,
                        args.cpu_threads,
                        False,  # Never unlink PNGs before Gate-0 & train JSONL succeed!
                    ),
                )
                for wid in range(args.ocr_workers)
            ]
            for w in workers:
                w.start()

            received_count = 0
            last_progress_t = time.monotonic()

            def _collector() -> None:
                nonlocal received_count, last_progress_t
                while received_count < len(pending_items) and not errors:
                    try:
                        status, payload = result_q.get(timeout=1.0)
                    except queue.Empty:
                        if all(not w.is_alive() for w in workers):
                            break
                        continue
                    if status == "ok":
                        doc_id_r = payload["doc_id"]
                        pg_r = payload["page"]
                        pages_collected[doc_id_r][pg_r["index"]] = pg_r
                        ocr_fh.write(
                            json.dumps({"doc_id": doc_id_r, "page": pg_r}, ensure_ascii=False)
                            + "\n"
                        )
                        received_count += 1
                        if received_count % 25 == 0:
                            ocr_fh.flush()
                        last_progress_t = time.monotonic()
                        if received_count % 50 == 0 or received_count == len(pending_items):
                            dt = time.perf_counter() - t0
                            print(
                                f"  [OCR PROGRESS] {already_done + received_count}/{total_pages} "
                                f"pages ({received_count / max(dt, 1e-3):.1f} pg/s)",
                                flush=True,
                            )
                    else:
                        errors.append(str(payload))
                        break

            collector_t = threading.Thread(target=_collector, daemon=True)
            collector_t.start()

            def _check_alive() -> None:
                if errors:
                    raise RuntimeError(f"PP-OCRv6 worker error: {errors[0]}")
                dead = [w.exitcode for w in workers if w.exitcode not in (0, None)]
                if dead:
                    raise RuntimeError(f"PP-OCRv6 worker exited abnormally: {dead}")

            try:
                for item in pending_items:
                    deadline = time.monotonic() + 180.0
                    while True:
                        _check_alive()
                        try:
                            task_q.put(item, timeout=1.0)
                            break
                        except queue.Full:
                            if time.monotonic() > deadline:
                                raise TimeoutError("OCR task queue stalled for >180s") from None
                for _ in workers:
                    deadline = time.monotonic() + 180.0
                    while True:
                        _check_alive()
                        try:
                            task_q.put(None, timeout=1.0)
                            break
                        except queue.Full:
                            if time.monotonic() > deadline:
                                raise TimeoutError("OCR shutdown sentinel stalled") from None

                while collector_t.is_alive():
                    collector_t.join(timeout=1.0)
                    _check_alive()
                    if time.monotonic() - last_progress_t > 180.0:
                        raise TimeoutError("OCR result collection stalled for >180s")
            finally:
                ocr_fh.flush()
                for w in workers:
                    w.join(timeout=15)
                    if w.is_alive():
                        w.terminate()

            if errors:
                raise RuntimeError(f"PP-OCRv6 worker errors: {errors[:3]}")
            if received_count != len(pending_items):
                raise RuntimeError(
                    f"OCR incomplete: received {received_count}/{len(pending_items)} pending pages"
                )

    ocr_elapsed = time.perf_counter() - t0
    print(
        f"[PHASE 2 OCR DONE] Persisted {total_pages} pages to {raw_ocr_path} in {ocr_elapsed:.1f}s",
        flush=True,
    )
    return pages_collected, ocr_elapsed


def run_phase_ocr_only(args: argparse.Namespace) -> None:
    """Phase 2a: Pure PaddleOCR pass streaming raw OCR pages safely to `raw_ocr_pages.jsonl`."""
    out_dir = Path(args.out_dir)
    manifest_path = out_dir / "generated_manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Phase-1 manifest: {manifest_path}")
    gen_rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    _run_ocr_stream_to_disk(out_dir, gen_rows, args)


def run_phase_gate0(
    args: argparse.Namespace,
    *,
    pages_collected: dict[str, dict[int, dict[str, Any]]] | None = None,
    ocr_elapsed_s: float = 0.0,
) -> None:
    """Phase 2b: CPU alignment, hardened relational Gate-0, leaf audit & train JSONL build."""
    from document_ocr.hashing import sha256_bytes
    from document_ocr.spatial_inputs.paddle import pages_from_record, serialize, validate
    from document_ocr.synthesis.direct_layout.html_realizer import _format_date_surface
    from document_ocr.synthesis.direct_layout.post_ocr_align import (
        align_r35_target_to_ocr,
        audit_r35_verbatim_and_contradictions,
    )
    from document_ocr.synthesis.flow_v8.evidence_gate import audit_r35_post_ocr_evidence
    from document_ocr.training.tasks import get_training_task
    from scripts.run_pillar1_validation_batch import _audit_r35_leaf_matches

    del _format_date_surface  # Preflight verification that jinja2/html_realizer imports cleanly!
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    manifest_path = out_dir / "generated_manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Phase-1 manifest: {manifest_path}")
    gen_rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if pages_collected is None:
        raw_ocr_path = out_dir / "raw_ocr_pages.jsonl"
        if not raw_ocr_path.is_file():
            raise FileNotFoundError(f"Missing persisted raw OCR pages: {raw_ocr_path}")
        pages_collected = collections.defaultdict(dict)
        with raw_ocr_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                pg = row["page"]
                pages_collected[str(row["doc_id"])][int(pg["index"])] = pg

    print(
        f"[PHASE 2b GATE-0] Aligning & auditing {len(gen_rows)} docs from persisted OCR...",
        flush=True,
    )

    r35_task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")
    eval_shas, eval_bls = _load_protected_eval_hashes()
    seen_ids: set[str] = set()
    seen_shas: set[str] = set(eval_shas)
    seen_bls: set[str] = set(eval_bls)

    clean_records: list[dict[str, Any]] = []
    reject_reasons: collections.Counter[str] = collections.Counter()
    page_dist: collections.Counter[int] = collections.Counter()
    topo_dist: collections.Counter[str] = collections.Counter()
    style_dist: collections.Counter[str] = collections.Counter()
    scan_dist: collections.Counter[str] = collections.Counter()
    doc_type_dist: collections.Counter[str] = collections.Counter()
    carriers: set[str] = set()
    aligned_fields_total = 0
    exact_fields_total = 0

    for rec in gen_rows:
        if args.target_clean > 0 and len(clean_records) >= args.target_clean:
            break
        doc_id = rec["documentId"]
        p_map = pages_collected.get(doc_id, {})
        n_exp = len(rec["rendered_pages"])
        if len(p_map) != n_exp:
            reject_reasons["missing_ocr_pages"] += 1
            continue
        raw_pages = [p_map[i] for i in range(n_exp)]
        if any(not pg["regions"] for pg in raw_pages):
            reject_reasons["empty_ocr_page"] += 1
            continue

        try:
            pages_obj = pages_from_record({"pages": raw_pages})
            validate(pages_obj)
            joined = serialize(pages_obj, geometry="none")
        except Exception as exc:
            reject_reasons[f"invalid_paddle:{type(exc).__name__}"] += 1
            continue

        disjoint = rec.get("disjoint_verbatim_segments") or None
        aligned, align_rep = align_r35_target_to_ocr(
            rec["target"], pages_obj, disjoint_segments=disjoint
        )
        exact_fields_total += align_rep.exact_count
        aligned_fields_total += align_rep.aligned_count

        # Strict N/M witness check matching r37_acceptance.py
        if any(
            e.status == "unaligned"
            and ".marksAndNumbers[" in e.path
            and e.before.strip().upper() == "N/M"
            for e in align_rep.events
        ):
            reject_reasons["gate0_miss:unsupported_no_marks"] += 1
            continue

        failures = audit_r35_verbatim_and_contradictions(aligned, pages_obj)
        if failures:
            reject_reasons[f"gate0_verbatim:{failures[0].split('[')[0]}"] += 1
            continue

        evidence_failures = audit_r35_post_ocr_evidence(aligned, pages_obj)
        if evidence_failures:
            reject_reasons[f"gate0_evidence:{evidence_failures[0].split(':')[0]}"] += 1
            continue

        try:
            canonical_target = r35_task.canonicalize(aligned)
        except Exception as exc:
            reject_reasons[f"schema_invalid:{type(exc).__name__}"] += 1
            continue

        text_sha = sha256_bytes(joined.encode("utf-8"))
        candidate = {
            "documentId": doc_id,
            "sourceDocumentId": doc_id,
            "pages": raw_pages,
            "joinedRawText": joined,
            "joinedRawTextSha256": text_sha,
            "target": canonical_target,
        }
        leaf_audit = _audit_r35_leaf_matches(candidate)
        if leaf_audit["missed"]:
            first_miss = leaf_audit["missed"][0][0].split("[")[0]
            reject_reasons[f"gate0_leaf:{first_miss}"] += 1
            continue

        bl_no = str(canonical_target.get("billOfLadingNumber") or "").strip().upper()
        if doc_id in seen_ids:
            reject_reasons["dup_document_id"] += 1
            continue
        if text_sha in seen_shas:
            reject_reasons["dup_text_sha256"] += 1
            continue
        if bl_no and bl_no in seen_bls:
            reject_reasons["dup_bl_number"] += 1
            continue

        seen_ids.add(doc_id)
        seen_shas.add(text_sha)
        if bl_no:
            seen_bls.add(bl_no)

        clean_records.append(candidate)
        cmeta = rec.get("clerk_meta") or {}
        page_dist[len(raw_pages)] += 1
        topo_dist[str(cmeta.get("topology_mode", "unknown"))] += 1
        style_dist[str(cmeta.get("form_style", "unknown"))] += 1
        scan_dist[str(cmeta.get("scan_profile", "unknown"))] += 1
        doc_type_dist[str(canonical_target.get("documentType"))] += 1
        cname = (canonical_target.get("transport") or {}).get("carrierName")
        if cname:
            carriers.add(str(cname).strip().upper())

    train_jsonl = out_dir / "flow_v8_r35_train.jsonl"
    with train_jsonl.open("w", encoding="utf-8") as fh:
        for row in clean_records:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    visited = len(clean_records) + sum(reject_reasons.values())
    summary = {
        "train_jsonl": str(train_jsonl),
        "train_jsonl_sha256": _sha256_file(train_jsonl),
        "visited_docs": visited,
        "accepted_clean_docs": len(clean_records),
        "acceptance_rate": round(len(clean_records) / max(1, visited), 4),
        "unique_carriers": len(carriers),
        "page_distribution": {str(k): v for k, v in sorted(page_dist.items())},
        "topology_modes": dict(topo_dist),
        "form_styles": dict(style_dist),
        "scan_profiles": dict(scan_dist),
        "document_types": dict(doc_type_dist),
        "post_ocr_exact_fields": exact_fields_total,
        "post_ocr_aligned_fields": aligned_fields_total,
        "reject_reasons": dict(reject_reasons.most_common()),
        "ocr_elapsed_seconds": round(ocr_elapsed_s, 2),
        "total_phase2_seconds": round(ocr_elapsed_s + (time.perf_counter() - t0), 2),
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.cleanup_png and (out_dir / "png").is_dir():
        shutil.rmtree(out_dir / "png", ignore_errors=True)
    print(f"[PHASE 2 DONE] {json.dumps(summary, indent=2)}", flush=True)


def run_phase_ocr(args: argparse.Namespace) -> None:
    """Combined Phase 2 (OCR + Gate-0) with preflight Gate-0 import check & crash-safe OCR."""
    # Preflight Gate-0 imports BEFORE running a single minute of GPU OCR!
    from document_ocr.synthesis.direct_layout.html_realizer import _format_date_surface
    from document_ocr.training.tasks import get_training_task

    del _format_date_surface, get_training_task
    out_dir = Path(args.out_dir)
    manifest_path = out_dir / "generated_manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Phase-1 manifest: {manifest_path}")
    gen_rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pages_collected, ocr_elapsed_s = _run_ocr_stream_to_disk(out_dir, gen_rows, args)
    run_phase_gate0(args, pages_collected=pages_collected, ocr_elapsed_s=ocr_elapsed_s)


def main() -> None:
    parser = argparse.ArgumentParser(description="Flow V8 Stage 3 multi-page R35 dataset builder")
    parser.add_argument(
        "--phase", choices=["enrich", "generate", "ocr", "ocr-only", "gate0"], required=True
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-raw", type=int, default=48)
    parser.add_argument("--base-seed", type=int, default=800001)
    parser.add_argument("--flow-steps", type=int, default=24)
    parser.add_argument(
        "--mode-a-ratio",
        type=float,
        default=0.85,
        help="Fraction of packets from learned Mode A LM (remainder use Mode B compositional).",
    )
    parser.add_argument("--legal-page-rate", type=float, default=0.22)
    parser.add_argument("--gallery-limit", type=int, default=12)
    parser.add_argument("--gen-device", type=str, default="cuda")
    parser.add_argument("--topo-ckpt", type=Path, default=None)
    parser.add_argument("--flow-ckpt", type=Path, default=None)
    parser.add_argument("--compiled-dataset-dir", type=Path, default=None)
    parser.add_argument(
        "--linguistics-model",
        type=str,
        default="deepseek/deepseek-v4.1-flash-1214",
        help="OpenRouter model slug for coupled linguistic enrichment ('none' to disable).",
    )
    parser.add_argument("--linguistics-reasoning", type=str, default="medium")
    parser.add_argument("--linguistics-max-attempts", type=int, default=8)
    parser.add_argument("--linguistics-cache", type=Path, default=None)
    parser.add_argument("--linguistics-concurrency", type=int, default=24)
    parser.add_argument("--raster-workers", type=int, default=8)
    parser.add_argument("--target-clean", type=int, default=40)
    parser.add_argument("--ocr-workers", type=int, default=3)
    parser.add_argument("--device", type=str, default="gpu:0")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--cleanup-png", action="store_true")
    args = parser.parse_args()

    if args.phase == "enrich":
        run_phase_enrich(args)
    elif args.phase == "generate":
        run_phase_generate(args)
    elif args.phase == "ocr-only":
        run_phase_ocr_only(args)
    elif args.phase == "gate0":
        run_phase_gate0(args)
    else:
        run_phase_ocr(args)


if __name__ == "__main__":
    main()
