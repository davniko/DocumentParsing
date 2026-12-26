"""Generate the three layout-derived candidate branches of the updated R34 comparison.

Run as python -m scripts.r38_baseline.layout from the project root. Only verified
clean fits and the frozen runtime bank may enter this CLI. A pass here is not a
training release. The common collator, privacy and cross-arm checks follow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from document_ocr.spatial_inputs.paddle import pages_from_record, serialize
from document_ocr.synthesis.direct_layout.macro_layout.continuation_flow import (
    load_continuation_dit_checkpoint,
    sample_multipage_document_blueprints,
)
from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (
    _dit_slot_geom_slice,
    augment_around_blueprints,
    inpaint_dit_flow_blueprints,
    load_macro_dit_flow_checkpoint,
)
from document_ocr.synthesis.direct_layout.macro_layout.realizer import RealizationConfig
from document_ocr.synthesis.direct_layout.zone_mix import has_severe_box_collision
from scripts.build_r34_flow_inpaint_dataset import _S1_PIN_UPPER, _S2_PIN_LOWER, _S3_PIN_LOCAL
from scripts.r38_baseline.layout_audit import audit_build
from scripts.r38_baseline.layout_geometry import cover_hold, place
from scripts.r38_baseline.layout_sources import Bank, Request, pinned_mentions, qualified_pool
from scripts.r38_baseline.native_projection import task
from scripts.r38_baseline.native_render import digest, write
from scripts.r38_baseline.native_select import adjudicate
from scripts.r38_baseline.native_stage import check

# 159 shared geometries. Historical 40% lower / 35% upper / remainder local.
PLANS = {"local": 39, "upper": 56, "lower": 64, "edit": 115, "fresh": 361}
PINS = {"upper": _S1_PIN_UPPER, "lower": _S2_PIN_LOWER, "local": _S3_PIN_LOCAL}
# Bounded sampling uses the same retry limit as the historical realizer.
_MAX_TRIES = RealizationConfig().max_attempts_per_blueprint
_MODELS = (
    "trained/stage1-page0-dit/macro_layout_dit_flow.pt",
    "trained/stage2-continuation-dit/continuation_page_dit_flow.pt",
)


def _geometry(bp):
    return _dit_slot_geom_slice(bp.to_dit_flow_vector())


def _sample(bank, models, plan, batch, seed, prefix):
    p0, cont = models
    conditions = [req.condition for req in batch]
    parents = [bank.covers[req.source] for req in batch]
    edit_stats = None
    if plan in PINS:
        covers = inpaint_dit_flow_blueprints(
            p0,
            parents,
            pinned_slots=list(PINS[plan]),
            pin_cargo_columns=plan == "lower",
            conditions=conditions,
            n_per_seed=1,
            n_steps=24,
            cfg_scale=1.35,
            seed=seed,
            device="cpu",
            id_prefix=f"{prefix}_p0",
        )
    elif plan == "edit":
        covers, edit_stats = augment_around_blueprints(
            p0,
            parents,
            t_start=0.45,
            n_per_seed=1,
            conditions=conditions,
            cfg_scale=1.35,
            seed=seed,
            device="cpu",
            id_prefix=f"{prefix}_p0",
        )
    elif plan == "fresh":
        covers = None
    else:
        raise ValueError("unapproved layout plan")
    # Compiled forms have known page roles. Preserve those exact roles while
    # sampling all continuation positions autoregressively from the clean model.
    archetypes = [
        [item.condition.archetype for item in bank.following[req.source]] for req in batch
    ]
    documents = sample_multipage_document_blueprints(
        p0,
        cont,
        bank.prior,
        conditions,
        page0_blueprints=covers,
        explicit_archetypes_per_doc=archetypes,
        reference_p0_blueprints=list(bank.covers.values()),
        min_p0_l1_novelty=0.015,
        n_steps=24,
        p0_cfg_scale=1.45,
        cont_cfg_scale=1.45,
        seed=seed,
        device="cpu",
        id_prefix=prefix,
    )
    for req, doc, expected in zip(batch, documents, archetypes, strict=True):
        if req.condition != doc.page0.condition:
            raise ValueError("changed layout condition")
        if plan != "fresh" and doc.page0.source_document_id != req.source:
            raise ValueError("wrong layout seed")
        if [c.condition.archetype for c in doc.continuation_pages] != expected:
            raise ValueError("continuation plan changed")
    return documents, edit_stats


def _novelty(doc, parent, reference_geometry, plan):
    proposed = _geometry(doc.page0)
    distance = float(np.mean(np.abs(_geometry(parent) - proposed)))
    nearest = float(np.mean(np.abs(reference_geometry - proposed), axis=1).min())
    # The historical sampler accepts the final numerical solver attempt even
    # outside the intended band. Check the decoded proposal independently.
    hold = None
    if plan == "fresh" and nearest < 0.015:
        hold = "fresh_too_close"
    if plan == "edit" and not (0.008 <= distance <= 0.16):
        hold = "edit_out_of_band"
    pins = PINS.get(plan, ())
    differences = [
        k
        for k in pins
        if parent.fine_slots[k].present != doc.page0.fine_slots[k].present
        or parent.fine_slots[k].as_rect() != doc.page0.fine_slots[k].as_rect()
    ]
    # The learned proposal is advisory. The printed pins are always sourced
    # from the parent, including when the vector-to-geometry projector moved one.
    return {
        "nearestBankL1": nearest,
        "parentL1": distance,
        "proposalPinChanges": differences,
        "proposalCargoColumnsChanged": bool(doc.page0.cargo_columns != parent.cargo_columns),
    }, hold


def _lineage(req: Request, plan: str, prefix: str, sample: int):
    branch = "inpaint" if plan in PINS else plan
    return {
        "layoutBranch": branch,
        "pinPlan": plan if plan in PINS else None,
        "layoutId": f"{prefix}_{sample:05d}",
        "sourceDocumentId": req.source,
    }


def _check_member(row, pages, lineage, ordinal, audit):
    doc_id = f"{lineage['layoutId']}_fill{ordinal}"
    record = {
        **lineage,
        "documentId": doc_id,
        "parentDocumentId": row["documentId"],
        "pages": pages,
        "target": row["target"],
        "joinedRawText": row["joinedRawText"],
        "joinedRawTextSha256": row["joinedRawTextSha256"],
    }
    observed = pages_from_record(record)
    if serialize(observed, geometry="none") != row["joinedRawText"]:
        raise ValueError("replay OCR changed")
    if serialize(observed, geometry="centroid") == serialize(
        pages_from_record(row), geometry="centroid"
    ):
        return None, "unchanged_spatial_centroids"
    audit["severeOverlapPages"] = [p.index for p in observed if has_severe_box_collision(p)]
    audit["documentId"] = doc_id
    audit["joinedRawTextSha256"] = row["joinedRawTextSha256"]
    target = task().serialize_target(record["target"])
    audit["targetSha256"] = hashlib.sha256(target.encode()).hexdigest()
    diagnostics = check(record)
    unresolved, proofs = adjudicate(record, diagnostics, row["placementReview"])
    audit["proofs"] = proofs
    audit["unresolved"] = unresolved
    if unresolved:
        return None, "post_placement_gate"
    return record, None


def _evaluate(bank, reference_geometry, req, plan, doc, lineage, sample, seed):
    parent = bank.covers[req.source]
    proposal = [doc.page0, *doc.continuation_pages]
    source = [parent, *bank.following[req.source]]
    novelty, reason = _novelty(doc, parent, reference_geometry, plan)
    receipt = {
        **lineage,
        **novelty,
        "sampleIndex": sample,
        "seed": seed,
        "members": [v["documentId"] for v in req.members],
        "condition": req.condition.model_dump(),
        "audits": [],
    }
    candidates = []
    if not reason:
        pages = [[] for _ in req.members]
        receipt["audits"] = [
            {"parentDocumentId": row["documentId"], "pages": []} for row in req.members
        ]
        packets = [row["pages"] for row in req.members]
        for i, (old, new, *fills) in enumerate(zip(source, proposal, *packets, strict=True)):
            pins = PINS.get(plan, ()) if i == 0 else ()
            extra = tuple(pinned_mentions(row, pins) for row in req.members)
            for j, placed in enumerate(place(tuple(fills), old, new, pins, extra)):
                pages[j].append(placed.page)
                receipt["audits"][j]["pages"].append(placed.audit)
                if i == 0 and not reason:
                    reason = cover_hold(placed.audit, pins)
            if reason:
                break
        if not reason:
            for i, row in enumerate(req.members):
                result, reason = _check_member(row, pages[i], lineage, i, receipt["audits"][i])
                if reason:
                    break
                candidates.append(result)
    receipt["hold"] = reason
    # Atomic pair admission. A passing first member has no independent status.
    return ([] if reason else candidates), receipt


def _generate(bank, models, pool, seed, output, batch_size, limits=PLANS):
    before = time.monotonic()
    reference_geometry = np.stack([_geometry(b) for b in bank.covers.values()])
    count = Counter()
    trials = Counter()
    held = Counter()
    batches = []
    with ExitStack() as stack:

        def make(name):
            return stack.enter_context((output / f"{name}.jsonl").open("x", encoding="utf-8"))

        accepted, proposals, attempts = make("layout"), make("layouts"), make("attempts")
        # Process pairs while matching options remain. Rotate plans between
        # batches so a constrained source is not exhausted by a single channel.
        for phase in (True, False):
            active = [k for k in limits if (k in PINS) == phase]
            idle = Counter()
            while active:
                for plan in list(active):
                    if idle[plan] >= _MAX_TRIES:
                        active.remove(plan)
                        continue
                    remaining = limits[plan] - count[plan]
                    n = min(remaining, batch_size)
                    batch = []
                    for _ in range(n):
                        req = pool.draw(plan, phase)
                        if req is None:
                            break
                        batch.append(req)
                    if not batch:
                        active.remove(plan)
                        continue
                    # Disjoint from all progression seeds used by V4 later pages.
                    batch_seed = seed + len(batches) * 10000
                    prefix = f"r38_{plan}_{len(batches):05d}"
                    docs, stats = _sample(bank, models, plan, batch, batch_seed, prefix)
                    batches.append(
                        {
                            "prefix": prefix,
                            "plan": plan,
                            "seed": batch_seed,
                            "size": len(batch),
                            "editStats": stats,
                        }
                    )
                    start = count[plan]
                    for i, (req, doc) in enumerate(zip(batch, docs, strict=True)):
                        lineage = _lineage(req, plan, prefix, i)
                        values, receipt = _evaluate(
                            bank,
                            reference_geometry,
                            req,
                            plan,
                            doc,
                            lineage,
                            i,
                            batch_seed,
                        )
                        write(attempts, receipt)
                        trials[plan] += 1
                        pool.close(req, plan, bool(values))
                        if values:
                            write(
                                proposals,
                                {
                                    **lineage,
                                    "proposal": [
                                        b.model_dump(mode="json")
                                        for b in (doc.page0, *doc.continuation_pages)
                                    ],
                                },
                            )
                            for item in values:
                                write(accepted, item)
                            count[plan] += 1
                        else:
                            held[plan + "/" + receipt["hold"]] += 1
                    idle[plan] = idle[plan] + 1 if count[plan] == start else 0
                    print(
                        plan,
                        count[plan],
                        "/",
                        limits[plan],
                        "layouts,",
                        pool.remaining(),
                        "unused replays",
                        round(time.monotonic() - before, 2),
                        "s",
                        flush=True,
                    )
                    if count[plan] == limits[plan]:
                        active.remove(plan)
    with (output / "dispositions.jsonl").open("x", encoding="utf-8") as file:
        for k, v in pool.dispositions.items():
            write(file, {"parentDocumentId": k, "outcome": v})
    return {
        "layoutCounts": {k: count[k] for k in limits},
        "requestedLayouts": limits,
        "rows": sum(v * (2 if k in PINS else 1) for k, v in count.items()),
        "attempts": dict(trials),
        "heldLayouts": dict(held),
        "replayDispositions": dict(Counter(pool.dispositions.values())),
        "batches": batches,
        "seconds": time.monotonic() - before,
        "sourceParents": len(pool.used),
        "peakKiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("register", "donors", "ancestry", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--batch-size", type=int, default=64)
    # Three CPU threads gave the shortest 32-document proposal sweep.
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.threads <= 0:
        raise ValueError("positive batch size and thread count required")
    torch.set_num_threads(args.threads)
    from scripts.r38_baseline.ancestry import verify_fit

    fit = verify_fit(args.ancestry)
    bank = Bank.load(args.register, Path("artifacts/macro-layout-flow-v4"))
    manifest = json.loads((args.ancestry / "dataset/manifest.json").read_bytes())
    if set(bank.covers).intersection(manifest["val_ids"]):
        raise ValueError("generator validation overlap")
    files = [args.register, args.donors / "manifest.json", args.ancestry / "trained/fit.json"]
    pins = {str(f): digest(f) for f in files}
    components = [
        *Path("scripts/r38_baseline").glob("layout*.py"),
        *Path("scripts/r38_baseline").glob("native*.py"),
        Path("scripts/build_r34_flow_inpaint_dataset.py"),
        Path("scripts/r38_baseline/ancestry.py"),
    ]
    code = {str(p): digest(p) for p in sorted(components)}
    models = []
    for rel, loader in zip(
        _MODELS, (load_macro_dit_flow_checkpoint, load_continuation_dit_checkpoint), strict=True
    ):
        path = args.ancestry / rel
        if fit["outputs"][rel] != digest(path):
            raise ValueError("layout fit changed")
        models.append(loader(path, device="cpu"))
    pool = qualified_pool(bank, args.donors, args.seed)
    args.output.mkdir(mode=0o700)
    summary = _generate(bank, models, pool, args.seed, args.output, args.batch_size)
    review = audit_build(bank, args.donors, args.output, PINS)
    if Counter(review["layoutCounts"]) != Counter(summary["layoutCounts"]):
        raise ValueError("written counts differ from generator")
    if pins != {str(f): digest(f) for f in files}:
        raise ValueError("build inputs changed")
    if any(digest(Path(path)) != pin for path, pin in code.items()):
        raise ValueError("layout or evidence code changed during generation")
    summary.update(
        inputs=pins,
        code=code,
        seed=args.seed,
        batchSize=args.batch_size,
        threads=args.threads,
        readback=review,
        outputs={p.name: digest(p) for p in sorted(args.output.glob("*.jsonl"))},
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if summary["layoutCounts"] != PLANS:
        raise SystemExit("Layout quota shortfall. See summary and rejected attempt ledger.")


if __name__ == "__main__":
    main()
