"""Plan, generate, audit, and export ~200 fresh R33 zero-container synthetic docs."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from document_ocr.atomic import atomic_publish_json, atomic_write_json
from document_ocr.hashing import canonical_json_sha256, sha256_file
from document_ocr.spatial_inputs.paddle_layout_jitter import PaddleLayoutJitterPolicy
from document_ocr.synthesis.curated_campaign import create_campaign
from document_ocr.synthesis.independent_preparation import inventory_sources, prepare_campaign
from document_ocr.synthesis.paddle_campaign import run as run_native_campaign

ROOT = Path(__file__).resolve().parents[2]
R32_WORK = ROOT / "artifacts/synthesis-campaigns/r32-20261128"
DEFAULT_WORK = ROOT / "artifacts/synthesis-campaigns/r33-zero-ctr-20261129"
BASE_SYNTH_CFG = ROOT / "configs/synthesis/mpci_bl_curated_v7_paddle.json"


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _pin(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve().relative_to(ROOT)), "sha256": sha256_file(path)}


def plan(work: Path, *, supplement_of: Path | None = None, seed: int = 2026112901) -> None:
    """Book balanced 0-container slots weighted toward under-represented parents."""

    cap = _read(R32_WORK / "capability-matrix.json")
    cfg = _read(BASE_SYNTH_CFG)

    already_accepted: Counter[str] = Counter()
    if supplement_of is not None:
        cr = _read(supplement_of / "candidate-render.json")
        for cid in cr["accepted"]:
            cand = _read(supplement_of / "sampling/candidates" / f"{cid}.json")
            already_accepted[cand["sourceDocumentId"]] += 1

    zero_parents = [
        (sid, data["prior"].get("records", 0), data["family"])
        for sid, data in sorted(cap.items())
        if data["prerequisite"] == "ready_source"
        and data.get("prior", {}).get("samplingEquipment") == 0
    ]
    if not zero_parents:
        raise RuntimeError("No ready_source zero-container parents found in capability-matrix")

    counts: dict[str, int] = {}
    assignments: list[dict[str, Any]] = []
    for sid, prior_n, family in zero_parents:
        if supplement_of is not None:
            # Target parents that got 0 in batch 1 (small cap=8 to minimize group-atomicity holds),
            # plus +4 on 5-draw parents to smoothly land ~200 total across all 19 parents.
            got = already_accepted[sid]
            if prior_n > 30:
                draws = 0
            elif got == 0:
                draws = 8 if prior_n <= 15 else 5
            elif got <= 5:
                draws = 4
            else:
                draws = 0
        else:
            if prior_n <= 5:
                draws = 17
            elif prior_n <= 15:
                draws = 10
            elif prior_n <= 30:
                draws = 5
            else:
                draws = 0
        if draws == 0:
            continue
        counts[sid] = draws
        for variant in range(1, draws + 1):
            assignments.append(
                {
                    "source": sid,
                    "variant": variant,
                    "cohort": "zero-container",
                    "shape": family,
                    "priorRecords": prior_n,
                }
            )

    source_ids = sorted(counts)
    cfg.update(
        seed=seed,
        source_ids=source_ids,
        variants_per_source=max(counts.values()),
        capabilities={s: cfg["capabilities"][s] for s in source_ids},
        concurrency=8,
        budget_usd=5.0,
        template_sampling={"samples": len(assignments), "source_counts": counts},
        output=str((work / "sampling").relative_to(ROOT)),
    )
    cfg["declared_packages"]["source_group_counts"] = {
        s: [1] * counts[s] for s in source_ids
    }
    work.mkdir(parents=True, exist_ok=True)
    atomic_publish_json(work / "slot-assignments.json", assignments)
    atomic_publish_json(work / "requested-config.json", cfg)
    print(
        f"Planned {len(assignments)} zero-container slots in {work.name} across "
        f"{len(source_ids)} parents (families={dict(Counter(a['shape'] for a in assignments))})"
    )


async def generate(work: Path) -> None:
    _load_dotenv()
    cfg = _read(work / "requested-config.json")
    ready = inventory_sources(ROOT, cfg)
    expected_slots = len(_read(work / "slot-assignments.json"))
    if ready["readySlots"] != expected_slots:
        raise RuntimeError(
            f"Zero-container slot mismatch: ready={ready['readySlots']} expected={expected_slots}"
        )

    prep_path = work / "preparation.json"
    if not prep_path.exists():
        prepared = await prepare_campaign(ROOT, cfg, **cfg["independent_preparation"])
        atomic_publish_json(prep_path, prepared)
    else:
        prepared = _read(prep_path)
    if not prepared["preparedConfig"]:
        raise RuntimeError("No eligible physical plans prepared for zero-container batch")
    ref = prepared["preparedConfig"]
    if sha256_file(ROOT / ref["path"]) != ref["sha256"]:
        raise RuntimeError("Prepared config hash mismatch")

    campaign = create_campaign(ROOT, _read(ROOT / ref["path"]))
    generated = await campaign.generate_all()
    atomic_write_json(work / "generation.json", generated)
    postal = await campaign.correct_postal_all()
    atomic_write_json(work / "postal.json", postal)
    result = campaign.render_all()
    atomic_write_json(work / "candidate-render.json", result)
    print(
        f"[{work.name}] candidate render finished: accepted={len(result['accepted'])}, "
        f"errors={len(result['errors'])}"
    )


async def propose_wording(work: Path) -> None:
    _load_dotenv()
    accepted = _read(work / "candidate-render.json")["accepted"]
    candidate_paths = [work / "sampling/candidates" / f"{cid}.json" for cid in accepted]
    receipt = await run_native_campaign(
        ROOT,
        _pin(R32_WORK / "catalog.json"),
        candidate_paths,
        work / "native-wording",
        action="propose-wording",
    )
    print(
        f"[{work.name}] wording proposals complete: total={len(receipt['results'])}, "
        f"failures={len(receipt['failures'])}, cost=${receipt['allAttemptCostUsd']}"
    )


def inspect_wording(work: Path) -> None:
    proposals = sorted((work / "native-wording").glob("syn*.json"))
    for path in proposals:
        obj = _read(path)
        print(f"  {path.stem}: {obj.get('values')}")
    digest = canonical_json_sha256([_pin(p) for p in proposals])
    print(f"proposals={len(proposals)} digest={digest}")


def approve_wording(work: Path, digest: str, reject: list[str]) -> None:
    proposals = sorted((work / "native-wording").glob("syn*.json"))
    actual = canonical_json_sha256([_pin(p) for p in proposals])
    if actual != digest:
        raise ValueError(f"Proposal digest mismatch: expected {digest}, found {actual}")
    reject_set = set(reject)
    if reject_set - {p.stem for p in proposals}:
        raise ValueError("Unknown rejected proposal ID")
    decision_path = work / "native-review-decision.json"
    atomic_publish_json(
        decision_path, {"proposalsDigest": actual, "reject": sorted(reject_set)}
    )
    (work / "reviewed-wording").mkdir(parents=True, exist_ok=True)
    for path in proposals:
        if path.stem in reject_set:
            continue
        obj = _read(path)
        atomic_publish_json(
            work / "reviewed-wording" / path.name,
            {**obj, "status": "REVIEWED", "review": _pin(decision_path)},
        )
    kept = len(proposals) - len(reject_set)
    print(f"[{work.name}] approved {kept} wording proposals (rejected {len(reject_set)})")


async def render_native(work: Path) -> None:
    accepted = _read(work / "candidate-render.json")["accepted"]
    decision_path = work / "native-review-decision.json"
    rejected = set(_read(decision_path)["reject"]) if decision_path.exists() else set()
    candidate_paths = [
        work / "sampling/candidates" / f"{cid}.json"
        for cid in accepted
        if cid not in rejected
    ]
    jitter = PaddleLayoutJitterPolicy()
    receipt = await run_native_campaign(
        ROOT,
        _pin(R32_WORK / "catalog.json"),
        candidate_paths,
        work / "native",
        action="render",
        wording_directory=work / "reviewed-wording",
        layout_jitter=jitter,
    )
    print(
        f"[{work.name}] native render with layout jitter complete: "
        f"rendered={len(receipt['results'])}, failures={len(receipt['failures'])}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "plan",
            "generate",
            "propose-wording",
            "inspect-wording",
            "approve-wording",
            "render",
        ],
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--supplement-of", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=2026112901)
    parser.add_argument("--digest", default="")
    parser.add_argument("--reject", nargs="*", default=[])
    args = parser.parse_args()
    work = args.work_dir.resolve()
    if args.action == "plan":
        plan(
            work,
            supplement_of=args.supplement_of.resolve() if args.supplement_of else None,
            seed=args.seed,
        )
    elif args.action == "generate":
        asyncio.run(generate(work))
    elif args.action == "propose-wording":
        asyncio.run(propose_wording(work))
    elif args.action == "inspect-wording":
        inspect_wording(work)
    elif args.action == "approve-wording":
        approve_wording(work, args.digest, args.reject)
    elif args.action == "render":
        asyncio.run(render_native(work))


if __name__ == "__main__":
    main()
