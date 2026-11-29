"""Native wording/readback stages for a booked R32 batch; proposals never self-approve."""

import argparse
import asyncio
from collections import Counter
from pathlib import Path

from document_ocr.atomic import atomic_publish_json
from document_ocr.hashing import canonical_json_sha256, sha256_file
from document_ocr.label_schemas.bill_of_lading_r32 import project_printed_target
from document_ocr.spatial_inputs.paddle import pages_from_record, serialize, validate
from document_ocr.synthesis.paddle_campaign import run
from document_ocr.synthesis.paddle_templates import PaddleTemplateCatalog
from document_ocr.synthesis.paddle_validation import check_synthetic_relations
from document_ocr.synthesis.party_boundary_contrast import BoundaryContrast
from document_ocr.training.tasks import get_training_task
from scripts.analysis.r31_boundary_quality import boundary_readback
from scripts.synthesis.r32_pilot import ROOT, WORK, read


def pin(path):
    return {"path": str(path.resolve().relative_to(ROOT)), "sha256": sha256_file(path)}


def candidates(d):
    ids = read(d / "candidate-render.json")["accepted"]
    return [d / "sampling/candidates" / (i + ".json") for i in ids]


def native(d, action):
    pp = candidates(d)
    if action == "render":
        rejected = read(d / "native-review-decision.json")["reject"]
        pp = [p for p in pp if p.stem not in rejected]
    asyncio.run(
        run(
            ROOT,
            pin(WORK / "catalog.json"),
            pp,
            d / ("native" if action == "render" else "native-wording"),
            action=action,
            wording_directory=d / "reviewed-wording",
        )
    )


def approve(d, approved_hash, reject):
    proposals = sorted((d / "native-wording").glob("syn*.json"))
    if canonical_json_sha256([pin(p) for p in proposals]) != approved_hash:
        raise ValueError("decision does not cover this exact set of personally reviewed proposals")
    if set(reject) - {p.stem for p in proposals}:
        raise ValueError("unknown rejected proposal")
    f = d / "native-review-decision.json"
    atomic_publish_json(f, {"proposalsDigest": approved_hash, "reject": sorted(reject)})
    for p in proposals:
        if p.stem not in reject:
            obj = read(p)
            atomic_publish_json(
                d / "reviewed-wording" / p.name, {**obj, "status": "REVIEWED", "review": pin(f)}
            )


def inspect(d):
    props = sorted((d / "native-wording").glob("syn*.json"))
    for p in props:
        v = read(p)
        print(p.stem, v["values"])
    print("digest", canonical_json_sha256([pin(p) for p in props]))


def readback(d):
    task = get_training_task("bill_of_lading_extraction_r32_reduced_direct")
    cat = PaddleTemplateCatalog(ROOT, pin(WORK / "catalog.json"))
    slots = {(s["source"], s["variant"]): s for s in read(d / "slot-assignments.json")}
    out = []
    for p in sorted((d / "native").glob("syn*.json")):
        n = read(p)
        cp = d / "sampling/candidates" / p.name
        tpl, _, _, c = cat.shipment(cp)
        sid = c["sourceDocumentId"]
        s = slots[sid, c["variant"]]
        pp = pages_from_record(n)
        validate(pp)
        if any(
            serialize(pp, geometry=m) != n[k]
            for m, k in (
                ("none", "joinedRawText"),
                ("bbox", "bboxText"),
                ("centroid", "positionedText"),
            )
        ):
            raise ValueError("native view replay differs")
        target = project_printed_target(n["target"])
        task.canonicalize(target)
        check_synthetic_relations(target)
        (g,) = target["goodsItemDetails"]
        eq = target.get("containerInformation", [])
        pl = g.get("splitGoodsPlacement", [])
        public = g["numberAndTypeOfPackages"]
        quantities = sum("packageQuantity" in x for x in pl)
        sealed = sum(bool(e.get("sealNumbers")) for e in eq)
        v = c["scenario"]["provenance"]
        rec = {
            "id": p.stem,
            "parent": sid,
            "variant": c["variant"],
            "cohort": s["cohort"],
            "shape": s["shape"],
            "equipment": len(eq),
            "sealed": sealed,
            "quantified": quantities,
            "placements": len(pl),
            "publicGroups": len(public),
            "distinctCategories": len({x["typeCategory"] for x in public}),
            "packageProjection": v.get("declaredPackageContract", {}).get("projection"),
            "privatePackingRelation": v["freshPrivatePacking"]["relation"],
            "dg": bool(g.get("dangerousGoods")),
            "thermal": any("temperatureSetpoint" in e for e in eq),
            "candidate": pin(cp),
            "rendered": pin(p),
        }
        if s["cohort"] == "boundary":
            b = boundary_readback(n, c, tpl["overlay"])
            hits = [
                {
                    "role": b0["path"],
                    "name": b0["name"],
                    "address": b0["address"],
                    "kind": o["kind"],
                    "line": o["boundary"]["text"],
                }
                for b0 in b
                for o in b0["occurrences"]
            ]
            rec["observedBoundaries"] = hits
            if "contrast" in s:
                spec = s["contrast"]
                prop = BoundaryContrast.model_validate(
                    {k: spec[k] for k in ("side", "word", "key")}
                )
                rec["contrast"] = spec
                rec["contrastWitness"] = next(
                    (
                        h
                        for h in hits
                        if h["role"] == spec["role"]
                        and h["kind"].endswith("_shared")
                        and prop.observed(h["name" if prop.side == "name_end" else "address"])
                    ),
                    None,
                )
        out.append(rec)
    atomic_publish_json(d / "cohort-readback.json", out)
    print(
        len(out),
        dict(Counter(x["cohort"] for x in out)),
        sum(bool(x.get("contrastWitness")) for x in out),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["propose-wording", "inspect", "approve", "render", "readback"]
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("--digest", default="")
    parser.add_argument("--reject", nargs="*", default=[])
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.action == "inspect":
        inspect(directory)
    elif args.action == "approve":
        approve(directory, args.digest, args.reject)
    elif args.action == "readback":
        readback(directory)
    else:
        native(directory, args.action)
