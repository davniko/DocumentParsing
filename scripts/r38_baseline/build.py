"""Audit and assemble the single pre-registered donor comparison. No training.

Run from the project root. Supply private register, direct, donor, ancestry
and layout directories. The build never drops or replaces failed samples.
Only a folder containing a verified manifest is a completed build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from document_ocr.training.config import parse_training_config
from document_ocr.training.data import inspect_dataset
from document_ocr.training.prompting import load_prompt
from scripts.r38_baseline.direct import certify, fingerprint, reconstruct
from scripts.r38_baseline.layout import PINS, PLANS
from scripts.r38_baseline.layout_audit import audit_build
from scripts.r38_baseline.layout_sources import Bank
from scripts.r38_baseline.native_projection import compact, task
from scripts.r38_baseline.native_render import digest, rows
from scripts.r38_baseline.native_select import adjudicate
from scripts.r38_baseline.native_stage import check
from scripts.r38_baseline.preflight import _CONFIG, _PINS, _training_yaml, audit_file

QUOTA = {"direct": 53, "native": 641, "fresh": 361, "inpaint": 318, "edit": 115}
# The decisions, supporting annotations, split packets and historical inputs
# are frozen data, like the source manifests in layout_sources and preflight.
_DIRECT = "05f7d0f14a83f95b546c3dc10d742936be43fdfaca56e31e4d57b1ebc6398e5a"
_SELECTION = "91ca7cd4e455ecd39780649f52d7c1f846c27aba92dcd5be8fd89d694b4b5921"
_SPLITS = "93e1a0d5e767fb7e91959e1022f6a9c68c2d49c1f5ccb6f449137ab5dd8000cd"
_DONORS = "14cd05c1a8852af1511027c6f5719c7ad7f200ceea170d57616bb43581739fd8"
_LAYOUT = "aaa60424dbe8cf1e66356bea2ab3413639cf6ece0fccbd59df0bd9f6fc314abc"
_FIELDS = (
    "documentId",
    "sourceDocumentId",
    "joinedRawText",
    "joinedRawTextSha256",
    "pages",
    "target",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(path, expected):
    require(not path.is_symlink() and digest(path) == expected, f"input drift in {path.name}")


def _records(path, key):
    result = {}
    for record in rows(path):
        value = record[key]
        require(value and value not in result, f"invalid identifier in {path.name}")
        result[value] = record
    return result


def reviewed(direct, selection):
    table = direct / "inputs.sha256"
    verify(table, _DIRECT)
    for line in table.read_text().splitlines():
        sha, name = line.split()
        verify(direct / name, sha)
    tables = (
        "observed",
        "resolved",
        "proofs",
        "adjudicated",
        "reference",
        "physical",
        "decisions",
        "proof",
        "direct",
    )
    streams = [rows(direct / f"{t}.jsonl") for t in tables]
    for index, data in enumerate(zip(selection, *streams, strict=True)):
        source, *ledgers, decision, receipt, reference = data
        row, audit = reconstruct(
            *ledgers, allocation_levels={int(i): n for i, n in receipt["allocationLevels"].items()}
        )
        require(
            index == decision["index"] == receipt["index"]
            and row["documentId"] == source["documentId"]
            and row["sourceDocumentId"] == source["sourceDocumentId"],
            "direct register changed",
        )
        require(reference == row and audit == receipt, "direct re-audit required")
        certify(row, audit, decision)
        yield row


def verify_registers(registers, ancestry):
    panel = registers / "fenced53.jsonl"
    eval_register = ancestry / "sensitivity.jsonl"
    verify(panel, _SELECTION)
    verify(eval_register, _SPLITS)
    selected = list(rows(panel))
    bank = _records(registers / "fenced200.jsonl", "documentId")
    protected = _records(eval_register, "documentId")
    require(len(bank) == 200 and len(protected) == 149 and len(selected) == 53, "register sizes")
    for r in selected:
        require(bank[r["documentId"]] == r, "direct/parent metadata differ")
    # The registered experiment deliberately includes shared *forms* across
    # distinct shipments. Only known-form rows may have that relationship.
    families = Counter(r["isolation_group_id"] for r in bank.values())
    shared = {r["isolation_group_id"] for r in protected.values()}
    require(
        all(
            r["lane"] == "known_form" or r["isolation_group_id"] not in shared
            for r in bank.values()
        ),
        "unregistered form exposure",
    )
    require(
        all(
            r["runtime_bank_family_proxy"] == families[r["isolation_group_id"]]
            for r in protected.values()
        ),
        "form exposure drift",
    )
    for key in ("documentId", "sourceDocumentId", "split_group_id"):
        require(
            {r[key] for r in bank.values()}.isdisjoint(r[key] for r in protected.values()),
            f"protected {key}",
        )
    require(
        not any(
            r[k]
            for r in protected.values()
            for k in ("geometry_train_linked", "geometry_validation_linked", "runtime_bank_linked")
        ),
        "upstream link",
    )
    return selected, bank, protected


def _layout_receipts(layout, donors, ancestry, registers):
    verify(layout / "summary.json", _LAYOUT)
    report = json.loads((layout / "summary.json").read_bytes())
    require(report["layoutCounts"] == PLANS and report["rows"] == 794, "wrong layout plan")
    require(
        (report["seed"], report["batchSize"], report["threads"]) == (20261226, 64, 3),
        "unregistered sampling configuration",
    )
    for path, sha in report["code"].items():
        verify(Path(path), sha)
    expected = [
        registers / "fenced200.jsonl",
        donors / "manifest.json",
        ancestry / "trained/fit.json",
    ]
    require(report["inputs"] == {str(p): digest(p) for p in expected}, "layout input provenance")
    for key in ("layout", "attempts", "layouts", "dispositions"):
        filename = f"{key}.jsonl"
        verify(layout / filename, report["outputs"][filename])
    approvals = {}
    for a in rows(layout / "attempts.jsonl"):
        if a["hold"] is not None:
            continue
        for parent, check_result in zip(a["members"], a["audits"], strict=True):
            doc = check_result["documentId"]
            require(
                doc not in approvals
                and check_result["parentDocumentId"] == parent
                and not check_result["unresolved"],
                "missing layout approval",
            )
            approvals[doc] = (a["layoutId"], check_result)
    require(len(approvals) == 794, "incomplete layout ledger")
    return approvals


def eligible(donors):
    verify(donors / "manifest.json", _DONORS)
    manifest = json.loads((donors / "manifest.json").read_bytes())
    for name in ("decisions", "native", "reserve", "pool"):
        filename = name + ".jsonl"
        verify(donors / filename, manifest["files"][filename])
    decisions = _records(donors / "decisions.jsonl", "documentId")
    approved = {k: v for k, v in decisions.items() if "allocation" in v}
    counts = Counter(v["allocation"] for v in approved.values())
    require(
        counts.keys() == {"native", "reserve"}
        and counts["native"] == 641
        and counts["reserve"] >= 794
        and len(approved) == manifest["summary"]["accepted"],
        "not enough replays",
    )
    require(
        all(
            v["allocation"] in ("native", "reserve")
            and not v["remaining"]
            and k not in manifest["exclusions"]
            and not v["reflowConflicts"]
            for k, v in approved.items()
        ),
        "unresolved replay",
    )
    return approved


def _validate_replay(row, decision, allocation, *, placed=None):
    target = task().serialize_target(row["target"])
    require(
        decision["allocation"] == allocation
        and row["sourceDocumentId"] == decision["sourceDocumentId"]
        and hashlib.sha256(target.encode()).hexdigest() == decision["targetSha256"]
        and row["joinedRawTextSha256"] == decision["joinedRawTextSha256"],
        "unapproved replay",
    )
    findings = check(row)
    unresolved, receipts = adjudicate(row, findings, decision.get("placementReview"))
    require(not unresolved, f"replay gate drift on {row['documentId']}")
    # Moving a line can change which spatial witness supports it. Compare
    # to the evidence recorded for that exact placement.
    if allocation == "native":
        require(
            placed is None
            and findings == decision["diagnostics"]
            and receipts == decision["receipts"],
            "replay evidence changed",
        )
    else:
        require(
            placed is not None
            and placed["parentDocumentId"] == decision["documentId"] == row["parentDocumentId"]
            and placed["targetSha256"] == decision["targetSha256"]
            and placed["joinedRawTextSha256"] == decision["joinedRawTextSha256"]
            and placed["proofs"] == receipts,
            "placement evidence changed",
        )


def records(selected, direct, donors, layout, approvals):
    decisions = eligible(donors)
    for r in reviewed(direct, selected):
        yield "direct", r
    for r in rows(donors / "native.jsonl"):
        _validate_replay(r, decisions.pop(r["documentId"]), "native")
        yield "native", r
    for r in rows(layout / "layout.jsonl"):
        member = r["parentDocumentId"]
        layout_id, evidence = approvals.pop(r["documentId"])
        require(layout_id == r["layoutId"], "unapproved layout")
        _validate_replay(r, decisions.pop(member), "reserve", placed=evidence)
        yield r["layoutBranch"], r
    require(
        not approvals and all(v["allocation"] == "reserve" for v in decisions.values()),
        "missing replay",
    )


def _shipment_keys(target, *, training=False):
    # A missing bill is allowed in the frozen Ext references. Never infer
    # one, or skip its equipment, booking, hash and shipment-group checks.
    result = set()
    number = target.get("billOfLadingNumber")
    if number:
        result.add(("bill", compact(number)))
    require(not training or bool(number and compact(number)), "missing training bill")
    if target.get("bookingNumber"):
        result.add(("booking", compact(target["bookingNumber"])))
    for row in target.get("containerInformation", []):
        result.add(("equipment", compact(row["equipmentIdentifier"])))
    return result


def _write_mix(entries, bank, output):
    # The per-record permutation is independent of targets, eligibility scores and ordering.
    indexes = []
    counts = Counter()
    packet = output / "train.jsonl"
    parents = Counter()
    all_keys = set()
    seen = set()
    with (output / "packets.tmp").open("x+b") as spool:
        for branch, r in entries:
            src = bank[r["sourceDocumentId"]]
            parent = r.get("parentDocumentId", r["documentId"])
            require(parent not in seen and branch in QUOTA, "reused shipment or wrong branch")
            seen.add(parent)
            parents[r["sourceDocumentId"]] += 1
            counts[branch] += 1
            key = fingerprint(["r38-donor-refresh", r["documentId"]])
            data = {k: r[k] for k in _FIELDS}
            offset = spool.tell()
            encoded = (
                json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
            ).encode()
            spool.write(encoded)
            lineage = dict(
                documentId=r["documentId"],
                sourceDocumentId=r["sourceDocumentId"],
                branch=branch,
                shipmentGroup=src["split_group_id"],
                contentSource=parent,
                layout=r.get("layoutId"),
                pin=r.get("pinPlan"),
                rowSha256=hashlib.sha256(encoded).hexdigest(),
            )
            indexes.append((key, offset, len(encoded), lineage))
            all_keys.update(_shipment_keys(data["target"], training=True))
        require(counts == QUOTA, "branch quotas")
        with (
            packet.open("xb") as out,
            (output / "lineage.jsonl").open("x", encoding="utf-8") as provenance,
        ):
            for _, offset, size, lineage in sorted(indexes):
                spool.seek(offset)
                raw = spool.read(size)
                require(
                    len(raw) == size and hashlib.sha256(raw).hexdigest() == lineage["rowSha256"],
                    "spool drift",
                )
                out.write(raw)
                print(json.dumps(lineage, sort_keys=True), file=provenance)
    (output / "packets.tmp").unlink()
    return (
        packet,
        all_keys,
        dict(counts=counts, parents=len(parents), maxPerParent=max(parents.values())),
    )


def _audit_splits(root, packet, output, keys, protected):
    summary = audit_file(project_root=root, source=packet, output=output / "audit")
    require(summary["allEligible"] and summary["records"] == 1488, "training transport hold")
    verify(root / _CONFIG, _PINS[_CONFIG])
    config_text = _training_yaml(
        parse_training_config((root / _CONFIG).read_text()),
        packet.resolve(),
        summary["sourceSha256"],
        summary["records"],
    )
    config = parse_training_config(config_text)
    prompt = load_prompt(root, config.prompt, task())
    splits, inspection = inspect_dataset(
        project_root=root, config=config, prompt=prompt, task=task()
    )
    require(
        inspection.split_records == dict(train=1488, validation=60, test=89), "trainer split sizes"
    )
    for normalized, submitted in zip(splits["train"], rows(packet), strict=True):
        require(
            normalized.document_id == submitted["documentId"]
            and normalized.input_sha256 == submitted["joinedRawTextSha256"]
            and normalized.target_text == task().serialize_target(submitted["target"])
            and json.loads(normalized.pages_json) == submitted["pages"],
            "training loader changed observation",
        )
    hashes = {r.input_sha256 for r in splits["train"]}
    expected = set(protected)
    for split, panel in [("validation", "validation-r35"), ("test", "validation-ext-r35")]:
        for i, r in enumerate(splits[split]):
            ref = protected[r.document_id]
            require(
                ref["panel"] == panel and ref["row_index"] == i and r.input_sha256 not in hashes,
                "protected observation",
            )
            require(
                keys.isdisjoint(_shipment_keys(json.loads(r.target_text))),
                "cross-split business key",
            )
            expected.remove(r.document_id)
    require(not expected, "evaluation coverage")
    with (output / "audit/training.yaml").open("x", encoding="utf-8") as file:
        file.write(config_text)
    return asdict(inspection)


def build(root, registers, direct, donors, layout, ancestry, output):
    from scripts.r38_baseline.ancestry import verify_fit

    start = time.perf_counter()
    verify_fit(ancestry)
    bank = Bank.load(registers / "fenced200.jsonl", root / "artifacts/macro-layout-flow-v4")
    selected, sources, protected = verify_registers(registers, ancestry)
    approvals = _layout_receipts(layout, donors, ancestry, registers)
    layout_report = audit_build(bank, donors, layout, PINS)
    require(
        layout_report["layoutCounts"] == PLANS and layout_report["inpaintPairs"] == 159,
        "physical plan",
    )
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    packet, keys, summary = _write_mix(
        records(selected, direct, donors, layout, approvals), sources, output
    )
    inspection = _audit_splits(root, packet, output, keys, protected)
    report = dict(
        summary=summary,
        geometry=layout_report,
        inspection=inspection,
        files={
            str(f.relative_to(output)): digest(f) for f in sorted(output.rglob("*")) if f.is_file()
        },
        inputs={
            str(p): digest(p)
            for p in (
                registers / "fenced200.jsonl",
                registers / "fenced53.jsonl",
                direct / "inputs.sha256",
                donors / "manifest.json",
                layout / "summary.json",
                ancestry / "trained/fit.json",
                ancestry / "sensitivity.jsonl",
            )
        },
        elapsedSeconds=time.perf_counter() - start,
        peakKiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (output / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registers", "direct", "donors", "layout", "ancestry", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(build(Path.cwd(), **vars(args)))


if __name__ == "__main__":
    main()
