"""Publish source lists for R37 annotation. Never emits trainer examples."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

from scripts.r37_quality import observations, scope
from scripts.r37_rebuild.local import ROOT, lines, verified
from scripts.r37_rebuild.triage import address, digest, key_index, unique_sources
from scripts.r37_rebuild.verify import require
from scripts.r37_selection import policy

OUT = ROOT / "selection"
READINGS = ROOT / "selection_readings"
QUALITY_HASH = "1c307c294bbbbbeca19add82733a590a4a9c583fabb63c8a7651be4c6882260e"
REVIEW_HASH = "2752d29edfc1c16052af4319783a25c4109bd605bb57ea4c2fcb67da180d8ef3"
LEDGER = Path("artifacts/r37-structure-20261220/ledger/groups.json")
LEDGER_HASH = "34144fa8e1fba49c5bf19b7a351bebec3c8e4e2f49304531df2f2b14db6eecda"
INVENTORY = "intake/reference_and_candidate_pages.jsonl"
OBSERVATIONS = "observations/manifest.jsonl"
PINS = {
    "local/manifest.jsonl": "3b97eb9263b3890d8994d3c8741b1f91e621b6c98910ffe2f90202365ee6c652",
    "upstream/manifest.jsonl": "6a86e6319fc52f827d13daf98787e8f68be9dc0c138a9e879a05e69903761012",
    "baseline/manifest.jsonl": "a4ce24bbaacefdc096b785eaf27997e3872baf58ca3dfb3cb9010431bc993746",
    INVENTORY: "1ff3e6f86e48bd82723cedaf156f55016cd4cfb8343dc91fcf68fc34640e2010",
    OBSERVATIONS: "5d6e8956ac9d19eec32cbe852c56851fc57b3d68d2dc848fcf7bf77d7eeeb76f",
}


def source_table(name):
    return scope.load(ROOT / name, PINS[name])


def load_inputs():
    q = json.loads(verified(scope.OUTPUT / "summary.json", QUALITY_HASH))
    tables = {
        Path(name).stem: scope.load(scope.OUTPUT / name, pin) for name, pin in q["files"].items()
    }
    reviews = sorted((f.name, digest(f)) for f in READINGS.glob("*.jsonl"))
    require(hashlib.sha256(lines(reviews)).hexdigest() == REVIEW_HASH, "Changed selection reviews")
    data = {Path(name).stem: scope.load(READINGS / name, pin) for name, pin in reviews}
    return tables, data


def group_id(group):
    return group["group_id"] if group else None


def resolve_bills(bills, notes, groups, baseline, ledger):
    for k, r in sorted(bills.items()):
        s, i = k
        group = groups.get(s)
        use, reason = policy.disposition(r, notes, group)
        history = baseline.get(s)
        if history:
            require(history["split"] == r["split"], "Historical split changed")
            staged = "pdf_" + history["staged_sha256"]
            exposure = ledger[staged]["r34"] if staged in ledger else None
            require(
                (exposure is not None) == (history["cohort"] == "core"), "Exposure coverage changed"
            )
        else:
            require(r["split"] == "expansion", "Missing historical source")
            exposure = None
        detail = {
            name: notes[name][k]
            for name in ("partial", "supplement", "split", "integrity", "provenance")
            if k in notes[name]
        }
        if reason == "rendered_face_only":
            detail["parser"] = notes["parser"]["parser"]
        yield dict(
            sha256=s,
            page_index=i,
            split=r["split"],
            use=use,
            basis=reason,
            prior_queue=r["queue"],
            concerns=r["concerns"],
            review=detail,
            group_id=group_id(group),
            family_group_id=history["family_group_id"] if history else None,
            legacy_source_grade=history["label_source"] if history else None,
            r34_source_exposure=exposure,
            complete_document_verified=False,
            training_approved=False,
        )


def page_record(p, split, use, role, owner, group, rule):
    require(p["nonblank_lines"] > 0 and not p["training_approved"], "Empty or pre-approved page")
    return dict(
        sha256=p["sha256"],
        page_index=p["page_index"],
        owner=owner,
        split=split,
        use=use,
        group_id=group_id(group),
        role=role,
        role_review=rule,
        page_sha256=p["page_sha256"],
        raster_sha256=p["raster_sha256"],
        original_raster_sha256=p.get("input_raster_sha256", p["raster_sha256"]),
        clockwise_degrees=p["clockwise_degrees"],
        nonblank_lines=p["nonblank_lines"],
        training_approved=False,
    )


def pages_for_bills(records, bills, pages, notes, groups):
    for row in records:
        k = address(row)
        row["occurrences"] = []
        if row["use"] == "exclude":
            continue
        for m in bills[k]["members"]:
            a = address(m)
            p = pages[a]
            require(
                p["owner"] == list(k)
                and p["queue"] == row["prior_queue"]
                and all(p[name] == value for name, value in m.items())
                and row["group_id"] == group_id(groups.get(a[0])),
                "Detached member or rider relationship",
            )
            change = notes["roles"].get(a)
            role = change["role"] if change else p["role"]
            page = page_record(p, row["split"], row["use"], role, list(k), groups.get(a[0]), change)
            row["occurrences"].append(page)
            yield page


def references(notes, groups, sources, pages):
    prior = key_index(source_table(OBSERVATIONS))
    for s, reference in sorted(notes["structural"].items()):
        split = sources[s]["cohort"] if reference["origin"] == "historical" else "expansion"
        group = groups.get(s)
        chosen = reference["usable_indices"]
        require(
            not chosen
            or (
                split != "val"
                and not policy.blocked(split, group)
                and sources[s]["cohort"] not in policy.CONTROLS
            ),
            "Protected structural reference",
        )
        occurrences = []
        for i in chosen:
            k = (s, i)
            if k not in pages:
                pages[k] = observations.expansion_page(prior[k])
            p = pages[k]
            require(p["source_path"] == sources[s]["path"], "Reference file mismatch")
            occurrences.append(page_record(p, split, "fixed", "reference", None, group, None))
        yield dict(
            reference,
            split=split,
            group_id=group_id(group),
            occurrences=occurrences,
            training_approved=False,
        )


def work_pages(occurrences, pages):
    """Only primary artwork gets an observation address. Repeats retain their positions."""
    for x in occurrences:
        if x["artwork"] != "primary":
            continue
        p = pages[address(x)]
        raster_only = bool(p.get("parser_holds"))
        yield dict(
            x,
            raster_only=raster_only,
            source_path=None if raster_only else p["source_path"],
            archive=p["archive"],
            path=p["path"],
            raster_path=p["raster_path"],
        )


def verify_lists(records, refs, work, sources, groups):
    faces = key_index(records)
    selected = key_index(work)
    occurrences = key_index(o for r in [*records, *refs] for o in r["occurrences"])
    expected = {k for k, o in occurrences.items() if o["artwork"] == "primary"}
    require(
        selected.keys() == expected
        and len({p["raster_sha256"] for p in work}) == len(work)
        and len({p["original_pixel_sha256"] for p in work}) == len(work),
        "Lost or repeated artwork",
    )
    for k, r in faces.items():
        use = r["use"]
        require(
            use in {"bill", "local", "fixed", "exclude"}
            and r["training_approved"] is False
            and r["complete_document_verified"] is False,
            "Invalid annotation status",
        )
        if use == "exclude":
            require(not r["occurrences"], "Excluded bill supplied pages")
            continue
        require(
            k in selected and selected[k]["role"] == "F" and selected[k]["owner"] == list(k),
            "Missing primary face",
        )
    for k, p in selected.items():
        s, i = k
        expected_split = (
            sources[s]["cohort"] if sources[s]["cohort"] in {"train", "val"} else "expansion"
        )
        require(
            all(p[name] == value for name, value in occurrences[k].items())
            and p["split"] == expected_split
            and p["source_path"] == (None if p["raster_only"] else sources[s]["path"])
            and p["group_id"] == group_id(groups.get(s))
            and 0 <= i < sources[s]["pages"]
            and p["training_approved"] is False
            and sources[s]["cohort"] not in policy.CONTROLS
            and not policy.blocked(p["split"], groups.get(s)),
            "Source or split violation",
        )
        if p["owner"] is None:
            require(
                p["role"] == "reference" and p["use"] == "fixed" and not p["raster_only"],
                "Unowned entry",
            )
        else:
            owner = faces[tuple(p["owner"])]
            require(
                owner["use"] == p["use"]
                and owner["split"] == p["split"]
                and p["raster_only"] == (owner["basis"] == "rendered_face_only")
                and owner["group_id"] == p["group_id"],
                "Changed bill scope",
            )


def source_index(originals, upstream, groups, records, occurrences, removed):
    """Keep the original file as lineage, never as the unit of permission."""
    starts = defaultdict(dict)
    pages = defaultdict(list)
    for r in records:
        starts[r["sha256"]][r["page_index"]] = r["use"]
    for p in occurrences:
        pages[p["sha256"]].append(p)
    for s, src in sorted(originals.items()):
        members = sorted(pages[s], key=address)
        require(not members or s not in removed, "Historical removal bypassed")
        yield dict(
            sha256=s,
            origin="upstream" if s in upstream else "local",
            cohort=src["cohort"],
            pages=src["pages"],
            group_id=group_id(groups.get(s)),
            historical_removal=removed[s]["recommendation"] if s in removed else None,
            starts=[dict(page_index=i, use=u) for i, u in sorted(starts[s].items())],
            primary=[
                dict(page_index=p["page_index"], use=p["use"])
                for p in members
                if p["artwork"] == "primary"
            ],
            repeats=[p["page_index"] for p in members if p["artwork"] == "repeat"],
            reserved=[p["page_index"] for p in members if p["artwork"] == "reserved"],
            training_approved=False,
        )


def verify_observations(work, baseline):
    """Reopen each selected OCR record using only the consumer's addressing rules."""
    with ExitStack() as stack:
        archives = {
            path: stack.enter_context(ZipFile(path))
            for path in {p["archive"] for p in work if p["archive"] is not None}
        }
        for p in work:
            s, i = address(p)
            path = p["path"]
            if p["archive"] is None:
                v = json.loads(verified(path, p["page_sha256"]))
                same_source = v["sha256"] == s
                frame = v["raster_sha256"]
            else:
                raw = archives[p["archive"]].read(path)
                require(hashlib.sha256(raw).hexdigest() == p["page_sha256"], "Wrong archive member")
                v = json.loads(raw)
                same_source = v["source_sha256"] == baseline[s]["staged_sha256"]
                frame = v["raster"]["raster_sha256"]
            require(
                same_source
                and v["page_index"] == i
                and p["raster_sha256"] == frame
                and sum(bool(line["text"].strip()) for line in v["result"]["lines"])
                == p["nonblank_lines"]
                > 0,
                "OCR does not match the selected source, index, frame or line count",
            )


def build():
    t, data = load_inputs()
    bills = key_index(t["bills"])
    pages = key_index(t["pages"])
    upstream = unique_sources(source_table("upstream/manifest.jsonl"))
    originals = unique_sources([*source_table("local/manifest.jsonl"), *upstream.values()])
    baseline = unique_sources(source_table("baseline/manifest.jsonl"))
    inventory = key_index(source_table(INVENTORY))
    ledger = json.loads(verified(LEDGER, LEDGER_HASH))["documents"]
    notes = policy.bind(data, bills, t["reference_only"], pages, t["removed"], t["exceptions"])
    components = list(policy.connected(t["groups"], data["links"], originals))
    groups = {s: g for g in components for s in g["members"]}
    records = list(resolve_bills(bills, notes, groups, baseline, ledger))
    occurrences = list(pages_for_bills(records, bills, pages, notes, groups))
    refs = list(references(notes, groups, originals, pages))
    occurrences.extend(o for r in refs for o in r["occurrences"])
    policy.artwork(occurrences, inventory, originals)
    work = list(work_pages(occurrences, pages))
    verify_lists(records, refs, work, originals, groups)
    ocr = json.loads(verified(observations.OCR / "summary.json", observations.OCR_HASH))
    chosen = {address(w): pages[address(w)] for w in work}
    historical = {
        s: {"source": originals[s]["path"], "split": baseline[s]["split"]}
        for s, _ in chosen
        if s in baseline
    }
    observations.verify_files(chosen, historical, ocr["inputs"])
    verify_observations(work, baseline)
    targets = {address(r): r["use"] for r in records}
    result = dict(
        sources=list(
            source_index(
                originals, upstream, groups, records, occurrences, unique_sources(t["removed"])
            )
        ),
        decisions=records,
        references=refs,
        groups=components,
        added_links=data["links"],
        role_changes=data["roles"],
        exceptions=[dict(r, selection="exclude") for r in t["exceptions"]],
        special_reviews=[
            dict(r, selection="local" if r["issue"] == "parser" else "exclude")
            for r in data["parser"]
        ],
        expansion=[dict(r, selection=targets.get(address(r), "exclude")) for r in t["expansion"]],
    )
    for split in policy.SPLITS:
        result[split + "_bills"] = [
            r for r in records if r["split"] == split and r["use"] == "bill"
        ]
        result[split + "_page_only"] = [
            r for r in records if r["split"] == split and r["use"] == "local"
        ]
        result[split + "_pages"] = [p for p in work if p["split"] == split]
    require(sum(len(result[sp + "_pages"]) for sp in policy.SPLITS) == len(work), "Lost split")
    return result


def counts(result):
    return dict(
        sources=len(result["sources"]),
        supplying_primary=sum(bool(r["primary"]) for r in result["sources"]),
        decisions={
            sp: dict(Counter(r["use"] for r in result["decisions"] if r["split"] == sp))
            for sp in policy.SPLITS
        },
        pages={sp: dict(Counter(p["use"] for p in result[sp + "_pages"])) for sp in policy.SPLITS},
        artwork=dict(
            Counter(
                o["artwork"]
                for name in ("decisions", "references")
                for r in result[name]
                for o in r["occurrences"]
            )
        ),
        references=dict(Counter(r["decision"] for r in result["references"])),
        training_approved=0,
    )


def code():
    return {str(p): digest(p) for p in sorted(Path("scripts/r37_selection").glob("*.py"))}


def run(mode):
    before = code()
    result = build()
    require(before == code(), "Changed release implementation")
    metadata = dict(
        code=before,
        quality_sha256=QUALITY_HASH,
        readings_sha256=REVIEW_HASH,
        ledger_sha256=LEDGER_HASH,
        inputs=PINS,
        counts=counts(result),
    )
    scope.write_release(mode, OUT, result, metadata)
    print(json.dumps(metadata["counts"], sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dry", "publish", "verify"), nargs="?", default="dry")
    run(parser.parse_args().mode)
