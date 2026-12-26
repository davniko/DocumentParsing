"""Reversible source and page triage. No split assignment and no trainer exports."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from document_ocr.atomic import atomic_publish_bytes, atomic_publish_json
from scripts.r37_rebuild.challenge import OUTPUT, READERS, readings
from scripts.r37_rebuild.faces import read_audit
from scripts.r37_rebuild.local import REVIEW, ROOT, lines, verified
from scripts.r37_rebuild.pages import rows
from scripts.r37_rebuild.screen import load, votes

RELEASE = ROOT / "intake"


def address(row):
    return row["sha256"], row["page_index"]


def key_index(records, key=address):
    indexed = {}
    for row in records:
        k = key(row)
        if k in indexed:
            raise ValueError(f"Duplicate key {k}")
        indexed[k] = row
    return indexed


def unique_sources(records):
    return key_index(records, lambda r: r["sha256"])


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_with_receipt(directory, name):
    receipt = json.loads((directory / name).read_bytes())
    return [
        json.loads(line)
        for line in verified(directory / "manifest.jsonl", receipt["manifest_sha256"]).splitlines()
    ]


def visual_review():
    labels = {}
    pixels = defaultdict(list)
    for pool in READERS:
        for k, r in readings(pool):
            labels[pool, k] = r
            pixels[k].append(r)
    sheets = rows(OUTPUT / "sheets.jsonl")
    decisions = votes(
        sheets,
        [line for path in sorted(OUTPUT.glob("c-*.txt")) for line in path.read_text().splitlines()],
    )
    for sheet in sheets:
        verified(OUTPUT / (sheet["sheet"] + ".jpg"), sheet["sha256"])
        reviewer = int(sheet["sheet"].split("-")[0])
        for k in sheet["pixels"]:
            if not pixels[k] or any(reviewer in item["readers"] for item in pixels[k]):
                raise ValueError("Invalid challenge assignment")
            for item in pixels[k]:
                item.update(challenge=decisions[k], challenge_sheet=sheet["sheet"])
    for item in labels.values():
        a, b = item["votes"]
        if (a != b or a in "XU") and "challenge" not in item:
            raise ValueError("Missing second look")
    flags = defaultdict(set)
    locations = {
        name: {r["sheet"]: r["pixels"] for r in rows(ROOT / "screen" / name / "sheets.jsonl")}
        for name in (*READERS, "challenge", "faces")
    }
    for row in rows(ROOT / "screen/concerns.jsonl") + rows(ROOT / "screen/face-concerns.jsonl"):
        n, pos = row["tile"].split("/")
        if int(pos) < 1 or locations[row["run"]][n][int(pos) - 1] != row["pixel_sha256"]:
            raise ValueError("Misbound review flag")
        flags[row["pixel_sha256"]].add(row["reason"])
    for key, code in read_audit().items():
        for item in pixels[key]:
            item["face_check"] = code
    return labels, flags


def role(reading):
    """Only unanimous readings receive a single page role."""
    return reading[0] if len(set(reading)) == 1 and reading[0] != "U" else "unresolved"


def overlap_evidence(physical, signals):
    """Return possible links. Opaque digit-bearing fragments are never field labels.

    Count distinct visual realizations instead of counting 90 copies of one bill
    as 90 independent witnesses to the prevalence of a number.
    """
    exact = defaultdict(list)
    spans = defaultdict(dict)
    for key, p in physical.items():
        exact["pixels", p["pixel_sha256"]].append(key)
        if p["alnum"] >= 100:
            exact["embedded", p["normalized_text_sha256"]].append(key)
        if key in signals:
            s = signals[key]
            if s["characters"] >= 100:
                exact["ocr", s["text_sha256"]].append(key)
            # Repeated signatures survive watermarks and different static text.
            if len(s["fragments"]) >= 2:
                signature = hashlib.sha256("".join(sorted(s["fragments"])).encode()).hexdigest()
                exact["span_set", signature].append(key)
            for h, (length, digits, _) in s["fragments"].items():
                if length >= 8 and digits >= 4:
                    spans[h][key] = (length, digits)
    # Exact indices include static repeats. These are page edges, not permission
    # to merge all the bills mentioning the same legal sheet.
    links = defaultdict(list)
    for (basis, h), addresses in sorted(exact.items()):
        if len(addresses) > 1:
            for k in addresses:
                links[k].append(
                    {"basis": basis, "digest": h, "matches": [v for v in addresses if v != k]}
                )
    pairs = defaultdict(list)
    for h, positions in spans.items():
        # An isolated coincidence between two distinct renderings warrants
        # inspection. Common spans stay indexed in signals for contextual review.
        # Full-set comparisons above have no frequency cutoff.
        variants = len({physical[k]["pixel_sha256"] for k in positions})
        if variants != 2:
            continue
        for a, b in combinations(sorted(positions), 2):
            if a[0] == b[0] or physical[a]["pixel_sha256"] == physical[b]["pixel_sha256"]:
                continue
            n, d = positions[a]
            pairs[a, b].append((h, n, d, variants))
    for (a, b), hits in pairs.items():
        kind = "multiple_spans" if len(hits) >= 2 else "single_span"
        # Single-span matches are triage warnings. One repeating contact number
        # cannot establish that two shipments coincide.
        for key, other in ((a, b), (b, a)):
            links[key].append(dict(basis=kind, matches=[other], span_keys=sorted(hits)))
    return links


def sandbox_links(signals, links):
    """Expand a review warning via an exact set of cover fragments, never via style."""
    anchors = {key[0] for key, evidence in signals.items() if "sandbox" in evidence["markers"]}
    hits = defaultdict(set)
    for sha in anchors:
        hits[sha].add(sha)
        for link in links.get((sha, 0), ()):
            if link["basis"] in {"pixels", "span_set", "ocr"}:
                for other, i in link["matches"]:
                    if i == 0:
                        hits[other].add(sha)
    return {k: sorted(v) for k, v in hits.items()}


def reasons_for_page(key, view, features, candidate, labels, flags, links, reference):
    page = view[key]
    signal = features[key]
    # The source-screen pixels and current OCR coordinate image are separate
    # observations, particularly on very large or interactive originals.
    pre = page["pixel_sha256"]
    item = labels[page["pool"], pre]
    readings = item["votes"] + item.get("challenge", "")
    decision = role(readings)
    risks = set(flags[pre])
    if item.get("face_check") == "B":
        risks.add("possible_test_or_masking")
    elif item.get("face_check") in {"O", "U", "X"}:
        risks.add("scope_or_legibility")
    if decision == "unresolved":
        risks.add("visual_uncertainty")
    if decision == "X":
        risks.add("visually_empty_or_unreadable")
    if "B" in readings:
        risks.add("possible_blank_or_specimen")
    if not signal["nonblank"]:
        risks.add("empty_ocr")
    if signal["markers"]:
        risks.add("ocr_test_language")
    if pre != signal["pixel_sha256"]:
        risks.add("different_display_raster")
    # All matches remain traceable, including common backs and attachments.
    for link in links.get(key, ()):
        basis = link["basis"]
        for other in link["matches"]:
            side = (
                "reference"
                if other[0] in reference
                else ("same_source" if other[0] == key[0] else "peer")
            )
            risks.add(f"{side}_{basis}")
    return dict(
        sha256=key[0],
        page_index=key[1],
        pool=page["pool"],
        preview_pixels=pre,
        ocr_pixels=signal["pixel_sha256"],
        ocr_page_path=candidate["path"],
        ocr_page_sha256=candidate["page_sha256"],
        width=signal["width"],
        height=signal["height"],
        display_width=page["width"],
        display_height=page["height"],
        ocr_nonblank=signal["nonblank"],
        median_score=signal["median_score"],
        ink=page["ink_below_220"],
        screen=item,
        role=decision,
        test_language=signal["markers"],
        risks=sorted(risks),
    )


def classify(doc, pages, parser_hold):
    """Make conservative, reversible work queues, never an assertion of gold."""
    if doc["cohort"] not in REVIEW:
        raise ValueError("Cannot route a reference source into the expansion pool")
    if len(pages) != doc["pages"] or any(
        p["sha256"] != doc["sha256"] or p["page_index"] != i for i, p in enumerate(pages)
    ):
        raise ValueError("Missing or reordered page")
    if parser_hold or not pages:
        return "format_hold"
    roles = {p["role"] for p in pages}
    faces = [p for p in pages if p["role"] == "F"]
    risks = {flag for p in pages for flag in p["risks"]}
    if not faces:
        if "unresolved" in roles:
            return "resolve_page_type"
        if "R" in roles:
            return "check_rider_or_missing_face"
        if "B" in roles:
            return "possible_form_only"
        if roles == {"X"}:
            return "unreadable"
        if "L" in roles:
            return "terms_or_attachment"
        return "other_document"
    # Isolate a repeated front first. Novel later pages stay addressable for review.
    if all("reference_pixels" in p["risks"] for p in faces):
        return "known_face_review_remainder"
    if doc["cohort"] == "dummy" or risks & {
        "possible_test_or_masking",
        "possible_blank_or_specimen",
        "ocr_test_language",
    }:
        return "verify_authenticity"
    if doc.get("scaled") or doc["format"] == "image":
        return "resolve_image_lineage"
    if (
        doc["cohort"] != "maritime"
        or doc.get("historical_conflict")
        or doc["queue"] == "quarantine"
    ):
        return "resolve_history"
    if len(faces) > 1 or faces[0]["page_index"] != 0 or "O" in roles:
        return "resolve_bundle"
    if (
        "unresolved" in roles
        or "X" in roles
        or risks
        & {"empty_ocr", "scope_or_legibility", "different_display_raster", "unrelated_private"}
    ):
        return "verify_observation"
    if faces[0]["screen"].get("face_check") != "Q":
        raise ValueError("Missing or unresolved independent cover audit")
    if any(p["risks"] for p in pages if p["role"] in {"F", "R"}):
        return "compare_identity"
    return "retain_for_refinement"


def original_rows():
    documents = {}
    views = {}
    for pool in READERS:
        d, p = load(pool)
        for row in d:
            if row["sha256"] in documents:
                raise ValueError("Same original in two pools")
            documents[row["sha256"]] = {**row, "pool": pool}
        views.update(key_index([{**page, "pool": pool} for page in p]))
    return documents, views


def assemble(documents, views, parser, index, features, reference, archived, labels, flags):
    excluded = {s for s, d in documents.items() if d["cohort"] not in REVIEW}
    eligible = set(documents) - excluded
    expected = {(s, i) for s in eligible for i in range(documents[s]["pages"])}
    if (
        set(features) != expected
        or set(index) != expected
        or set(reference) != set(views) - expected
    ):
        raise ValueError("Reference and expansion addresses must partition all pages")
    if set(views) != {(s, i) for s, d in documents.items() for i in range(d["pages"])}:
        raise ValueError("Original page coverage mismatch")
    for sha, check in parser.items():
        doc = documents[sha]
        if (check["manifest_pages"], check["pool"], check["cohort"]) != (
            doc["pages"],
            doc["pool"],
            doc["cohort"],
        ):
            raise ValueError("Parser results do not describe the same inputs")
    if not set(archived) <= set(reference):
        raise ValueError("Unknown reference OCR address")
    if set(parser) != {k for k, d in documents.items() if d["format"] == "pdf"}:
        raise ValueError("Incomplete parser results")
    if {s for s, i in archived if i == 0} != excluded:
        raise ValueError("Missing control covers")
    for key, obs in index.items():
        doc = documents[key[0]]
        if (
            obs["source_path"] != doc["path"]
            or obs["cohort"] != doc["cohort"]
            or obs["raster_sha256"] != features[key]["raster_sha256"]
            or obs["nonblank_lines"] != features[key]["nonblank"]
        ):
            raise ValueError("Incorrect observation binding")
    physical = {k: {**p, **(features if k in expected else reference)[k]} for k, p in views.items()}
    all_features = archived | features
    links = overlap_evidence(physical, all_features)
    # Index every page including all reference-only originals. An OCR coverage
    # gap in a historical suffix stays explicit even if the PDF is readable.
    all_pages = []
    checks = []
    sandbox = sandbox_links(all_features, links)
    for k, item in sorted(physical.items()):
        s, i = k
        record = dict(
            sha256=s,
            page_index=i,
            cohort=documents[s]["cohort"],
            pixel_sha256=item["pixel_sha256"],
            raster_sha256=item["raster_sha256"],
            width=item["width"],
            height=item["height"],
            ocr_indexed=k in all_features,
        )
        all_pages.append(record)
        if k in expected:
            checks.append(
                reasons_for_page(k, views, features, index[k], labels, flags, links, excluded)
            )
    for check in checks:
        if check["page_index"] == 0 and check["sha256"] in sandbox:
            check["risks"].append("possible_test_or_masking")
            check["risks"] = sorted(set(check["risks"]))
            check["sandbox_review_sources"] = sandbox[check["sha256"]]
    check_map = key_index(checks)
    sources = []
    for sha in sorted(eligible):
        doc = documents[sha]
        pages = [check_map[sha, i] for i in range(doc["pages"])]
        hold = parser[sha]["hold"] if doc["format"] == "pdf" else doc["format"] != "image"
        outcome = classify(doc, pages, hold)
        sources.append(
            dict(
                sha256=sha,
                source=doc["path"],
                pool=doc["pool"],
                cohort=doc["cohort"],
                historical_queue=doc["queue"],
                scaled=doc.get("scaled", False),
                format=doc["format"],
                pages=doc["pages"],
                roles=[r["role"] for r in pages],
                face_pages=[r["page_index"] for r in pages if r["role"] == "F"],
                rider_pages=[r["page_index"] for r in pages if r["role"] == "R"],
                risks=sorted({flag for p in pages for flag in p["risks"]}),
                hold_reason=parser[sha]["reasons"] if doc["format"] == "pdf" else doc["hold"],
                disposition=outcome,
                training_approved=False,
            )
        )
    return sources, checks, all_pages, links


def baseline_review(documents, parser, archived, links, ref):
    baseline = ROOT / "baseline"
    meta = json.loads((baseline / "summary.json").read_bytes())
    raw = verified(baseline / "manifest.jsonl", meta["checksums"]["manifest.jsonl"])
    existing = unique_sources(map(json.loads, raw.splitlines()))
    if {s: r["split"] for s, r in existing.items()} != {
        s: r["cohort"] for s, r in documents.items() if r["cohort"] in {"train", "val"}
    }:
        raise ValueError("Archive and original membership disagree")
    control = ROOT / "parser"
    legacy = json.loads((control / "new297.json").read_bytes())
    replay = key_index(
        map(json.loads, verified(control / "new297.jsonl", legacy["new297_sha256"]).splitlines())
    )
    result = []
    for sha, r in existing.items():
        mismatches = []
        resized = []
        alerts = set()
        markers = set()
        for obs in r["observations_by_page"]:
            i = obs["original_index"]
            k = (sha, i)
            if archived[k]["raster_sha256"] != obs["raster_sha256"]:
                raise ValueError("Wrong baseline receipt")
            if ref[k]["raster_sha256"] != obs["raster_sha256"]:
                if (
                    k not in replay
                    or replay[k]["expected_sha256"] != obs["raster_sha256"]
                    or (replay[k]["reference_pixel_sha256"] != ref[k]["pixel_sha256"])
                ):
                    raise ValueError("Unexplained reference raster change")
                mismatches.append(i)
                if replay[k]["historical_pixel_sha256"] != ref[k]["pixel_sha256"]:
                    resized.append(i)
            markers.update(archived[k]["markers"])
            if i == 0:
                for edge in links.get(k, ()):
                    if edge["basis"] in {"pixels", "span_set", "ocr", "embedded"}:
                        alerts.add(edge["basis"])
        result.append(
            dict(
                sha256=sha,
                split=r["split"],
                original=documents[sha]["path"],
                processed_indices=r["pages"],
                parser_holds=parser[sha]["reasons"],
                wrong_ocr_joins=[p["original_index"] for p in r["page_links"] if p["quarantined"]],
                changed_png=mismatches,
                changed_pixels=resized,
                cover_repeat_signals=sorted(alerts),
                test_language=sorted(markers),
                training_approved=False,
            )
        )
    return result


def release():
    documents, views = original_rows()
    parser = unique_sources(read_with_receipt(ROOT / "parser", "summary.json"))
    verification = json.loads((ROOT / "observations/verification.json").read_bytes())
    index = key_index(read_with_receipt(ROOT / "observations", "verification.json"))
    if (
        set(verification["inputs"]) != {str(ROOT / pool / "manifest.jsonl") for pool in READERS}
        or not verification["verify_only"]
        or verification["selected_pages"] != len(index)
        or any(digest(Path(path)) != value for path, value in verification["inputs"].items())
    ):
        raise ValueError("Incomplete observation integrity pass")
    if json.loads((ROOT / "observations/failures.json").read_bytes()):
        raise ValueError("Unresolved OCR failure ledger")
    labels, flags = visual_review()
    features = key_index(rows(ROOT / "signals/candidates.jsonl"))
    reference = key_index(rows(ROOT / "local/reference.jsonl"))
    archived = key_index(rows(ROOT / "signals/reference.jsonl"))
    sources, checks, all_pages, links = assemble(
        documents, views, parser, index, features, reference, archived, labels, flags
    )
    baseline = baseline_review(documents, parser, archived, links, reference)
    sandbox = sandbox_links(archived | features, links)
    for prior in baseline:
        prior["sandbox_review_sources"] = sandbox.get(prior["sha256"], [])
    outputs = {}

    def write(name, items):
        payload = lines(items)
        atomic_publish_bytes(RELEASE / name, payload)
        outputs[name] = hashlib.sha256(payload).hexdigest()

    write("sources.jsonl", sources)
    write("pages.jsonl", checks)
    write("reference_and_candidate_pages.jsonl", all_pages)
    write("baseline_review.jsonl", baseline)
    write(
        "page_links.jsonl",
        (dict(sha256=s, page_index=i, edges=v) for (s, i), v in sorted(links.items())),
    )
    disposition = Counter(r["disposition"] for r in sources)
    for name in sorted(disposition):
        write(f"queues/{name}.jsonl", (r for r in sources if r["disposition"] == name))
    inputs = [
        ROOT / rel
        for rel in (
            "parser/summary.json",
            "parser/new297.json",
            "baseline/summary.json",
            "observations/manifest.jsonl",
            "local/inputs.json",
            "upstream/acquisition.json",
            "observations/failures.json",
            "local/reference.jsonl",
            "local/pages.json",
            "upstream/pages.json",
            "signals/reference.jsonl",
            "signals/candidates.jsonl",
        )
    ]
    inputs += list((ROOT / "screen").rglob("*.txt")) + list((ROOT / "screen").rglob("*.jsonl"))
    inputs += [p for p in (ROOT / "observations/pipelines").glob("*/*") if p.is_file()]
    inputs += list(Path("scripts/r37_rebuild").glob("*.py"))
    summary = dict(
        status="private_source_triage_only",
        training_approved=0,
        source_count=len(documents),
        page_count=len(all_pages),
        expansion_sources=len(sources),
        expansion_pages=len(checks),
        dispositions=disposition,
        page_roles=Counter(p["role"] for p in checks),
        independent_face_checks=Counter(
            v["face_check"]
            for k, v in {
                key[1]: item for key, item in labels.items() if "face_check" in item
            }.items()
        ),
        blind_pair_counts=Counter(item["votes"] for item in labels.values()),
        challenge_counts=Counter(
            r["votes"] + r["challenge"]
            for _, r in {key[1]: v for key, v in labels.items() if "challenge" in v}.items()
        ),
        inputs={str(p): digest(p) for p in sorted(inputs)},
        outputs=outputs,
    )
    atomic_publish_json(RELEASE / "summary.json", summary)
    print(disposition)


if __name__ == "__main__":
    os.umask(0o077)
    release()
