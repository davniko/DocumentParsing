"""Negative-only local evidence for a usable comparison after a rejected review.

The provider of inputs verifies the release allowlist and ledger, including the complete
request history. This reader independently checks response identities, the rejection
basis and the semantic audit. Only unique canonical R ids and exactly attributable
native intervals can carry an objection. No words, free-text evidence, positive targets or
unrecognized model identifiers are copied from any answer.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import get_args

from scripts.r38_supervision import extents, pixels, reader
from scripts.r38_supervision.store import PARENT, address, check, encode, sha

from . import (
    abstention,
    adjudicate,
    cell_clarification,
    recheck,
    resolution,
    revisit,
    scope,
    screen,
)

_TRACK = {role: name for name, pair in pixels._TABLES.items() for role in pair if role}
_PHYSICAL = {"artifact", "compound", "fragment"}
_CAPTIONS = {"caption_h_norm", "n_static_lines_bucket", "static_chrome_kind", "caption_placement"}
_RIDER = {"continuation_rider", "hybrid_rider"}


def _prior(p, m, page, review):
    """The evidence reader binds all raw calls to the ledger. Verify the local chain."""
    binding = review["binding"]
    latest = review["previous_attempt"]
    check(
        address(m) == address(p["native_ref"]) == address(binding)
        and binding["proposal_sha256"] == p["proposal_sha256"] == m["proposal_sha256"]
        and binding["raster"] == page["raster_sha256"]
        and type(review["call_id"]) is int
        and review["training_approved"] is False
        and review["status"] == "answered"
        and "derivation" not in review,
        "Detached cell review attempt",
    )
    if binding["attempt"] == 3:
        roster = cell_clarification.verify_prior(address(m), binding, latest)
        check(
            roster["role"] == p["role"]
            and roster["annotation_lane"] == adjudicate.review_arm(p)
            and review["call_id"] > binding["through"]
            and not review["errors"],
            "Detached clarification",
        )
        return [r for r in (latest["previous_attempt"], latest) if r["status"] == "answered"]
    check(
        latest
        and latest["previous_attempt"] is None
        and latest["status"] == "answered"
        and latest["decisions"] is None
        and latest["training_approved"] is False
        and latest["errors"]
        and not latest.get("derivation")
        and type(latest["call_id"]) is int
        and 0 < latest["call_id"] < review["call_id"],
        "Require a failed, answered first cell review",
    )
    for n, r in enumerate((latest, review), 1):
        b = r["binding"]
        cell_clarification.version(b)
        check(
            b["attempt"] == n
            and b["task"] == recheck.TASK
            and b["selection"] == PARENT
            and all(
                b[k] == binding[k] for k in ("sha256", "page_index", "raster", "proposal_sha256")
            )
            and recheck.recorded_units(b) == recheck.recorded_units(binding)
            and revisit._digest(b["request_sha256"])
            and revisit._digest(r["response_sha256"]),
            "Wrong repair source or inventory contract",
        )
    check(
        latest["binding"]["request_sha256"] != binding["request_sha256"],
        "Repeated cell review request",
    )
    return [latest]


def _diagnostic(content, errors):
    """Decode only previously rejected diagnostics. Never alter the rejection itself."""
    if errors == ["missing_content"] or any(e.startswith("schema:") for e in errors):
        return None
    loose = errors == ["malformed_or_duplicate_json"]

    def read(items):
        # A literal tab in discarded free-form evidence invalidated one paid answer.
        # Relax string syntax only there. An ambiguous key, value, ID or split
        # must not acquire authority through this diagnostic parse.
        if loose and any(
            any(ord(c) < 32 for c in k)
            or (
                k not in ("evidence", "page_evidence")
                and isinstance(v, str)
                and any(ord(c) < 32 for c in v)
            )
            for k, v in items
        ):
            raise ValueError("Unattributable control character")
        return reader._read_json(items)

    try:
        return adjudicate.Review.model_validate(
            json.loads(content, strict=not loose, object_pairs_hook=read)
        ).model_dump()
    except (ValueError, RecursionError):
        if loose:
            return None
        raise


def _history(p, m, page, review, rejected, *, reconciliation=None):
    failed = _prior(p, m, page, review)
    check(
        rejected and {r["call_id"] for r in failed} == rejected.keys(),
        "Missing or extra rejected cell response",
    )
    lines, _ = adjudicate._bind(page, p)
    proofs = [
        dict(s, text=lines[s["native_idx"]]["text"][s["start"] : s["end"]])
        for s in m["semantic"]["refs"]["proof_spans"]
    ]
    derived = m.get("comparison_derivation")
    if derived is not None:
        check(
            review["binding"]["attempt"] == 2 and reconciliation is not None,
            "Missing raw abstention comparison",
        )
        effective, receipt = abstention.reconcile(page, p, proofs, review, reconciliation)
        check(receipt and receipt == derived, "Detached abstention derivation")
    else:
        check(
            reconciliation is None and not review["errors"] and review["decisions"],
            "Unexpected cell reconciliation",
        )
        effective = review
    check(
        m["semantic"] == resolution.analyze(page, p, effective, proofs),
        "Changed cell review comparison",
    )
    outputs = []
    for r in failed:
        raw = rejected[r["call_id"]]
        check(sha(encode(raw)) == r["response_sha256"], "Detached rejected cell response")
        old = adjudicate.validate(page, p, raw["content"], verified_spans=proofs)
        check(old["decisions"] is None and old["errors"] == r["errors"], "Changed prior rejection")
        outputs.append((r, _diagnostic(raw["content"], old["errors"])))
    return lines, outputs


def _claims(obs, source, lines):
    """Count even invalid claimants first. Deleting a bad region must not confer exclusivity."""
    ids = Counter(r["id"] for r in obs["regions"])
    regions = {r["id"]: r for r in obs["regions"] if r["id"] in source and ids[r["id"]] == 1}
    whole = [
        (i, r["id"], k) for r in obs["regions"] for k in get_args(adjudicate.Kind) for i in r[k]
    ]
    counts = Counter(i for i, _, _ in whole)
    counts.update(s["native_idx"] for s in obs["splits"])
    claims = {
        i: [dict(region_id=rid, kind=k, start=0, end=len(lines[i]["text"]))]
        for i, rid, k in whole
        if counts[i] == 1 and i in lines and rid in regions
    }
    for split in obs["splits"]:
        i = split["native_idx"]
        if counts[i] == 1 and i in lines:
            spans = adjudicate._pieces(lines[i]["text"], split["pieces"], regions)
            if spans:
                claims[i] = spans
    return regions, claims


def _peer(r, read):
    peer = r["peer"]
    if (
        r["instance"] in {"fragment", "repeat", "distinct"}
        and peer in read
        and read[peer]["instance"] == "primary"
        and r["semantic_role"]
        and read[peer]["semantic_role"] == r["semantic_role"]
    ):
        return peer
    return None


def _intersections(sem, claims, lines):
    for atom in sem["spans"]:
        i = atom["native_idx"]
        for q in claims.get(i, ()):
            a = max(atom["start"], q["start"])
            b = min(atom["end"], q["end"])
            if a < b and lines[i]["text"][a:b].strip():
                yield atom, q, i, a, b


def _inside(box, envelope):
    return (
        box[0] <= envelope[0]
        and box[1] <= envelope[1]
        and box[2] >= envelope[2]
        and box[3] >= envelope[3]
    )


def _hits(a, b):
    return a[0] < b[2] and a[1] < b[3] and a[2] > b[0] and a[3] > b[1]


def _placed(sem, claims, lines, boxes, hulls):
    """Both admitted reads place the *entire* interval in the only physical cell
    touched by its detector polygon envelope. The rejected assignment cannot fit.
    This resolves location only. Ownership, instance and role remain separate.
    """
    for atom, b, i, lo, hi in _intersections(sem, claims, lines):
        a, c = atom["first"], atom["second"]
        rid = a["region_id"]
        if (
            rid == c["region_id"] != b["region_id"]
            and a["mask"] == "proposed"
            and lo == 0
            and hi == len(lines[i]["text"])
            and _inside(boxes[rid], hulls[i])
            and all(k == rid or not _hits(z, hulls[i]) for k, z in boxes.items())
        ):
            yield dict(
                reason="unique_detector_envelope", native_idx=i, id=rid, prior_id=b["region_id"]
            )


def _bands(source, old, claims, current, sem, boxes, hulls, att):
    """Only retire pre-rubric objections to *an independently anchored table*.

    Require the band-aware blind review, exact grouped fixed citations and
    three-way agreement on the primary heading. Never use a second cargo or
    freight candidate to vindicate itself. A disjoint secondary keeps its own
    role veto. A disputed line, adverse instance or a different objection still
    blocks the track through the ordinary rules.
    """
    d = att["decisions"]
    attrs = {r["id"]: r for r in d["regions"]}
    atoms = sem["spans"]

    def ids(rid):
        return {int(i) for i in source[rid]["ownership_confidence_mask"]}

    def unchanged(rid, *, fixed=False):
        target = ids(rid)
        prior = {i for i, spans in claims.items() for x in spans if x["region_id"] == rid}
        cited = set(attrs[rid]["line_ids"])
        return (
            bool(cited)
            and cited <= target == prior
            and all(
                all(
                    x["region_id"] == rid and (not fixed or x["kind"] == "fixed") for x in claims[i]
                )
                for i in target
            )
            and all(
                all(
                    (s[k]["region_id"] == rid) == (s["native_idx"] in target)
                    and (not fixed or s["native_idx"] not in target or s[k]["kind"] == "fixed")
                    for k in ("first", "second")
                )
                and (not fixed or s["native_idx"] not in target or s["first"]["mask"] == "proposed")
                for s in atoms
            )
        )

    for name in ("cargo", "freight"):
        header, body = pixels._TABLES[name]
        t = d["tables"][name]
        h = t["region_id"]
        if not (
            t["present"] is True
            and t["headings"] is True
            and h in old
            and t["groups"]
            and source[h]["table_columns_resolved"]
            and source[h]["table_column_headers"] == t["groups"]
            and attrs[h]["basis"] == "fixed"
            and attrs[h]["static_chrome_kind"] == name + "_col_hdrs"
            and {i for group in t["groups"] for i in group} == ids(h)
            and unchanged(h, fixed=True)
            and all(group[h]["semantic_role"] == header for group in (source, old, current))
            and old[h]["instance"] == current[h]["instance"] == "primary"
            and not old[h]["peer"]
        ):
            continue
        band = {h}
        if body:
            bs = [
                r
                for r in old
                if old[r]["semantic_role"] == body and old[r]["instance"] in {"compound", "primary"}
            ]
            if len(bs) != 1:
                continue
            band.add(bs[0])
        roles = {header, body} - {None}
        if not all(
            {r for r, v in group.items() if v["semantic_role"] in roles} == band
            for group in (source, current)
        ):
            continue
        if not all(
            old[r]["semantic_role"] == current[r]["semantic_role"] == source[r]["semantic_role"]
            and current[r]["instance"] == "primary"
            and (r == h or unchanged(r))
            for r in band
        ):
            continue
        if any(_hits(boxes[r], z) for r in band for k, z in boxes.items() if k not in band):
            continue
        if body:
            b = bs[0]
            box = boxes[b]
            head = boxes[h]
            if not (head[0] == box[0] and head[2] == box[2] and head[3] <= box[1]):
                continue
            if (
                old[b]["instance"] == "compound"
                and attrs[b]["basis"] in {"entry_only", "mixed", "dynamic"}
                and not old[b]["peer"]
                and not any(
                    r not in band and (v["semantic_role"] in roles or v["peer"] in band)
                    for r, v in old.items()
                )
                and set(t["line_ids"]) & ids(b)
                and set(t["line_ids"]) <= ids(h) | ids(b)
                and all(_inside(boxes[r], hulls[i]) for r in band for i in ids(r))
            ):
                zone = (box[0], head[1], box[2], box[3])
                own = ids(h) | ids(b)
                if not any(k not in band and _hits(z, zone) for k, z in boxes.items()) and not any(
                    i not in own and _hits(z, zone) for i, z in enumerate(hulls)
                ):
                    yield dict(reason="continuous_grouped_body", id=b, header=h)
        for rid, b in sorted(old.items()):
            if (
                b["instance"] == "distinct"
                and _peer(b, old) in band
                and rid not in band
                and all(
                    group[rid]["semantic_role"] and group[rid]["semantic_role"] not in _TRACK
                    for group in (source, current)
                )
                and (
                    current[rid]["instance"] == "primary"
                    or (
                        current[rid]["instance"] == "distinct"
                        and _peer(current[rid], current) in current
                        and current[rid]["peer"] not in band
                        and current[rid]["semantic_role"] == source[rid]["semantic_role"]
                    )
                )
                and unchanged(rid)
                and not set(t["line_ids"]) & ids(rid)
                and all(
                    not ids(rid) & ids(k) and not any(_hits(hulls[i], boxes[k]) for i in ids(rid))
                    for k in band
                )
                and not any(_hits(boxes[rid], z) for k, z in boxes.items() if k != rid)
            ):
                yield dict(reason="disjoint_secondary", id=rid, header=h)


def _corrections(p, m, page, source, old, current, claims, lines, row, attribute):
    sem = m["semantic"]
    if "allocation" not in m:
        return
    displaced = any(
        a["first"]["region_id"] == a["second"]["region_id"] != b["region_id"]
        for a, b, *_ in _intersections(sem, claims, lines)
    )
    bands = (
        attribute
        and attribute["decisions"]
        and "region_units" not in row["binding"]
        and attribute["decisions"]["missing"] == []
        and recheck.recorded_units(attribute["binding"]) == recheck.UNITS
        and old.keys() == source.keys()
        and any(
            v["instance"] in {"compound", "distinct"} and v["semantic_role"] in _TRACK
            for v in old.values()
        )
    )
    if not (displaced or bands):
        return
    boxes, issues = screen.geometry(p, m["allocation"])
    # A distant overlap cannot contradict unique local containment. No
    # adjustment or ambiguous actor can contribute to one of these proofs.
    if issues - {"substantial_overlap_pairs"} or m["allocation"]["allocation_px"]:
        return
    boxes = {
        k: [a * b for a, b in zip(z, p["deskew_wh"] * 2, strict=True)] for k, z in boxes.items()
    }
    _, hulls, _ = extents._geometry(page)
    if displaced:
        yield from _placed(sem, claims, lines, boxes, hulls)
    if bands:
        b = attribute["binding"]
        check(
            address(b) == address(m)
            and b["task"] == recheck.ATTRIBUTE_TASK
            and b["selection"] == PARENT
            and b["membership"] == scope.MEMBERSHIP
            and b["raster"] == page["raster_sha256"]
            and type(attribute["call_id"]) is int
            and attribute["call_id"] > sem["refs"]["call_id"]
            and b["proposal_sha256"] == p["proposal_sha256"]
            and not attribute["errors"]
            and attribute["status"] == "answered"
            and attribute["training_approved"] is False,
            "Detached band review",
        )
        for r in _bands(source, old, claims, current, sem, boxes, hulls, attribute):
            yield dict(**r, attribute_sha256=sha(encode(attribute)))


def _inspect(p, m, lines, outputs, *, page=None, attribute=None, repair=False):
    source = {r["id"]: r for r in p["regions"]}
    sem = m["semantic"]
    current = {r["region_id"]: r["second"] for r in sem["regions"]}
    held = set()
    fields = defaultdict(set)
    tracks = set()
    events = []
    disputed = []
    attempts = []
    scope = subtype = False

    def track(rid, prior):
        for r in (source[rid], prior.get(rid), current[rid]):
            if r and r["semantic_role"] in _TRACK:
                tracks.add(_TRACK[r["semantic_role"]])

    reconciled = []
    for row, obs in outputs:
        n = row["call_id"]
        if obs is None:
            attempts.append(
                dict(
                    call_id=n,
                    response_sha256=row["response_sha256"],
                    readable_regions=0,
                    readable_native=0,
                    unattributable=True,
                )
            )
            continue
        old, claims = _claims(obs, source, lines)
        attempts.append(
            dict(
                call_id=n,
                response_sha256=row["response_sha256"],
                readable_regions=len(old),
                readable_native=len(claims),
            )
        )
        if repair and row["errors"] == ["malformed_or_duplicate_json"]:
            attempts[-1]["diagnostic_parse"] = "prose_control_only"
        corrections = (
            list(_corrections(p, m, page, source, old, current, claims, lines, row, attribute))
            if repair
            else []
        )
        reconciled.extend(dict(call_id=n, **r) for r in corrections)
        placed = {r["native_idx"] for r in corrections if r["reason"] == "unique_detector_envelope"}
        body = {r["id"] for r in corrections if r["reason"] == "continuous_grouped_body"}
        separate = {r["id"] for r in corrections if r["reason"] == "disjoint_secondary"}
        role = obs["page_role"]
        if role and role != p["page_role"] and role != sem["page_role"]["second"]:
            subtype = True
            if not {role, p["page_role"]} <= _RIDER:
                scope = True
        for rid, b in sorted(old.items()):
            a, c = source[rid], current[rid]
            # A retained adverse instance is already covered by cell_scope.
            # A different new defect cannot silently retire an older one.
            if c["instance"] in _PHYSICAL and (
                b["instance"] not in _PHYSICAL
                or (b["instance"], b["peer"]) == (c["instance"], c["peer"])
            ):
                continue
            peer = _peer(b, old)
            if b["instance"] in _PHYSICAL and rid not in body:
                held.add(rid)
                if peer:
                    held.add(peer)
                    track(peer, old)
                events.append(dict(call_id=n, id=rid, reason=b["instance"], peer=peer))
                track(rid, old)
                continue
            # Keep the sealed third-read policy for a panel already selected for two
            # consecutive failures. One technical failure is not corroboration of
            # an unknown instance. Its explicit conflicting fields still count.
            if not repair and b["instance"] == "unresolved" and c["instance"] != "unresolved":
                fields[rid].update(("semantic_role", "region_kind"))
                events.append(dict(call_id=n, id=rid, reason="unresolved_instance"))
            for k in ("semantic_role", "region_kind", "orientation"):
                if b[k] and b[k] != a[k] and b[k] != c[k]:
                    fields[rid].add(k)
                    if k == "semantic_role" and rid not in separate:
                        track(rid, old)
                    if k == "orientation":
                        fields[rid].add("caption_h_norm")
                    events.append(dict(call_id=n, id=rid, reason=k))
            # Only directly witnessed, same-role relationships count. A change of
            # primary alone can invert endpoints without changing the relation.
            # Reclassification of a secondary under a different role does
            # not by itself challenge a unanimously identified primary.
            if repair and peer and c["semantic_role"] == b["semantic_role"]:
                partner = current[peer]
                if (
                    c["instance"] == "primary"
                    and partner["semantic_role"]
                    and partner["semantic_role"] != b["semantic_role"]
                ):
                    fields[rid].add("semantic_role")
                    track(rid, old)
                    events.append(dict(call_id=n, id=rid, reason="lost_primary", peer=peer))
                # Neither a different root for the same group nor an unknown
                # relationship asserts a contradictory relation on this pair.
                if c["peer"] != peer and partner["peer"] != rid:
                    continue
            if peer and c["semantic_role"] == b["semantic_role"] == current[peer]["semantic_role"]:
                same = c["peer"] == peer and c["instance"] == b["instance"]
                reverse = (
                    current[peer]["peer"] == rid and current[peer]["instance"] == b["instance"]
                )
                if not (same or reverse):
                    for key in {rid, peer, c["peer"]} - {None}:
                        fields[key].add("semantic_role")
                        track(key, old)
                    events.append(dict(call_id=n, id=rid, reason="peer", peer=peer))
        for atom, b, i, lo, hi in _intersections(sem, claims, lines):
            a, c = atom["first"], atom["second"]
            original, prior, now = a["region_id"], b["region_id"], c["region_id"]
            if prior != original and prior != now and i not in placed:
                for k in {prior, original, now}:
                    held.add(k)
                    track(k, old)
                reason = "placement"
            elif (
                a["mask"] == "proposed"
                and not atom["proof_indices"]
                and "unresolved" not in {a["kind"], b["kind"], c["kind"]}
                and (a["kind"] in {"fixed", "issuer"}) == (c["kind"] in {"fixed", "issuer"})
                and (b["kind"] in {"fixed", "issuer"}) != (c["kind"] in {"fixed", "issuer"})
            ):
                reason = "stationery"
                fields[now].update(_CAPTIONS)
                if any(i in group for group in source[now]["table_column_headers"]):
                    track(now, old)
            else:
                continue
            disputed.append(
                dict(
                    native_idx=i,
                    start=lo,
                    end=hi,
                    call_id=n,
                    first_id=original,
                    prior_id=prior,
                    current_id=now,
                    reason=reason,
                )
            )
    return dict(
        **({"resolutions": reconciled} if repair else {}),
        attempts=attempts,
        blocked_regions=sorted(held),
        blocked_tracks=sorted(tracks),
        withheld_fields={r: sorted(fields[r]) for r in sorted(fields.keys() - held)},
        disputed_spans=disputed,
        objections=events,
        page_role_conflict=scope,
        withhold_page_role=subtype,
    )


def analyze(p, m, page, review, rejected, *, reconciliation=None, attribute=None):
    """Return local restrictions on an admitted second or third comparison only.

    The caller authenticates each ledger entry. For a twice-abstained reference
    pass the original (rejected) current record and its raw entry, never a derived
    object as review. For a normal comparison the effective and original digests
    coincide. An unsuccessful reading has no positive authority to limit.
    """
    derived = m.get("comparison_derivation") is not None
    if (
        not review
        or review["binding"]["attempt"] == 1
        or (not derived and review["decisions"] is None)
    ):
        check(
            not derived
            and reconciliation is None
            and (
                not rejected or (review and review["binding"]["attempt"] == 3 and review["errors"])
            ),
            "Unused cell objections",
        )
        return None
    lines, outputs = _history(p, m, page, review, rejected, reconciliation=reconciliation)
    second = review["binding"]["attempt"] == 2
    result = dict(
        _inspect(p, m, lines, outputs, page=page, attribute=attribute, repair=second),
        proposal_sha256=p["proposal_sha256"],
        review_sha256=m["semantic"]["refs"]["review_sha256"],
        plan_sha256=None if second else review["binding"]["plan_sha256"],
        training_approved=False,
    )
    if second:
        result["original_review_sha256"] = sha(encode(review))
    return result
