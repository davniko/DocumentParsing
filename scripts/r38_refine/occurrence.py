"""Reconcile private V7 occurrence, read and manifest inventories.

The caller supplies the authenticated Evidence from verified_inputs.Inputs
and the complete physical-address manifest. This index neither reads payloads
nor certifies a field. A target link means that the primary manifest carries
a payload reference. Follow that reference only after separate certification.
The occurrence inventory is private, including on held records.

Native document order is authoritative. A sequence index, a logical page
index and an original physical address are distinct. A repeated legal sheet
is a sequence observation, never a proxy for another owner's reading.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from scripts.r38_supervision import store
from scripts.r38_supervision.store import address, check, encode, sha

from . import audit, cell_history, evidence, membership, scope

_RESTRICTED = {"validation", *membership.RESERVES}
_FIT_LANES = {"development", "known_form"}
_LANES = _RESTRICTED | {"fixed", "local_only"} | set(membership.LANES.values())
_DENIED = (
    "clerk_approved",
    "caption_reuse_approved",
    "transfer_approved",
    "packet_inheritance_approved",
    "unseen_evaluation_approved",
    "unmasked_training_approved",
)


def _boundaries(members, selected):
    """Keep hard shipment isolation separate from form exposure."""
    shipments = defaultdict(set)
    forms = defaultdict(set)
    sources = {}
    splits = defaultdict(set)
    pixels = {}
    for k, m in members.items():
        src = selected[k]
        lane = m["annotation_lane"]
        g, f = m["split_group_id"], m["isolation_group_id"]
        check(
            g
            and f
            and address(m) == address(src) == k
            and all(m[x] == src[x] for x in ("use", "owner", "split", "role", "raster_sha256"))
            and m["raster_only"] is src["raster_only"]
            and src["artwork"] == "primary"
            and src["training_approved"]
            is m["training_approved"]
            is m["transfer_approved"]
            is False
            and sources.setdefault(k[0], (g, f)) == (g, f)
            and pixels.setdefault(src["original_pixel_sha256"], k) == k,
            "Detached or repeated primary artwork",
        )
        policy = membership._permission(m, m["shipment_boundaries"], False)
        check(
            policy.items() <= m.items()
            and m["annotation_eligible"] is policy["annotation_eligible"]
            and m["limited_review_eligible"] is policy["limited_review_eligible"]
            and lane in _LANES
            and bool(m["shipment_boundaries"]) == (lane in _RESTRICTED)
            and (
                not m["annotation_eligible"]
                or (
                    not m["raster_only"]
                    and bool(m["isolation_boundaries"]) == (lane == "known_form")
                    and not (
                        set(m["collision_signals"])
                        - ({"isolated_span", "span_set"} if m["role"] == "L" else {"isolated_span"})
                    )
                )
            ),
            "Unsafe annotation permission",
        )
        shipments[g].add((lane, f))
        splits[g].add(m["split"])
        forms[f].add(lane)
    # Local-only material can belong to a usable shipment. That never
    # licenses the restricted artwork. Train/expansion are source strata.
    for group in shipments.values():
        lanes, ids = zip(*group, strict=True)
        check(
            len(set(ids)) == 1 and (not set(lanes) & _RESTRICTED or len(group) == 1),
            "Shipment leakage",
        )
    for lanes in forms.values():
        check(
            (not lanes & membership.RESERVES or len(lanes) == 1)
            and not (
                {"development", "sparse_review"} & lanes and {"known_form", "validation"} & lanes
            ),
            "Form leakage",
        )
    return pixels, dict(
        shipments=len(shipments),
        isolation_groups=len(forms),
        cross_stratum_shipments=sum(len(v) > 1 for v in splits.values()),
        known_validation_forms=sum(
            {"known_form", "validation"} <= lanes for lanes in forms.values()
        ),
    )


def _aliases(members, pixels):
    """Read only pinned selection metadata. Never expose the donor address."""
    aliases = {}
    counts = Counter()
    for d in store.selected("decisions"):
        for r in d["occurrences"]:
            if r["artwork"] == "primary":
                continue
            key = address(r)
            base = members[tuple(r["owner"])]
            check(
                key not in aliases
                and key not in members
                and r["artwork"] in ("repeat", "reserved")
                and r["role"] == "L"
                and r["training_approved"] is False
                and address(d) == tuple(r["owner"])
                and all(r[x] == base[x] for x in ("owner", "split", "use")),
                "Unbound sequence occurrence",
            )
            hit = pixels.get(r["original_pixel_sha256"])
            if r["artwork"] == "repeat":
                check(
                    hit is not None
                    and members[hit]["role"] == "L"
                    and members[hit]["isolation_group_id"] == base["isolation_group_id"]
                    and (members[hit]["split"] == "val") == (base["split"] == "val"),
                    "Unverified or cross-boundary repeated artwork",
                )
                counts["repeat_cross_lane"] += (
                    members[hit]["annotation_lane"] != base["annotation_lane"]
                )
            elif hit is not None:
                check(
                    members[hit]["annotation_lane"] in _RESTRICTED and members[hit]["role"] == "L",
                    "Reserved artwork in eligible inventory",
                )
                counts["reserved_matches_restricted"] += 1
            else:
                counts["reserved_no_primary"] += 1
            aliases[key] = r
    return aliases, dict(counts)


def _attempts(last):
    prior = []
    while last is not None:
        prior.append(last)
        last = last["previous_attempt"]
    return reversed(prior)


def _ids(kind, attempts, k, m, row, calls, pair=None):
    ids = []
    for n, item in enumerate(attempts, start=1):
        serial, bound = item["call_id"], item["binding"]
        check(
            type(serial) is int
            and serial > 0
            and serial not in calls
            and (not ids or serial > ids[-1])
            and type(bound["attempt"]) is int
            and bound["attempt"] == n
            and item["status"] != "pending"
            and item["training_approved"] is False
            and address(bound) == k
            and bound["selection"] == store.PARENT
            and bound["raster"] == m["raster_sha256"]
            and bound.get("first_page") == pair
            and bound.get("task") == kind
            and ("membership" not in bound or bound["membership"] == scope.MEMBERSHIP)
            and (
                kind not in ("limited_read", "focus_review", "attribute_review")
                or "membership" in bound
            )
            and (
                kind not in ("cell_review", "focus_review", "attribute_review")
                or bound["proposal_sha256"] == row["proposal_sha256"]
            ),
            "Duplicate, pending or detached read",
        )
        calls[serial] = kind or ("pair" if pair else "bill_read"), item["status"]
        ids.append(serial)
    return ids


def _readings(s, k, m, row, final, calls):
    p = s.proposals.get(k)
    limited = m["limited_review_eligible"]
    eligible = m["annotation_eligible"] or limited
    check(
        (p is None or eligible)
        and (not final or not eligible or p is not None)
        and (
            (k not in s.checks and k not in s.focus and k not in s.attributes)
            or (p is not None and m["annotation_eligible"] and not p["reader_errors"])
        ),
        "Missing or unauthorized page reading",
    )
    primary = _ids(
        "limited_read" if limited else None, p["attempts"] if p else (), k, m, row, calls
    )
    extra = s.attributes.get(k)
    cells = cell_history.attempts(k, s.checks.get(k), m, extra, k in s.focus)
    review = _ids("cell_review", cells, k, m, row, calls)
    focus = _ids("focus_review", _attempts(s.focus.get(k)), k, m, row, calls)
    attributes = _ids("attribute_review", _attempts(extra), k, m, row, calls)
    attribute_status = "unrequested"
    if extra is not None:
        check(
            m["annotation_lane"] in _FIT_LANES
            and p["stratum"] != "exposed"
            and bool(extra["errors"]) == (extra["decisions"] is None),
            "Restricted or contradictory attribute reading",
        )
        attribute_status = "failed" if extra["errors"] else "parsed"
    need = m["annotation_eligible"] and m["role"] in ("R", "L")
    owner = m["owner"] if need else None
    pair = s.pairs.get(k)
    status = "awaiting" if need else "not_required"
    ids = []
    check(
        bool(primary) == (p is not None)
        and (p is None or ("sequence_check" in p) == (pair is not None))
        and (pair is None or (need and p is not None and tuple(owner) in s.proposals))
        and not (final and need and pair is None),
        "Missing or unauthorized comparison",
    )
    if pair is not None:
        face = [*owner, s.members[tuple(owner)]["raster_sha256"]]
        ids = _ids(None, _attempts(pair), k, m, row, calls, face)
        check(
            pair["call_id"] == p["sequence_check"]["call_id"]
            and p["sequence_check"]["evidence_sha256"] == sha(encode(pair))
            and bool(pair["errors"]) == (pair["parsed"] is None),
            "Changed pair outcome",
        )
        status = "failed" if pair["errors"] else "parsed"
    check(
        row.get("pair_call_id") == (ids[-1] if ids else None)
        and row.get("review_call_id") == (review[-1] if review else None)
        and row.get("attribute_call_id") == (attributes[-1] if attributes else None),
        "Unbound review link",
    )
    return dict(
        primary_call_ids=primary,
        review_call_ids=review,
        focus_call_ids=focus,
        attribute_call_ids=attributes,
        attribute_status=attribute_status,
        pair_call_ids=ids,
        pair_status=status,
        pair_owner=owner,
    )


def _manifest(s, k, m, item, row, final):
    p = s.proposals.get(k)
    page = s.pages[k]
    audit_row = audit.status(m, p, row["measurement"])
    decision = audit_row.pop("decision")
    del audit_row["training_approved"]
    check(
        audit_row.items() <= row.items()
        and address(page) == k
        and page["training_approved"] is False
        and row["source_decision"] == decision
        and row["native_record_sha256"]
        == item["native_record_sha256"]
        == page["native_ref"]["record_sha256"]
        and row["proposal_sha256"] == item["proposal_sha256"] == page["proposal_sha256"]
        and item["stage_status"]
        == page["stage_status"]
        == (p["stage_status"] if p else "unrequested")
        and (
            p is None
            or (
                evidence.origin(p) == k
                and p["training_approved"] is False
                and bool(p["reader_errors"]) == (p["stage_status"] == "reader_failed")
            )
        )
        and all(
            row[x] == m[x]
            for x in ("family_verified", "benchmark24_block", "prior_reader_block", "raster_sha256")
        )
        and all(row[x] is False for x in _DENIED),
        "Unbound or elevated primary manifest",
    )
    route = row["route"]
    if decision in ("bill_reader_failed", "bill_measured"):
        expected = "review" if row["blocks"] else "measurements" if row["joint_gaps"] else "joint"
        check(
            row["observation"] is not None
            and route == expected
            and (row["joint_gaps"] is None) == bool(row["blocks"])
            and (decision != "bill_reader_failed" or "reader_errors" in row["blocks"]),
            "Incorrect bill disposition",
        )
    else:
        check(route == decision and row.get("observation") is None, "Unauthorized observation")
    target = route in ("measurements", "joint")
    check(
        (row["target"] is not None) == target
        and (
            not target
            or (decision == "bill_measured" and (not final or m["annotation_lane"] in _FIT_LANES))
        )
        and (
            "field_supervision_approved" not in row
            or row["field_supervision_approved"] is (final and target)
        )
        and row["training_approved"] is (final and route == "joint"),
        "Unapproved or missing layout payload",
    )


def analyze(s, manifest, *, final):
    """Return private occurrence rows and aggregate counts. No external I/O or grants."""
    db = s.plan.corpus.db
    n = s.meta["counts"]
    keys = s.members.keys()
    check(
        type(final) is bool
        and keys == db.pages.keys() == db.selected.keys() == s.pages.keys() == manifest.keys()
        and len(keys) == n["pages"]
        and len(s.docs) == len(db.documents) == n["documents"]
        and s.proposals.keys() <= keys
        and len(s.proposals) == n["attempted"]
        and (s.checks.keys() | s.focus.keys() | s.pairs.keys() | s.attributes.keys())
        <= s.proposals.keys(),
        "Incomplete accounting scope",
    )
    pixels, isolation = _boundaries(s.members, db.selected)
    aliases, overlap = _aliases(s.members, pixels)
    seen = set()
    docs = set()
    calls = {}
    rows = []
    for native in db.documents:
        doc_id = native["pdf_id"]
        doc = s.docs[doc_id]
        first = evidence.origin(native["pages"][0])
        base = s.members[first]
        check(
            doc_id not in docs
            and doc["training_approved"] is False
            and doc["n_occurrences"] == len(doc["pages"]) == len(native["pages"])
            and all(doc[x] == v for x, v in native.items() if x != "pages")
            and all(
                doc[x] == base[x]
                for x in ("split_group_id", "isolation_group_id", "owner", "use", "split")
            )
            and native["sequence_observed"] is (doc["owner"] is not None)
            and native["pages"][0]["artwork"] == "primary"
            and (
                doc["owner"] == list(first) if doc["sequence_observed"] else doc["use"] == "fixed"
            ),
            "Detached native document",
        )
        docs.add(doc_id)
        for pos, (entry, item) in enumerate(zip(native["pages"], doc["pages"], strict=True)):
            k = evidence.origin(entry)
            artwork = entry["artwork"]
            check(
                k not in seen
                and entry.items() <= item.items()
                and (
                    entry["role"] in (("R", "L") if pos else ("F",))
                    if doc["sequence_observed"]
                    else entry["role"] == "reference"
                )
                and entry["page_index"] == (pos if doc["sequence_observed"] else k[1]),
                "Duplicate or misordered occurrence",
            )
            seen.add(k)
            if artwork == "primary":
                m = s.members[k]
                check(
                    m["logical_index"] == entry["page_index"]
                    and m["raster_sha256"] == entry["raster_sha256"]
                    and m["role"] == entry["role"]
                    and m["pdf_id"] == doc_id
                    and s.pages[k]["native_ref"] == db.pages[k]
                    and all(
                        m[x] == base[x]
                        for x in (
                            "owner",
                            "use",
                            "split",
                            "split_group_id",
                            "isolation_group_id",
                            "annotation_lane",
                        )
                    ),
                    "Unbound member",
                )
                row = manifest[k]
                _manifest(s, k, m, item, row, final)
                links = _readings(s, k, m, row, final, calls)
                route, decision = row["route"], row["source_decision"]
                approved = row["training_approved"]
            else:
                check(
                    k not in keys
                    and k in aliases
                    and aliases[k]["artwork"] == artwork
                    and aliases[k]["owner"] == doc["owner"]
                    and entry["role"] == "L"
                    and item["stage_status"] == "sequence_only"
                    and item["proposal_sha256"] is None
                    and not item["controls"]
                    and "raster_sha256" not in item
                    and "native_record_sha256" not in item,
                    "Invalid sequence-only member",
                )
                links = dict(
                    primary_call_ids=[],
                    review_call_ids=[],
                    focus_call_ids=[],
                    attribute_call_ids=[],
                    attribute_status="unrequested",
                    pair_call_ids=[],
                    pair_status="not_required",
                    pair_owner=None,
                )
                route = decision = "sequence_only"
                approved = False
            rows.append(
                dict(
                    sha256=k[0],
                    page_index=k[1],
                    pdf_id=doc_id,
                    sequence_index=pos,
                    logical_index=entry["page_index"],
                    artwork=artwork,
                    role=entry["role"],
                    owner=doc["owner"],
                    use=doc["use"],
                    split=doc["split"],
                    annotation_lane=base["annotation_lane"],
                    split_group_id=doc["split_group_id"],
                    isolation_group_id=doc["isolation_group_id"],
                    stage_status=item["stage_status"],
                    source_decision=decision,
                    route=route,
                    **links,
                    target_present=route in ("measurements", "joint"),
                    training_approved=approved,
                )
            )
    check(
        docs == s.docs.keys()
        and seen == keys | aliases.keys()
        and len(rows) == n["occurrences"]
        and calls.keys() == set(range(1, n["calls"] + 1))
        and Counter(status for _, status in calls.values()) == n["calls_by_outcome"],
        "Missing occurrences or broken reader ledger coverage",
    )
    counts = dict(
        occurrences=len(rows),
        primaries=len(keys),
        documents=len(docs),
        calls=dict(Counter(task for task, _ in calls.values())),
        artwork=dict(Counter(r["artwork"] for r in rows)),
        routes=dict(Counter(r["route"] for r in rows)),
        lanes=dict(Counter(r["annotation_lane"] for r in rows)),
        pairs=dict(Counter(r["pair_status"] for r in rows)),
        attributes=dict(Counter(r["attribute_status"] for r in rows)),
        isolation=isolation,
        aliases=overlap,
    )
    return rows, counts
