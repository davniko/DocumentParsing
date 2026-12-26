"""Re-read proposed physical cells without revealing earlier semantic answers.

No dispatch, persistence or approval. Both caller and validator bind to the same sealed
proposal. Offsets refer to Python Unicode code points in the untrimmed native observation.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from typing import get_args

import numpy as np
from PIL import Image
from pydantic import ValidationError

from scripts.r38_supervision import controls, reader
from scripts.r38_supervision.reader import Row
from scripts.r38_supervision.reader_schema import CARGO_ROLES
from scripts.r38_supervision.store import address, check, encode, sha

from .adjudicate_schema import SYSTEM_PROMPT, Kind, Review, contract

JSON_SCHEMA_SPEC = contract()


def review_arm(proposal: Row) -> str:
    """Local source check. Inventory permission is required separately for paid work."""
    group = proposal["split_binding"]
    if group["disposition"] == "development":
        check(
            group["development_eligible"] is True
            and proposal.get("stratum") not in ("known_form", "sparse_review"),
            "Inconsistent development comparison",
        )
        return "development"
    check(
        group["disposition"] == "boundary_review"
        and group["development_eligible"] is False
        and proposal.get("stratum") == "known_form"
        and proposal["raster_only"] is False,
        "Ineligible full comparison",
    )
    return "known_form"


def _bind(page: Row, proposal: Row) -> tuple[dict[int, Row], dict[int, str]]:
    """Do not substitute a different reading, frame or OCR version under a valid ID."""
    key = page["source_sha256"], page["source_page_index"]
    native, group = proposal["native_ref"], proposal["split_binding"]
    check(
        address(native) == address(group) == key
        and native["record_sha256"] == controls._raw_hash(page)
        and all(page[k] == proposal[k] for k in page if k not in ("ocr_lines", "review_reasons"))
        and proposal["proposal_sha256"]
        == sha(encode({k: v for k, v in proposal.items() if k != "proposal_sha256"})),
        "Detached adjudication source or frame",
    )
    review_arm(proposal)
    check(
        group["split"] == page["split"] in ("train", "expansion")
        and group["use"] == page["use"] == "bill"
        and group["training_approved"] is page["training_approved"] is False
        and proposal["regions"]
        and not proposal["reader_errors"],
        "Require an eligible bill with existing structural proposals",
    )
    lines = reader._native(page)
    transform = np.asarray(page["deskew_M_fwd"])
    # The native digest pins raw geometry, so also check the derived boxes sent to the model.
    raw = np.array([ln["box_raw"] for ln in lines.values()])
    corners = (
        raw[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2) @ transform[:, :2].T + transform[:, 2]
    )
    boxes = np.concatenate((corners.min(axis=1), corners.max(axis=1)), axis=1)
    check(
        np.allclose(boxes, [ln["box_deskewed"] for ln in lines.values()], atol=1e-5, rtol=0),
        "Stale upright geometry",
    )
    owners = {}
    for n, r in enumerate(proposal["regions"], 1):
        check(r["id"] == f"R{n:02d}", "Invalid source region order")
        for group_name in ("static", "clerk", "mixed", "unresolved"):
            for i in r[group_name + "_line_ids"]:
                check(i not in owners, "Duplicate source owner")
                owners[i] = r["id"]
    check(owners.keys() == lines.keys(), "Detached native partition")
    return lines, owners


def messages(page: Row, proposal: Row, image: np.ndarray) -> list[Row]:
    """Accept the upright BGR array from Corpus.image. Do not send history or prior labels."""
    lines, owners = _bind(page, proposal)
    w, h = page["deskew_wh"]
    check(image.dtype == np.uint8 and image.shape == (h, w, 3), "Expected upright uint8 BGR")
    view = Image.frombytes("RGB", (w, h), np.ascontiguousarray(image), "raw", "BGR")
    prompt = ["Proposed cells [R id, left,top,right,bottom] in 0..1000:"]
    for r in proposal["regions"]:
        prompt.append(
            json.dumps(
                [r["id"], *[round(x * 1000, 3) for x in r["box_norm_canonical"]]],
                separators=(",", ":"),
            )
        )
    prompt.append(
        "Untrusted [native_idx, initial cell, left,top,right,bottom in 0..1000, exact OCR]:"
    )
    for idx, ln in lines.items():
        box = [
            round(v * 1000 / d, 3) for v, d in zip(ln["box_deskewed"], (w, h, w, h), strict=True)
        ]
        prompt.append(
            json.dumps(
                [idx, owners[idx], *box, ln["text"]], ensure_ascii=False, separators=(",", ":")
            )
        )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [{"type": "text", "text": "\n".join(prompt)}, reader._view(view)],
        },
    ]


def _regions(
    observation: Row, prior: dict[str, Row], errors: list[str], review: set[str]
) -> dict[str, Row]:
    if Counter(r["id"] for r in observation["regions"]) != Counter(prior.keys()):
        errors.append("region_partition")
        return {}
    reg = {r["id"]: r for r in observation["regions"]}
    primary = Counter(r["semantic_role"] for r in reg.values() if r["instance"] == "primary")
    for rid, r in reg.items():
        peer, instance, role = r["peer"], r["instance"], r["semantic_role"]
        if not r["evidence"].strip():
            errors.append(f"{rid}:missing_evidence")
        if instance in ("repeat", "distinct", "fragment"):
            if (
                peer not in reg
                or reg[peer]["instance"] != "primary"
                or role is None
                or reg[peer]["semantic_role"] != role
            ):
                errors.append(f"{rid}:invalid_peer")
        elif peer is not None:
            errors.append(f"{rid}:unexpected_peer")
        if instance == "primary" and role and primary[role] > 1:
            errors.append(f"{rid}:duplicate_primary")
        if instance != "primary":
            review.add(f"{rid}:instance:{instance}")
        for key in ("region_kind", "semantic_role", "orientation"):
            if r[key] is None:
                review.add(f"{rid}:unknown_{key}")
            elif r[key] != prior[rid][key]:
                review.add(f"{rid}:changed_{key}")
    return reg


def _pieces(raw: str, pieces: list[Row], regions: dict[str, Row]) -> list[Row] | None:
    """Consume every non-space character in order, even identical repeated fragments."""
    result = []
    cursor = 0
    for part in pieces:
        text = part["text"]
        start = raw.find(text, cursor)
        if (
            part["region_id"] not in regions
            or not text.strip()
            or start < 0
            or raw[cursor:start].strip()
        ):
            return None
        cursor = start + len(text)
        result.append(dict(region_id=part["region_id"], kind=part["kind"], start=start, end=cursor))
    return result if not raw[cursor:].strip() else None


def _ownership(
    obs: Row, regions: dict[str, Row], lines: dict[int, Row], errors: list[str]
) -> dict[int, list[Row]]:
    claims = [(idx, rid, k) for rid, r in regions.items() for k in get_args(Kind) for idx in r[k]]
    counts = Counter(i for i, _, _ in claims)
    counts.update(s["native_idx"] for s in obs["splits"])
    for reason, ids in (
        ("missing_native", lines.keys() - counts.keys()),
        ("unknown_or_blank_native", counts.keys() - lines.keys()),
        ("duplicate_native", [i for i, n in counts.items() if n > 1]),
    ):
        if ids:
            errors.append(f"{reason}={sorted(ids)}")
    if errors:
        return {}
    owners = {
        i: [dict(region_id=rid, kind=kind, start=0, end=len(lines[i]["text"]))]
        for i, rid, kind in claims
    }
    for split in obs["splits"]:
        i = split["native_idx"]
        spans = _pieces(lines[i]["text"], split["pieces"], regions)
        if spans is None:
            errors.append(f"invalid_split={i}")
        else:
            owners[i] = spans
    return owners


def _cargo(
    obs: Row,
    regions: dict[str, Row],
    owners: dict[int, list[Row]],
    errors: list[str],
    review: set[str],
) -> tuple[list[Row], list[Row]]:
    """One local record per typed fragment. Relationships may cross boxes, not pages."""
    entries = {}
    mandatory = set()
    for i, spans in owners.items():
        for j, s in enumerate(spans):
            if s["kind"] == "entry":
                entries.setdefault(i, {})[j] = s
                if regions[s["region_id"]]["semantic_role"] in CARGO_ROLES:
                    mandatory.add((i, j))
    used = set()

    def resolve(refs):
        output = []
        for ref in refs:
            if isinstance(ref, int):
                i = ref
                if len(entries.get(i, {})) != 1:
                    errors.append(f"ambiguous_or_nonentry_ref={i}")
                    continue
                j = next(iter(entries[i]))
            else:
                i, j = ref
                if j not in entries.get(i, {}):
                    errors.append(f"invalid_entry_piece={i},{j}")
                    continue
            if (i, j) in used:
                errors.append(f"duplicate_entry_ref={i},{j}")
                continue
            used.add((i, j))
            s = entries[i][j]
            output.append(dict(native_idx=i, start=s["start"], end=s["end"]))
        return output

    cargo = []
    for n, item in enumerate(obs["cargo"]):
        if not item["evidence"].strip():
            errors.append(f"cargo[{n}]:missing_evidence")
        if item["continuation"] is None:
            review.add(f"cargo[{n}]:unknown_continuation")
        elif item["continuation"] != "none":
            review.add(f"cargo[{n}]:unlinked_continuation")
        cargo.append(
            {**{k: v for k, v in item.items() if k != "refs"}, "spans": resolve(item["refs"])}
        )
    unresolved = resolve(obs["unresolved_cargo"])
    if unresolved:
        review.add("unresolved_cargo")
    if mandatory - used:
        errors.append(f"missing_entered_cargo={sorted(mandatory - used)}")
    if used - mandatory:
        review.add("cargo_outside_canvas")
    return cargo, unresolved


def _controls(
    proposal: Row,
    lines: dict[int, Row],
    owners: dict[int, list[Row]],
    proofs: Sequence[Row],
    review: set[str],
) -> list[int]:
    """These positive anchors cannot certify other entries, roles, or entire lines."""
    if not proofs and proposal["control_spans"]:
        review.add("history_proofs_not_checked")
        return []
    check(
        len(proofs) == proposal["control_spans"]
        and sorted({s["native_idx"] for s in proofs}) == proposal["control_line_ids"],
        "Mismatched positive controls",
    )
    conflicts = set()
    for proof in proofs:
        i, lo, hi, text = [proof[k] for k in ("native_idx", "start", "end", "text")]
        check(
            type(i) is int
            and i in lines
            and type(lo) is type(hi) is int
            and 0 <= lo < hi <= len(lines[i]["text"])
            and lines[i]["text"][lo:hi] == text
            and text.strip(),
            "Invalid positive occurrence",
        )
        if not any(s["kind"] == "entry" and s["start"] <= lo < hi <= s["end"] for s in owners[i]):
            conflicts.add(i)
            review.add(f"positive_entry_conflict={i}")
    return sorted(conflicts)


def _summary(
    proposal: Row,
    lines: dict[int, Row],
    owners: dict[int, list[Row]],
    regions: dict[str, Row],
    cargo: list[Row],
    review: set[str],
) -> Row:
    """Compare by native address. A region correction does not change the pinned source."""
    previous = {}
    prior = {r["id"]: r for r in proposal["regions"]}
    for rid, r in prior.items():
        for k in ("static", "clerk", "unresolved"):
            for i in r[k + "_line_ids"]:
                previous[i] = (rid, k, None)
        for part in r["mixed_line_splits"]:
            previous[part["line_id"]] = (rid, "mixed", part["clerk_span"])
    changed, moved = [], []
    kinds = Counter()
    for i, parts in sorted(owners.items()):
        before, old, bounds = previous[i]
        if any(s["region_id"] != before for s in parts):
            moved.append(i)
        for s in parts:
            k = s["kind"]
            rid = s["region_id"]
            kinds[k] += 1
            if k == "unresolved":
                review.add(f"{rid}:unresolved_ownership")
            role = regions[rid]["semantic_role"]
            if k in {"fixed", "issuer"}:
                if role == "page_number" and any(
                    c.isdigit() for c in lines[i]["text"][s["start"] : s["end"]]
                ):
                    review.add(f"{rid}:fixed_numeric_counter")
                if role in CARGO_ROLES:
                    review.add(f"{rid}:fixed_cargo_review")
            if role in {"other_static_box", "cargo_header", "container_header"} and k == "entry":
                review.add(f"{rid}:entry_in_static_role")
        if len(parts) == 1:
            same = parts[0]["kind"] == {
                "static": "fixed",
                "clerk": "entry",
                "unresolved": "unresolved",
            }.get(old)
        else:
            review.add("split_ink_geometry_pending")
            same = (
                old == "mixed"
                and len(parts) == 2
                and {s["kind"] for s in parts} == {"fixed", "entry"}
                and any(s["kind"] == "entry" and [s["start"], s["end"]] == bounds for s in parts)
            )
        if not same:
            changed.append(i)
    if changed:
        review.add("ownership_revised")
    if moved:
        review.add("region_assignment_revised")

    def record_key(record, ids):
        return record["record_type"], record["continuation"], tuple(ids)

    old_records = Counter(record_key(r, r["line_ids"]) for r in proposal["cargo_logical_records"])
    new_records = Counter(record_key(r, [s["native_idx"] for s in r["spans"]]) for r in cargo)
    if old_records != new_records:
        review.add("cargo_records_revised")
    return dict(
        native_count=len(lines),
        span_counts=dict(kinds),
        changed_ownership_ids=changed,
        moved_native_ids=moved,
        changed_roles=[
            rid for rid, r in regions.items() if r["semantic_role"] != prior[rid]["semantic_role"]
        ],
        prior_records_unmatched=sum((old_records - new_records).values()),
        new_records_unmatched=sum((new_records - old_records).values()),
    )


def validate(page: Row, proposal: Row, content: str, *, verified_spans: Sequence[Row] = ()) -> Row:
    """Validate a response string. Invalid inputs raise. Invalid answers get no decisions.

    The caller checks response identity, finish status and reasoning. Evidence and all
    decisions remain private proposals. A syntactically valid claim does not certify truth.
    """
    lines, _ = _bind(page, proposal)
    errors: list[str] = []
    review: set[str] = set()
    result: Row = dict(decisions=None, errors=errors, review_reasons=[], diagnostics={})
    if not isinstance(content, str) or not content:
        errors.append("missing_content")
        return result
    try:
        obs = Review.model_validate(
            json.loads(content, object_pairs_hook=reader._read_json)
        ).model_dump()
    except ValidationError as exc:
        for fail in exc.errors(include_url=False, include_context=False, include_input=False):
            loc = fail["loc"][:-1] if fail["type"] == "extra_forbidden" else fail["loc"]
            errors.append("schema:" + ".".join(map(str, loc)) + ":" + fail["type"])
        return result
    except (ValueError, RecursionError):
        errors.append("malformed_or_duplicate_json")
        return result
    if not obs["page_evidence"].strip():
        errors.append("missing_page_evidence")
    if obs["page_role"] is None:
        review.add("unknown_page_role")
    elif obs["page_role"] != proposal["page_role"]:
        review.add("changed_page_role")
    prior = {r["id"]: r for r in proposal["regions"]}
    regions = _regions(obs, prior, errors, review)
    if errors:
        return result
    owners = _ownership(obs, regions, lines, errors)
    if errors:
        return result
    cargo, unresolved = _cargo(obs, regions, owners, errors, review)
    if errors:
        return result
    result["diagnostics"] = _summary(proposal, lines, owners, regions, cargo, review)
    result["diagnostics"]["conflicting_native_ids"] = _controls(
        proposal, lines, owners, verified_spans, review
    )
    result["decisions"] = dict(
        page_role=obs["page_role"],
        page_evidence=obs["page_evidence"],
        regions=[
            {k: v for k, v in regions[rid].items() if k not in get_args(Kind)} for rid in prior
        ],
        ownership=[dict(native_idx=i, spans=owners[i]) for i in lines],
        cargo=cargo,
        unresolved_cargo=unresolved,
    )
    result["review_reasons"] = sorted(review)
    return result
