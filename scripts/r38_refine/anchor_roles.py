"""Reconfirm an existing role from a literal printed title and an entered value.

Use Index(plan, proposals).analyze(measurement, proposal, page, owners) after
the blind reads, on authenticated Inputs. No history is sent to any reader.
Only one-start training covers can contribute. A source-grade label, a
prior model output, or a repeated literal alone never supplies a role.

Only supported_role is admissible evidence and only for semantic_role.
The historical field index, native line IDs and diagnostics must stay private.
No inference of presence elsewhere, ownership class, title reuse or geometry.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict

from scripts.r38_supervision import controls, extents, history, history_evidence, store
from scripts.r38_supervision.store import PARENT, address, check, encode, sha

from . import verified_packet_history, verified_style

# These are affirmative English field declarations. No substring, office,
# carrier, page coordinate, numeric pattern or nearest-header heuristics.
# Joint fields (issue-place/date, vessel/voyage) have no one-field witness.
_FIELDS = {
    "shipper": ("parties.shipper.name", ("shipper",)),
    "consignee": ("parties.consignee.name", ("consignee",)),
    "delivery_agent": ("parties.deliveryAgent.name", ("delivery agent",)),
    "forwarding_agent": ("parties.forwardingAgent.name", ("forwarding agent",)),
    "notify": ("parties.notifyParties[0].name", ("notify", "notify party")),
    "booking_ref": ("bookingNumber", ("booking number", "booking no", "booking reference")),
    "bl_number": (
        "billOfLadingNumber",
        ("b/l no", "b/l number", "bill of lading number", "bill of lading no"),
    ),
    "vessel_only": ("transport.vesselName", ("vessel", "vessel name", "ocean vessel")),
    "voyage_only": ("transport.voyageNumber", ("voyage", "voyage number", "voyage no", "voy no")),
    "port_loading": ("route.portOfLoading.name", ("port of loading",)),
    "port_discharge": ("route.portOfDischarge.name", ("port of discharge",)),
    "place_receipt": ("route.placeOfReceipt.name", ("place of receipt",)),
    "place_delivery": ("route.placeOfDelivery.name", ("place of delivery",)),
    "final_dest": ("route.finalDestination.name", ("final destination",)),
    "place_of_issue": ("placeOfIssue.name", ("place of issue",)),
}


def modules():
    return [
        sys.modules[__name__],
        verified_packet_history,
        verified_style,
        history,
        history_evidence,
        controls,
        extents,
    ]


def _fold(text):
    """Case and separator folding only for title checks and collision vetoes."""
    return "".join(c for c in text.casefold() if c.isalnum())


_TITLES = {_fold(title): role for role, (_, heads) in _FIELDS.items() for title in heads}


def _strings(target, path=""):
    if isinstance(target, str):
        yield path, target
    elif isinstance(target, dict):
        for name, value in target.items():
            yield from _strings(value, f"{path}.{name}" if path else name)
    elif isinstance(target, list):
        for i, value in enumerate(target):
            yield from _strings(value, f"{path}[{i}]")


def _fields(target, bill_supported):
    """Retain unmodified typed strings. Account for competing paths, including addresses."""
    fields = dict(_strings(target))
    recipients = target.get("parties", {}).get("notifyParties", [])
    folded = {path: _fold(v) for path, v in fields.items()}
    result = {}
    for role, (path, _) in _FIELDS.items():
        if path not in fields:
            continue
        if role == "notify" and (len(recipients) != 1 or "sameAs" in recipients[0]):
            continue
        if role == "bl_number" and not bill_supported:
            continue
        token = folded[path]
        if token and not any(token in t for k, t in folded.items() if k != path):
            result[role] = fields[path]
    return result


def _load(faces):
    meta = store.manifest(history.OUT, [history, history_evidence])
    check(
        sha(encode(meta)) == controls.HISTORY_PIN and meta["use"] == "review_after_blind_read_only",
        "Changed historical control receipt",
    )
    sources = {}
    for r in store.table(history.OUT, "sources.jsonl", meta["files"]):
        s = r["sha256"]
        if len(r["starts"]) != 1 or (s, r["starts"][0]) not in faces or r["version"] == "none":
            continue
        key = s, r["starts"][0]
        check(
            s not in sources
            and r["split"] == "train"
            and r["group_id"] == faces[key]
            and r["training_approved"] is r["loss_mask"] is False,
            "Detached historical cover",
        )
        sources[s] = r
    bills = set()
    for r in store.table(history.OUT, "identifiers.jsonl", meta["files"]):
        s = r["sha256"]
        if s not in sources or r["kind"] != "bill" or r["status"] != "proposal" or r["reasons"]:
            continue
        source = sources[s]
        check(
            s not in bills
            and r["version"] == source["version"]
            and r["split"] == "train"
            and r["group_id"] == source["group_id"]
            and r["loss_mask"] is r["training_approved"] is False
            and [r["proposed_start"]] == source["starts"]
            and r["path"] == "billOfLadingNumber"
            and (r["version"] != "r34_anonymized" or r["corroborated_control"] is True),
            "Ambiguous historical identifier",
        )
        bills.add(s)
    result = {}
    for s, target in verified_packet_history._targets(sources):
        src = sources[s]
        version = "r27" if src["version"] == "r34_anonymized" else src["version"]
        result[s, src["starts"][0]] = (version, _fields(target, s in bills))
    return result


def _position(a, boxes):
    """Require full enclosure and no intersection with any competing cell."""
    x, y, u, v = a
    owners = []
    for rid, (left, top, right, bottom) in boxes.items():
        if left <= x < u <= right and top <= y < v <= bottom:
            owners.append(rid)
        elif min(u, right) > max(x, left) and min(v, bottom) > max(y, top):
            return None
    return owners[0] if len(owners) == 1 else None


def _evidence(m, p, page, owners, fields):
    sem = m["semantic"]
    lines = page["ocr_lines"]
    _, boxes, _ = extents._geometry(page)
    w, h = p["deskew_wh"]
    original = {
        r["id"]: [v * scale for v, scale in zip(r["box_norm_canonical"], (w, h, w, h), strict=True)]
        for r in p["regions"]
    }
    change = m["allocation"]
    check(
        change["proposal_sha256"] == p["proposal_sha256"]
        and change["training_approved"] is False
        and change["allocation_px"].keys() <= original.keys(),
        "Unbound anchor geometry",
    )
    cells = original | change["allocation_px"]
    tokens = [_fold(line["text"]) for line in lines]
    # Also veto mentions broken over consecutive native lines. This joined
    # string never supplies a value, a location or an affirmative match.
    joined = "".join(tokens)
    headings = Counter(_TITLES.get(t) for t in tokens)
    repeats = Counter(r["semantic_role"] for r in p["regions"])
    revised = Counter(r["second"]["semantic_role"] for r in sem["regions"] if r["second"])
    crops = {r["region_id"]: r for r in m["targeted"]["regions"]} if m["targeted"] else {}
    atoms = defaultdict(list)
    for a in owners["spans"]:
        q = sem["spans"][a["semantic_index"]]
        check(
            q["native_idx"] == a["native_idx"]
            and q["first"]["region_id"] == a["region_id"]
            and q["start"] <= a["start"] < a["end"] <= q["end"],
            "Unbound ownership atom",
        )
        atoms[a["native_idx"]].append(a)

    def uncontested(i, rid, kind):
        # A single read can leave the fine class unresolved. Its physical
        # line can still witness a role. Never turn this into an A4 label.
        end = 0
        text = lines[i]["text"]
        for a in atoms[i]:
            q = sem["spans"][a["semantic_index"]]
            check(
                a["region_id"] == rid and end <= a["start"] and not text[end : a["start"]].strip(),
                "Missing or moved anchor atom",
            )
            end = a["end"]
            if q["first"]["kind"] != kind or q["first"]["mask"] != "proposed":
                return False
            if (
                a["reasons"] == ["no_fine_class"]
                and a["kind"] == "unresolved"
                and a["layout_supported"] is False
                and not q["second"]
                and a["focus_index"] is None
            ):
                continue
            if not a["layout_supported"] or a["reasons"] or a["kind"] != kind:
                return False
        check(not text[end:].strip(), "Missing anchor suffix")
        return True

    for r, q, c in zip(p["regions"], sem["regions"], owners["captions"], strict=True):
        rid, role = r["id"], r["semantic_role"]
        check(
            rid == q["region_id"] == c["region_id"] and role == q["first"]["semantic_role"],
            "Detached region evidence",
        )
        reasons = []
        proof = None
        if role in fields:
            value = fields[role]
            token = _fold(value)
            ids = [i for i in r["clerk_line_ids"] if lines[i]["text"] == value]
            if len(ids) != 1:
                reasons.append("no_exact_whole_entry")
            elif joined.find(token) != joined.rfind(token):
                reasons.append("competing_mention")
            else:
                i = ids[0]
                path = _FIELDS[role][0]
                proof = dict(path=path, native_idx=i, caption_idx=None)
                if repeats[role] != 1:
                    reasons.append("repeated_role")
                if (
                    r["mixed_line_ids"]
                    or r["unresolved_line_ids"]
                    or len(r["static_line_ids"]) != 1
                    or (not path.startswith("parties.") and len(r["clerk_line_ids"]) != 1)
                    or any(boxes[j][1] <= boxes[i][1] for j in r["clerk_line_ids"] if j != i)
                ):
                    reasons.append("non_atomic_or_secondary_entry")
                else:
                    hidx = r["static_line_ids"][0]
                    proof["caption_idx"] = hidx
                    if _TITLES.get(tokens[hidx]) != role or headings[role] != 1:
                        reasons.append("no_unique_explicit_title")
                    if any(
                        _position(boxes[j], b) != rid for j in (hidx, i) for b in (original, cells)
                    ):
                        reasons.append("ambiguous_containment")
                    if not (
                        boxes[hidx][3] <= boxes[i][1]
                        or (boxes[hidx][2] <= boxes[i][0] and boxes[hidx][1] < boxes[i][3])
                    ):
                        reasons.append("no_distinct_preceding_title")
                    if any(r["ownership_confidence_mask"][str(j)] != "proposed" for j in (hidx, i)):
                        reasons.append("masked_title_or_entry")
        else:
            reasons.append("no_unique_typed_path")
        candidate = not reasons
        if candidate:
            other = q["second"]
            crop = crops.get(rid)
            if (
                other
                and (
                    other["semantic_role"] != role
                    or other["instance"] != "primary"
                    or revised[role] != 1
                )
            ) or (not other and sem["refs"]["review_sha256"]):
                reasons.append("disputed_or_failed_review")
            other_cell = any(
                key != rid and item["focus"] and item["focus"]["semantic_role"] == role
                for key, item in crops.items()
            )
            if other_cell or (
                crop
                and (
                    crop["semantic_role"]["status"] not in ("compatible", "not_requested")
                    or (
                        crop["focus"]
                        and (
                            crop["focus"]["relation"] != "alone"
                            or crop["focus"]["semantic_role"] != role
                        )
                    )
                )
            ):
                reasons.append("crop_disagreement")
            if (
                c.get("incoming_disputes")
                or not uncontested(proof["native_idx"], rid, "entry")
                or not uncontested(proof["caption_idx"], rid, "fixed")
            ):
                reasons.append("ownership_disagreement")
        yield dict(
            id=rid,
            candidate=candidate,
            proof=proof,
            reasons=reasons,
            supported_role=None if reasons else role,
        )


class Index:
    """Bind immutable target lines once for a complete paid extraction snapshot."""

    def __init__(self, plan, proposals):
        paid = {}
        faces = {}
        for k, p in proposals.items():
            a = plan.authority[k]
            if k not in plan.pages:
                check(
                    a["limited_review_eligible"] and a["use"] in ("local", "fixed"), "Outside scope"
                )
                continue
            plan.guard(k)
            db = plan.corpus.db
            check(
                a["annotation_eligible"] is True
                and not a["annotation_holds"]
                and not a["shipment_boundaries"]
                and a["training_approved"] is a["transfer_approved"] is False
                and p["split_binding"] == plan.corpus.groups[k]
                and p["native_ref"] == db.pages[k]
                and p["use"] == a["use"] == "bill"
                and p["role"] == a["role"]
                and p["split"] == a["split"] in ("train", "expansion")
                and p["raster_only"] is p["training_approved"] is False
                and p["attempts"]
                and all(
                    address(r["binding"]) == k
                    and r["binding"]["selection"] == PARENT
                    and r["binding"]["raster"] == p["raster_sha256"]
                    and r["call_id"] > 0
                    and r["status"] != "pending"
                    and r["training_approved"] is False
                    for r in p["attempts"]
                ),
                "Unpaid or restricted anchor source",
            )
            check(
                type(p["proposal_sha256"]) is str and p["proposal_sha256"], "Missing proposal pin"
            )
            paid[k] = p["proposal_sha256"]
            if p["role"] == "F" and p["split"] == "train":
                check(a["owner"] == list(k) and p["page_index"] == 0, "Not original bill cover")
                faces[k] = db.selected[k]["group_id"]
        self._paid = paid
        self._entries = _load(faces)

    def analyze(self, m, p, page, owners):
        key = address(m)
        check(
            self._paid.get(key) == p["proposal_sha256"]
            and owners["training_approved"] is owners["reuse_approved"] is False
            and (p["regions"] is None) == (owners["spans"] is None) == (owners["captions"] is None),
            "Detached historical role reading",
        )
        verified_style._bind(m, p, page)
        version = None
        if p["reader_errors"]:
            result = None
        elif key not in self._entries:
            result = [
                dict(
                    id=r["id"],
                    supported_role=None,
                    proof=None,
                    candidate=False,
                    reasons=["no_single_start_target"],
                )
                for r in p["regions"]
            ]
        else:
            version, fields = self._entries[key]
            result = list(_evidence(m, p, page, owners, fields))
        return dict(
            proposal_sha256=p["proposal_sha256"],
            version=version,
            regions=result,
            training_approved=False,
            reuse_approved=False,
        )
