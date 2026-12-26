"""Rebind active R34 native replays to the R35 direct task. Every map is source-local.

A replay supplies the actual values and physical occurrences. A separate, reviewed
family map supplies the roles and interpretation of those occurrences. No original
literal is searched and replaced across the document.
"""

from __future__ import annotations

import copy
import hashlib
import re
from functools import lru_cache

from document_ocr.labeling_agents.r35_validation_gold import (
    PrintedCaseIndex,
    _iter_literal_case_fields,
)
from document_ocr.training.tasks import get_training_task
from scripts.r38_baseline.native_rider import omit_mixed_sums


class Hold(ValueError):
    """The projected document has insufficient evidence for the requested supervision."""


# R34 category to current orthogonal axes. A plain family is allowed only if
# explicitly enumerated below. New legacy categories fail closed.
_PLAIN = set(
    [
        "BAG",
        "BALE",
        "BIN",
        "BLOCK",
        "BOX",
        "BUNDLE",
        "CARTON",
        "CASE",
        "COIL",
        "CRATE",
        "DRUM",
        "FLEXIBAG",
        "FLEXITANK",
        "INTERMEDIATE_BULK_CONTAINER",
        "LOT",
        "OCTABIN",
        "PACKAGE",
        "PALLET",
        "PARCEL",
        "PIECE",
        "RACK",
        "REEL",
        "ROLL",
        "SACK",
        "SET",
        "SKID",
        "SLAB",
        "UNIT",
        "VEHICLE",
    ]
)
_TYPED = {
    "BAG_JUMBO": ("BAG", None, "JUMBO"),
    "BAG_PAPER": ("BAG", "PAPER", None),
    "BAG_PAPER_MULTI_WALL": ("BAG", "PAPER", "MULTI_WALL"),
    "BAG_PLASTIC": ("BAG", "PLASTIC", None),
    "BAG_SUPER_BULK": ("BAG", None, "SUPER_BULK"),
    "BALE_NON_COMPRESSED": ("BALE", None, "NON_COMPRESSED"),
    "BOX_FIBREBOARD": ("BOX", "FIBREBOARD", None),
    "BOX_WOODEN_NATURAL_WOOD_ORDINARY": ("BOX", "WOOD", None),
    "BULK_LIQUID": ("BULK", None, "LIQUID_BULK"),
    "BULK_SOLID_FINE_PARTICLES_POWDERS": ("BULK", None, "SOLID_BULK"),
    "BULK_SOLID_GRANULAR_PARTICLES_GRAINS": ("BULK", None, "SOLID_BULK"),
    "CASE_WOODEN": ("CASE", "WOOD", None),
    "CRATE_WOODEN": ("CRATE", "WOOD", None),
    "DRUM_FIBRE": ("DRUM", "FIBRE", None),
    "DRUM_PLASTIC": ("DRUM", "PLASTIC", None),
    "DRUM_STEEL": ("DRUM", "STEEL", None),
    "PALLET_PLASTIC": ("PALLET", "PLASTIC", None),
    "PALLET_WOODEN": ("PALLET", "WOOD", None),
    "UNPACKED_OR_UNPACKAGED": ("UNPACKAGED", None, None),
    "UNPACKED_OR_UNPACKAGED_SINGLE_UNIT": ("UNPACKAGED", None, "SINGLE_UNIT"),
}


def package_axes(category: str) -> dict:
    if not category.startswith("PACKAGE_"):
        raise Hold("missing_package_category_prefix")
    key = category.removeprefix("PACKAGE_")
    if key in _PLAIN:
        return {"packageFamily": key}
    if key not in _TYPED:
        raise Hold("unmapped_package")
    family, material, qualifier = _TYPED[key]
    axes = {"packageFamily": family}
    if material:
        axes["packageMaterial"] = material
    if qualifier:
        axes["packageQualifiers"] = [qualifier]
    return axes


def compact(value):
    return "".join(c for c in value.upper() if c.isalnum())


def _case(target, text, log):
    ix = PrintedCaseIndex(text)
    for path, current in _iter_literal_case_fields(target):
        variants = ix.variants(current)
        if len(variants) != 1 or variants[0] == current:
            continue
        obs = variants[0]
        if current.casefold() != obs.casefold() or obs not in text:
            continue
        obj = target
        parts = path.replace("[", ".").replace("]", "").split(".")
        for key in parts[:-1]:
            obj = obj[int(key)] if key.isdigit() else obj[key]
        obj[parts[-1]] = obs
        log.append(("printed_case", path))


def _seal(number, lines):
    """Only direct labels adjacent to this specific seal establish an issuer."""
    found = set()
    needle = compact(number)
    for line in lines:
        if needle not in compact(line):
            continue
        for match in re.finditer(
            r"\b(SHIPPER|CARRIER|CUSTOMS|AGENT|VETERINARY)(?:['\u2019]?S)?\s+SEAL(?:\s+(?:NO\.?|NUMBER))?\s*[:#/.-]?\s*",
            line,
            re.I,
        ):
            value = compact(line[match.end() :])
            if value == needle:
                found.add(
                    {"VETERINARY": "INSPECTION_AGENCY", "AGENT": "TERMINAL_OR_AGENT"}.get(
                        match[1].upper(), match[1].upper()
                    )
                )
    if len(found) > 1:
        raise Hold("conflicting_seal_issuer")
    return {"sealNumber": number, **({"sealingParty": next(iter(found))} if found else {})}


def _handling(value):
    """Section 17.5, scoped to reviewed legacy instruction families."""
    text = value.upper().strip(' "')
    if text in {"UNSTACKABLE", "STORE IN DRY PLACE", "SHIPPED ON DECK AT SHIPPER'S SOLE RISK"}:
        return True
    if text.startswith(("VENTILATION:", "VENTILLATION REQUIRED BY SHIPPER TO BE SET AT ")):
        return True
    if text.startswith(
        (
            "SHIPPERS RESPONSIBLE TO ADVISE CONSIGNEE/NOTIFY UPON LOADING ETA",
            "CARGO IN TRANSIT TO ",
            "TO BE AT ",
            "RECEIVERS ARE COMPELLED TO CLEAN THE CONTAINER AFTER UNSTUFFING",
            "ALL COSTS OF DISCHARGING/LOADING OPERATIONS",
            "CARGO SHALL NOT BE DELIVERED UNLESS FREIGHT & CHARGES ARE PAID",
            "CARGO IS STOWED IN A REFRIGERATED CONTAINER SET BY THE SHIPPER "
            "AT THE CARRYING TEMPERATURE",
        )
    ):
        return False
    raise Hold("unreviewed_handling")


def check_destination(replay):
    """Conservative campaign screen for observed Egypt-specific shipment clauses.

    All positive hits in this fenced archive were checked against their ports.
    Abu Zenimah is the single Egyptian landing on the ACID-mandate variant.
    An office address, chemical name or conditional tariff alone is insufficient.
    """
    text = replay["joinedRawText"]
    port = replay["target"]["route"]["portOfDischarge"]["name"].upper()
    if re.search(r"\bACID\b(?: NO\.?| NUMBER)?[:#\s]*\d{19}\b", text, re.I):
        raise Hold("unresolved_egypt_registration")
    if re.search(r"EGYPTIAN NEW CUSTOMS LAW|SHIPMENT BOUND TO EGYPT", text, re.I):
        raise Hold("unresolved_egypt_shipment_law")
    if re.search(
        r"OFF LOADING OF CONTAINERS FULL FROM TRUCK AND RELOADING OF EMPTY ONTO TRUCK AT PORT SAID",
        text,
        re.I,
    ):
        raise Hold("unresolved_port_said_handling")
    if port != "ABU ZENIMAH" and re.search(
        r"MERCHANTS MUST PROVIDE THE CARRIER WITH ACID NUMBER", text, re.I
    ):
        raise Hold("unresolved_egypt_mandate")


def bind_placement(target, replay, review, trace):
    """Apply the independently read quantity decision to its exact source."""
    inventory = target.get("containerInformation", [])
    goods = target.get("goodsItemDetails", [])
    if review is None:
        if len(inventory) == 1 and len(goods) == 1:
            packages = goods[0].get("numberAndTypeOfPackages", [])
            split = goods[0].get("splitGoodsPlacement", [])
            if (
                len(split) == 1
                and "packageQuantity" in split[0]
                and len(packages) > 1
                and all("packageQuantity" in p for p in packages)
                and sum(p["packageQuantity"] for p in packages) == split[0]["packageQuantity"]
            ):
                raise Hold("unreviewed_singleton_sum")
        return
    if (
        replay["documentId"] != review["documentId"]
        or replay["sourceDocumentId"] != review["sourceDocumentId"]
        or hashlib.sha256(replay["joinedRawText"].encode()).hexdigest()
        != review["joinedRawTextSha256"]
    ):
        raise ValueError("reviewed allocation provenance changed")
    if review["decision"] == "hold":
        raise Hold("allocation_review_hold")
    if review["decision"] == "omit_mixed_sums":
        omit_mixed_sums(target, replay["pages"], review["rows"])
        trace["placementReview"] = review
        trace["changes"].append(("excluded_unprinted_rider_sums", len(review["rows"])))
        return
    if len(inventory) != 1 or len(goods) != 1:
        raise ValueError("reviewed allocation scope changed")
    split = goods[0].get("splitGoodsPlacement", [])
    if (
        len(split) != 1
        or split[0].get("packageQuantity") != review["qty"]
        or split[0]["equipmentIdentifier"] != inventory[0]["equipmentIdentifier"]
    ):
        raise ValueError("reviewed allocation ledger changed")
    receipt = copy.deepcopy(review)
    for ref in receipt["regions"]:
        page = replay["pages"][ref["page"]]
        region = page["regions"][ref["region"]]
        if page["index"] != ref["page"] or region["index"] != ref["region"]:
            raise ValueError("reviewed allocation index changed")
        ref["textSha256"] = hashlib.sha256(region["text"].encode()).hexdigest()
    if review["decision"] == "omit":
        packages = goods[0]["numberAndTypeOfPackages"]
        if len(packages) < 2 or sum(p["packageQuantity"] for p in packages) != review["qty"]:
            raise ValueError("reviewed package sum changed")
        del split[0]["packageQuantity"]
        trace["changes"].append(("excluded_unprinted_singleton_sum", review["qty"]))
    elif review["decision"] != "retain" or not receipt["regions"]:
        raise ValueError("unrecognized allocation receipt")
    trace["placementReview"] = receipt


_LOCATION_COUNTRIES = {
    "route.portOfLoading.country",
    "route.portOfDischarge.country",
    "route.placeOfReceipt.country",
    "route.placeOfDelivery.country",
    "placeOfIssue.country",
    "freight.paymentPlace.country",
}


def bind_locations(target, replay, reviews, trace):
    """Constrain edits to the exact target and path covered by a local party/route review."""
    seen = set()
    for edit in reviews:
        path = edit["path"]
        if (
            path in seen
            or replay["sourceDocumentId"] != edit["sourceDocumentId"]
            or replay["documentId"] != edit["documentId"]
        ):
            raise ValueError("location provenance changed")
        seen.add(path)
        if path == "goodsItemDetails[0].origin.name" and edit["value"] is None:
            goods = target["goodsItemDetails"][0]
            value = edit["replacement"]
            suffix = "MADE IN " + value
            if (
                "origin" in goods
                or not goods["description"].endswith(suffix)
                or suffix not in " ".join(replay["joinedRawText"].split())
            ):
                raise ValueError("reviewed origin continuity changed")
            goods["origin"] = {"name": value}
            trace["changes"].append(("explicit_made_in", path))
            continue
        obj = target
        parts = path.replace("[", ".").replace("]", "").split(".")
        for token in parts[:-1]:
            obj = obj[int(token)] if token.isdecimal() else obj[token]
        if edit["value"] != obj[parts[-1]]:
            raise ValueError("location value changed")
        if path in _LOCATION_COUNTRIES and edit.get("replacement") is None:
            del obj["country"]
            trace["changes"].append(("excluded_country_outside_locality", path))
        elif path in (
            "goodsItemDetails[0].origin.name",
            "freight.paymentPlace.name",
            "route.portOfLoading.name",
            "route.portOfDischarge.name",
            "route.placeOfReceipt.name",
            "route.placeOfDelivery.name",
            "placeOfIssue.name",
        ):
            new = edit["replacement"]
            if new.casefold() != edit["value"].casefold():
                raise ValueError("invalid location case correction")
            obj["name"] = new
            trace["changes"].append(("printed_location_case", path))
        else:
            raise ValueError("unapproved location path")


def migrate(replay, log):
    """The chosen native render owns physical values. The released child owns later additions."""
    target = copy.deepcopy(replay["target"])
    old = replay["releasedTarget"]
    text = replay["joinedRawText"]
    lines = text.splitlines()
    if old.get("billOfLadingNumber") != target.get("billOfLadingNumber"):
        raise Hold("bill_changed")
    additions = old.keys() - target.keys()
    # Keep release receipts stable across Python hash seeds.
    release_order = ("serviceMode", "bookingNumber", "numberOfOriginals")
    if additions.difference(release_order):
        raise Hold("unknown_release_delta")
    for key in release_order:
        if key not in additions:
            continue
        target[key] = copy.deepcopy(old[key])
        log.append(("released_field", key))
    if target.get("bookingNumber") and compact(target["bookingNumber"]) not in compact(text):
        raise Hold("booking_lost")
    if not target.get("billOfLadingNumber") or compact(target["billOfLadingNumber"]) not in compact(
        text
    ):
        raise Hold("bill_lost")
    for c in target.get("containerInformation", []):
        if "sealNumbers" in c:
            c["seals"] = [_seal(n, lines) for n in c.pop("sealNumbers")]
    for g in target.get("goodsItemDetails", []):
        for p in g.get("numberAndTypeOfPackages", []):
            if "typeCategory" not in p:
                if p.get("typeOfPackages") != "BULKS" or not re.search(r"\bBULKS\b", text, re.I):
                    raise Hold("untyped_package")
                del p["typeOfPackages"]
                p["packageFamily"] = "BULK"
            else:
                p.update(package_axes(p.pop("typeCategory")))
        if "hsCodes" in g:
            raw = g["hsCodes"]
            if not all(re.fullmatch(r"[0-9.\s-]+", s) for s in raw):
                raise Hold("unreviewed_hs_format")
            g["hsCodes"] = list(dict.fromkeys(re.sub(r"[.\s-]", "", s) for s in raw))
        if "handlingInstructions" in g:
            original = g.pop("handlingInstructions")
            keep = [s for s in original if _handling(s)]
            if keep:
                g["handlingInstructions"] = keep
            if len(keep) != len(original):
                log.append(("excluded_nonphysical_handling", len(original) - len(keep)))
    _case(target, text, log)
    return target


def _party(target, role):
    obj = target.get("parties", {})
    for k in role.split("."):
        if isinstance(obj, list) and k.isdecimal() and int(k) < len(obj):
            obj = obj[int(k)]
        elif isinstance(obj, dict) and k in obj:
            obj = obj[k]
        else:
            raise Hold("party_missing")
    if not isinstance(obj, dict) or obj.get("sameAs"):
        raise Hold("party_reference")
    return obj


def _index(proof):
    out = {p["owner"]: p for p in proof}
    if len(out) != len(proof):
        raise Hold("duplicate_owner")
    return out


def _binding(owner, source, child):
    if owner not in source:
        raise Hold("missing_panel_owner")
    current = child.get(owner)
    if current is None:
        # Legacy campaign byte offsets sometimes differ. The exact native spans,
        # including their source text, and the semantic owner must both match.
        semantic = re.sub(r"@\d+:\d+$", "", owner)
        matches = [
            entry
            for key, entry in child.items()
            if re.sub(r"@\d+:\d+$", "", key) == semantic
            and entry["spans"] == source[owner]["spans"]
        ]
        if len(matches) != 1:
            raise Hold("missing_owner")
        current = matches[0]
    if source[owner]["spans"] != current["spans"]:
        raise Hold("owner_source_changed")
    value = current["after"]
    if not value.strip():
        raise Hold("empty_owned_value")
    return value


def bind_form(target, replay, panel, bindings, log):
    family = bindings["sourceDocumentId"]
    if any(
        r["sourceDocumentId"] != family or r["sourceFingerprint"] != panel["sourceFingerprint"]
        for r in (replay, panel)
    ):
        raise Hold("form_source_mismatch")
    if bindings["holds"]:
        raise Hold("family_review_hold")
    if not bindings["documentType"]:
        raise Hold("no_resolved_title")
    target["documentType"] = bindings["documentType"]
    text = replay["joinedRawText"]
    src = _index(panel["proof"])
    dest = _index(replay["proof"])
    for key in ("carrierName", "carrierCode"):
        value = bindings[key]
        owner = bindings.get(key + "Owner")
        if owner:
            value = _binding(owner, src, dest)
            if bindings[key] != src[owner]["after"]:
                raise Hold("carrier_owner_mismatch")
        if value:
            if value not in text and " ".join(value.split()) not in " ".join(text.split()):
                if key != "carrierName" or not _split_issuer(value, replay["pages"]):
                    raise Hold("issuer_unseen")
                log.append(("split_issuer", key))
            target.setdefault("transport", {})[key] = value
    for entry in bindings["partyIdentifiers"]:
        role = entry["role"]
        owner = entry["owner"]
        value = _binding(owner, src, dest)
        sample = src[owner]["after"]
        if "prefixOwner" in entry:
            sep = entry["prefixSeparator"]
            if sep not in ("", " "):
                raise Hold("identifier_separator")
            prefix = entry["prefixOwner"]
            value = _binding(prefix, src, dest) + sep + value
            sample = src[prefix]["after"] + sep + sample
        if "prefixLiteral" in entry:
            value = entry["prefixLiteral"] + value
            sample = entry["prefixLiteral"] + sample
        if sample != entry["sampleValue"]:
            raise Hold("identifier_sample_mismatch")
        if value not in text:
            raise Hold("typed_identifier_unseen")
        if len(compact(value)) == 19 and compact(value).isnumeric():
            raise Hold("shipment_identifier")
        ids = _party(target, role).setdefault("partyIdentifiers", [])
        pair = {"identifierType": entry["identifierType"], "value": value}
        if pair not in ids:
            ids.append(pair)
        log.append(("typed_owner", role, entry["identifierType"], owner))


@lru_cache(maxsize=1)
def task():
    return get_training_task("bill_of_lading_extraction_r35_reduced_direct")


def _split_issuer(value, pages):
    """Match the full reviewed issuer reading down one column without jumping intervening text."""
    words = value.split()
    for page in pages:
        regions = page["regions"]
        for k in range(1, len(words)):
            head = " ".join(words[:k])
            for i, first in enumerate(regions):
                if not re.search(r"(?<!\w)" + re.escape(head) + r"$", first["text"].strip()):
                    continue
                a, b, c, d = first["box"]
                tail = " ".join(words[k:])
                for second in regions[i + 1 :]:
                    x, y, u, v = second["box"]
                    if y <= b or min(c, u) <= max(a, x):
                        continue
                    # A space taller than the adjacent text is an unverified jump.
                    if y - d > max(d - b, v - y):
                        break
                    line = second["text"].strip()
                    if line == tail or line.startswith(tail + " "):
                        return True
                    if not line or not tail.startswith(line + " "):
                        break
                    tail = tail[len(line) + 1 :]
                    a, b, c, d = x, y, u, v
    return False


def bind_marks(target, replay, panel, bindings, log):
    """Use the verified geometry to read the physical marks lines after wrapping."""
    if replay["sourceDocumentId"] != bindings["sourceDocumentId"]:
        raise Hold("marks_source_mismatch")
    if bindings["holds"]:
        raise Hold("marks_review_hold")
    if bindings.get("oneChassis"):
        goods = target["goodsItemDetails"]
        packages = goods[0]["numberAndTypeOfPackages"]
        if (
            len(goods) != 1
            or len(packages) != 1
            or packages[0].get("packageQuantity") != 1
            or len(bindings["markOwners"]) != 1
        ):
            raise Hold("chassis_quantity_scope")
    src = _index(panel["proof"])
    dest = _index(replay["proof"])
    emitted = []
    for owner in bindings["markOwners"]:
        value = _binding(owner, src, dest)
        spans = dest[owner]["spans"]
        page = spans[0]["page"]
        refs = {s["region"] for s in spans}
        blocks = [
            b
            for b in replay["geometry"]["pages"][page]["blocks"]
            if refs.issubset(b["sourceRegions"])
        ]
        if len(blocks) != 1:
            raise Hold("missing_mark_geometry")
        block = blocks[0]
        if owner in bindings.get("reviewedWholeBlocks", []):
            if compact(value) not in compact(block["text"]):
                raise Hold("mark_scope_mismatch")
            parts = [q["text"].strip() for q in block["physicalFragments"]]
        elif compact(block["text"]) == compact(value):
            parts = [q["text"].strip() for q in block["physicalFragments"]]
        elif any(value == q["text"].strip() for q in block["physicalFragments"]):
            parts = [value]
        else:
            raise Hold("mark_compound")
        if not parts or not all(p and p in replay["joinedRawText"] for p in parts):
            raise Hold("mark_unseen")
        emitted.extend(parts)
        log.append(("mark_owner", owner))
    lines = set(replay["joinedRawText"].splitlines())
    for line in bindings["literalMarks"]:
        if line not in lines:
            raise Hold("literal_mark_changed")
        emitted.append(line.strip())
    if emitted:
        if len(target.get("goodsItemDetails", [])) != 1:
            raise Hold("mark_goods_scope")
        target["goodsItemDetails"][0]["marksAndNumbers"] = list(dict.fromkeys(emitted))
