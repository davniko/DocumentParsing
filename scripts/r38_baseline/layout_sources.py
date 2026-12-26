"""Fenced layout references and disjoint, balanced replay allocation."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

from document_ocr.spatial_inputs.paddle import pages_from_record, serialize
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    ContinuationPageBlueprint,
    PageSequencePrior,
)
from document_ocr.synthesis.direct_layout.macro_layout.extractor import _infer_condition
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    LayoutCondition,
    MacroLayoutBlueprint,
)
from scripts.r38_baseline.native_projection import task
from scripts.r38_baseline.native_render import digest, rows

_REGISTER = "176996473225b74320d7a9346ea7b6744154410c1cd74ab409b23227b3de6795"
# Same source locks as the independent fit ledger.
_GEOMETRY = {
    "page0": "cfec21286f15a82230a2592cead9fb0caa15d0c47e430cd1b13e2666cfd26093",
    "continuation": "f17ce5ed25ebc0546459573a1818d4f5f0732629e1026705f8f129d3e32e6717",
}


@dataclass
class Bank:
    covers: dict[str, MacroLayoutBlueprint]
    following: dict[str, list[ContinuationPageBlueprint]]
    prior: PageSequencePrior

    @classmethod
    def load(cls, register: Path, folder: Path) -> Bank:
        if digest(register) != _REGISTER:
            raise ValueError("unapproved runtime source register")
        ids = [row["documentId"] for row in rows(register)]
        if len(set(ids)) != 200 or len(ids) != 200:
            raise ValueError("source register cardinality")
        allowed = set(ids)

        def selected(label):
            path = folder / f"{label}-blueprints-v4.jsonl"
            if digest(path) != _GEOMETRY[label]:
                raise ValueError("unapproved geometry input")
            for row in rows(path):
                if row["source_document_id"] in allowed:
                    yield row

        covers = {}
        for row in selected("page0"):
            parent = row["source_document_id"]
            if parent in covers:
                raise ValueError("duplicate cover")
            covers[parent] = MacroLayoutBlueprint.model_validate(row)
        if covers.keys() != allowed:
            raise ValueError("cover bank differs from register")
        following = {parent: [] for parent in ids}
        for row in selected("continuation"):
            following[row["source_document_id"]].append(
                ContinuationPageBlueprint.model_validate(row)
            )
        for items in following.values():
            items.sort(key=lambda c: c.page_index)
            for i, item in enumerate(items, 1):
                if item.page_index != i or item.total_pages != len(items) + 1:
                    raise ValueError("inconsistent continuation bank")
        prior = PageSequencePrior.fit(
            list(covers.values()), [b for seq in following.values() for b in seq]
        )
        return cls(covers, following, prior)


def qualified_pool(bank: Bank, folder: Path, seed: int):
    """Bind the physical replays to the signed-off source decisions and split."""
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if manifest["summary"]["native"] != 641 or manifest["summary"]["shortfall"]:
        raise ValueError("native branch has not been reserved")
    for key in ("pool.jsonl", "reserve.jsonl", "native.jsonl", "decisions.jsonl"):
        if digest(folder / key) != manifest["files"][key]:
            raise ValueError("native selection file changed")
    traces = {}
    for item in rows(folder / "decisions.jsonl"):
        if "allocation" not in item:
            continue
        key = item["documentId"]
        if item["remaining"] or key in traces or item["allocation"] not in ("native", "reserve"):
            raise ValueError("invalid native allocation")
        traces[key] = item

    def verified(name):
        for row in rows(folder / f"{name}.jsonl"):
            trace = traces.pop(row["documentId"])
            target = task().serialize_target(row["target"])
            if (
                trace["allocation"] != name
                or trace["sourceDocumentId"] != row["sourceDocumentId"]
                or trace["joinedRawTextSha256"] != row["joinedRawTextSha256"]
                or trace["targetSha256"] != hashlib.sha256(target.encode()).hexdigest()
            ):
                raise ValueError("replay does not match approved decision")
            yield {**row, "placementReview": trace.get("placementReview")}

    pool = Pool(bank, verified("reserve"), verified("native"), seed)
    if traces or sum(pool.initial.values()) != 641:
        raise ValueError("incomplete replay assignment")
    return pool


def key_of(record: dict) -> tuple[str, str, str]:
    bill = record["target"]["billOfLadingNumber"]
    normalized = "".join(c for c in bill.upper() if c.isalnum())
    if not normalized:
        raise ValueError("missing bill key")
    return record["documentId"], record["joinedRawTextSha256"], normalized


def condition(record: dict, original: MacroLayoutBlueprint) -> LayoutCondition:
    # Preserve the measured layout style. Classify the actual text, page
    # count and equipment in the new instance with the V4 training encoder.
    target = record["target"]
    measured = _infer_condition(record, target, None)
    return measured.model_copy(update={"form_style": original.condition.form_style})


def _rank(seed, item):
    return hashlib.sha256(f"{seed}/{item}".encode()).digest()


def distinct(a: dict, b: dict) -> bool:
    """Different content, including a change beyond the bill reference itself."""
    ta, tb = a["target"], b["target"]
    return all(x != y for x, y in zip(key_of(a), key_of(b), strict=True)) and any(
        ta.get(k) != tb.get(k) for k in ("parties", "goodsItemDetails", "containerInformation")
    )


@dataclass(frozen=True)
class Request:
    source: str
    condition: LayoutCondition
    members: tuple[dict, ...]


class Pool:
    """A consumed replay is globally unavailable, including for the other arms."""

    def __init__(self, bank: Bank, candidates, reserved, seed: int):
        self.groups = defaultdict(list)
        self.initial = Counter()
        self.dispositions = {}
        self.used = Counter()
        self.attempted = Counter()
        self.failures = Counter()
        self.seed = seed
        seen = [set(), set(), set()]
        for row in reserved:
            if row["sourceDocumentId"] not in bank.covers:
                raise ValueError("native source outside register")
            self.initial[row["sourceDocumentId"]] += 1
            for index, key in zip(seen, key_of(row), strict=True):
                if key in index:
                    raise ValueError("duplicate in native reservation")
                index.add(key)
        for row in candidates:
            src = row["sourceDocumentId"]
            doc = row["documentId"]
            if doc in self.dispositions:
                raise ValueError("duplicate candidate ID")
            bp = bank.covers[src]
            keys = key_of(row)
            raw = serialize(pages_from_record(row), geometry="none")
            if raw != row["joinedRawText"] or hashlib.sha256(raw.encode()).hexdigest() != keys[1]:
                raise ValueError("replay OCR changed")
            if any(k in idx for idx, k in zip(seen, keys, strict=True)):
                self.dispositions[doc] = "reserved_or_duplicate"
                continue
            if (
                len(row["pages"]) != len(bank.following[src]) + 1
                or len(row["pages"]) != bp.aux_slots.n_pages
            ):
                self.dispositions[doc] = "incompatible_page_count"
                continue
            if not all(p["regions"] for p in row["pages"]):
                self.dispositions[doc] = "empty_page"
                continue
            for idx, k in zip(seen, keys, strict=True):
                idx.add(k)
            self.groups[src, condition(row, bp)].append(row)
            self.dispositions[doc] = "available"
        for members in self.groups.values():
            members.sort(key=lambda row: _rank(seed, row["documentId"]))

    def remaining(self) -> int:
        return sum(len(items) for items in self.groups.values())

    def draw(self, plan: str, pair: bool) -> Request | None:
        available = []
        size = 2 if pair else 1
        for (src, cond), values in self.groups.items():
            if len(values) < size:
                continue
            first = values[0]
            attempt = self.failures[plan, first["documentId"]]
            priority = (
                attempt,
                self.attempted[plan, src],
                self.initial[src] + self.used[src],
                _rank(self.seed, (plan, first["documentId"])),
            )
            available.append((priority, src, cond))
        for _, src, cond in sorted(available, key=lambda a: a[0]):
            values = self.groups[src, cond]
            if pair:
                other = next(
                    (i for i in range(1, len(values)) if distinct(values[0], values[i])), None
                )
                if other is None:
                    continue
                second = values.pop(other)
                members = (values.pop(0), second)
            else:
                members = (values.pop(0),)
            self.attempted[plan, src] += 1
            return Request(src, cond, members)
        return None

    def close(self, req: Request, plan: str, success: bool):
        for row in req.members:
            key = row["documentId"]
            if success:
                self.dispositions[key] = plan
                self.used[req.source] += 1
            else:
                self.failures[plan, key] += 1
                self.groups[req.source, req.condition].append(row)


def _printed_values(target, pins):
    """Literal fields already assigned to named V4 slot families."""
    parties = target.get("parties", {})
    for key, slot in (
        ("shipper", "shipper"),
        ("consignee", "consignee"),
        ("notifyParties", "notify"),
        ("forwardingAgent", "forwarding_agent"),
    ):
        if slot not in pins or key not in parties:
            continue
        for party in parties[key] if key == "notifyParties" else [parties[key]]:
            yield party.get("name")
            yield party.get("addressLine")
            for identifier in party.get("partyIdentifiers", []):
                yield identifier["value"]
    for key, slot in (
        ("placeOfReceipt", "place_of_receipt"),
        ("portOfLoading", "port_of_loading"),
        ("portOfDischarge", "port_of_discharge"),
        ("placeOfDelivery", "place_of_delivery"),
    ):
        if slot in pins:
            yield target.get("route", {}).get(key, {}).get("name")
    if "vessel_voyage" in pins:
        yield target.get("transport", {}).get("vesselName")
        yield target.get("transport", {}).get("voyageNumber")
    if "place_of_issue" in pins:
        yield target.get("placeOfIssue", {}).get("name")
    if "cargo_body" in pins:
        for unit in target.get("containerInformation", []):
            yield unit.get("equipmentIdentifier")
            for seal in unit.get("seals", []):
                yield seal["sealNumber"]
        for goods in target.get("goodsItemDetails", []):
            yield goods.get("description")
            yield from goods.get("marksAndNumbers", [])


def pinned_mentions(row: dict, pins: tuple[str, ...]) -> set[int]:
    """Protect intact cover literals in addition to geometric pins.

    This cannot establish a label or assign an ambiguous mention. It can only
    remove movement from a region of an already accepted replay. No text is
    passed to the geometry model and only indices reach the placement solver.
    """
    if not pins:
        return set()
    parts = [" ".join(r["text"].upper().split()) for r in row["pages"][0]["regions"]]
    ends = list(accumulate(len(part) + 1 for part in parts))
    text = " ".join(parts)
    indices = set()
    for value in _printed_values(row["target"], pins):
        if not value:
            continue
        surface = " ".join(value.upper().split())
        if not surface:
            raise ValueError("empty printed literal")
        # A party name can repeat in the notify block or a port in a second
        # location. Preserve all complete occurrences without picking an owner.
        start = text.find(surface)
        while start >= 0:
            stop = start + len(surface)
            if (not start or not text[start - 1].isalnum()) and (
                stop == len(text) or not text[stop].isalnum()
            ):
                indices.update(range(bisect_right(ends, start), bisect_right(ends, stop - 1) + 1))
            start = text.find(surface, start + 1)
    return indices
