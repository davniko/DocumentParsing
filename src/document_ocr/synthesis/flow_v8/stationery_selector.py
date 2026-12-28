"""Experimental, train-only assignment of coherent stationery editions.

A campaign owns a SQLite registry. A batch commits named issuer/family choices
before rendering, independent of downstream OCR or admission. A new registry
and the same batch sequence reproduce the allocation. Reordering documents
within a batch does not matter. Preserve the registry when splitting a run.
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .stationery import (
    CarrierStationeryProfile,
    _identity,
    _IndexedBank,
    sample_from_stationery_bank,
)
from .stationery_style import CAPTION_ROLES, MIN_CAPTIONS, NEIGHBORS, layout_features, style_code

if TYPE_CHECKING:
    from .packets import MultiPagePacketBlueprint

# Regeneration uses scripts/build_flow_v8_stationery_evidence.py. A different
# feature set or donor release requires a fresh review and its own registry.
_EVIDENCE = "ab1ae264a17aab978edddcaa0b55d61100c794267bb53aa34599e0facae8ba13"
_METHOD = "layout_edition_1"
_INSTRUMENTS = {
    "BILL_OF_LADING",
    "MASTER_BILL_OF_LADING",
    "HOUSE_BILL_OF_LADING",
    "SEA_WAYBILL",
    "MULTIMODAL_TRANSPORT_DOCUMENT",
}


def _digest(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class _Reference:
    index: dict[str, int]
    layout: NDArray[np.float64]
    labels: NDArray[np.int16]
    swb: NDArray[np.bool_]
    groups: NDArray[np.int32]

    @classmethod
    def load(cls, path: Path) -> _Reference:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != _EVIDENCE:
            raise ValueError("Unverified stationery evidence")
        with np.load(io.BytesIO(data), allow_pickle=False) as x:
            return cls(
                {r: i for i, r in enumerate(x["roles"].tolist())},
                x["layout"],
                x["labels"],
                x["swb"],
                x["groups"],
            )

    def votes(
        self, features: NDArray[np.float64], swb: bool, active: NDArray[np.bool_]
    ) -> NDArray[np.int16]:
        """Closest observation of each role from five distinct shipment groups."""
        order = cdist(features[None, :], self.layout, metric="sqeuclidean")[0].argsort(
            kind="stable"
        )
        order = order[self.swb[order] == swb]
        seen: dict[int, set[int]] = {j: set() for j in np.flatnonzero(active).tolist()}
        found = np.full((len(CAPTION_ROLES), NEIGHBORS), -1, dtype=np.int16)
        for i in order:
            group = int(self.groups[i])
            for j in tuple(seen):
                value = self.labels[i, j]
                if value < 0 or group in seen[j]:
                    continue
                found[j, len(seen[j])] = value
                seen[j].add(group)
                if len(seen[j]) == NEIGHBORS:
                    del seen[j]
            if not seen:
                return found
        raise ValueError("Insufficient independent training support for caption role")


@dataclass(frozen=True)
class _Request:
    document: str
    owner: str
    initial: CarrierStationeryProfile
    evidence: NDArray[np.int16] | None
    reason: str


def _requests(
    bank: _IndexedBank,
    ref: _Reference,
    requests: list[tuple[str, int, MultiPagePacketBlueprint, str]],
) -> list[_Request]:
    by_doc: dict[str, _Request] = {}
    for doc, seed, packet, typ in requests:
        if not doc or doc in by_doc or typ not in _INSTRUMENTS:
            raise ValueError("Duplicate or invalid stationery request")
        swb = typ == "SEA_WAYBILL"
        carrier = packet.carrier
        initial = sample_from_stationery_bank(
            bank, seed, carrier=carrier, form_style=packet.form_style, is_sea_waybill=swb
        )
        identity = (
            ["anonymous", doc, seed] if carrier.is_unbranded else ["issuer", _identity(carrier)]
        )
        if not identity[1]:
            raise ValueError("Missing stationery identity")
        owner = _digest([identity, swb])
        counts = Counter(r.role for r in packet.cover.regions)
        active = np.array([counts[r] == 1 for r in CAPTION_ROLES])
        votes = None
        if typ == "MULTIMODAL_TRANSPORT_DOCUMENT":
            reason = "unmeasured_multimodal"
        elif active.sum() < MIN_CAPTIONS:
            reason = "below_measured_role_count"
        else:
            features = layout_features(((r.role, r.box) for r in packet.cover.regions), ref.index)
            votes = ref.votes(features, swb, active)
            reason = "layout"
        by_doc[doc] = _Request(doc, owner, initial, votes, reason)
    return [by_doc[k] for k in sorted(by_doc)]


def _assign(
    bank: _IndexedBank,
    batch: list[_Request],
    fixed: dict[str, tuple[str, str]],
) -> dict[str, tuple[str, str]]:
    """One capacity slot per edition in each wave, reusing least exposed first."""
    booked = Counter(v[0] for v in fixed.values())
    result = {}
    by_owner: dict[str, list[_Request]] = defaultdict(list)
    for r in batch:
        by_owner[r.owner].append(r)
    pools: dict[tuple[bool, str], list[str]] = defaultdict(list)
    for owner in sorted(by_owner):
        requests = by_owner[owner]
        first = requests[0].initial
        key = (first.is_sea_waybill, first.carrier_tier)
        if any((r.initial.is_sea_waybill, r.initial.carrier_tier) != key for r in requests):
            raise ValueError("Conflicting stationery tier for one issuer")
        if owner in fixed:
            result[owner] = fixed[owner]
        elif any(r.evidence is not None for r in requests):
            pools[key].append(owner)
        else:
            # There is no supported objective for these requests. Preserve
            # the explicit issuer draw and record the reason in the receipt.
            result[owner] = (first.profile_id, "issuer_prior")
            booked[first.profile_id] += 1
    # Several editions use the same intact headings. Bound the caption
    # cache to this batch, excluding all real observations.
    code = cache(style_code)
    for pool, owners in pools.items():
        profiles = bank.by_tier[pool]
        codes = np.array(
            [[code(p.role_captions[r]) for r in CAPTION_ROLES] for p in profiles],
            dtype=np.int16,
        )
        offset = 0
        while offset < len(owners):
            load = [booked[p.profile_id] for p in profiles]
            minimum = min(load)
            slots = [i for i, n in enumerate(load) if n == minimum]
            # Bound the cost matrix by the number of eligible profiles, even
            # on a very large campaign. Never reassign a committed issuer.
            chunk = owners[offset : offset + len(slots)]
            values = codes[slots, :, None]
            scores = np.zeros((len(chunk), len(slots)), dtype=np.int64)
            for i, owner in enumerate(chunk):
                for r in by_owner[owner]:
                    if r.evidence is not None:
                        scores[i] += (values == r.evidence).sum(axis=(1, 2))
            left, right = linear_sum_assignment(scores, maximize=True)
            for i, j in zip(left, right, strict=True):
                chosen = profiles[slots[j]].profile_id
                booked[chosen] += 1
                result[chunk[i]] = (chosen, "layout")
            offset += len(chunk)
    return result


def _commit(path: Path, bank: _IndexedBank, batch: list[_Request]) -> dict[str, tuple[str, str]]:
    """Single-writer allocation. Never infer that a mismatched registry is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = _digest([_METHOD, _EVIDENCE, bank.verified_sha256])
    profiles = {p.profile_id: p for p in bank}
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        count = db.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
        if not count:
            db.execute("CREATE TABLE spec(signature TEXT PRIMARY KEY, checksum TEXT NOT NULL)")
            db.execute("INSERT INTO spec VALUES (?,?)", (spec, _digest({})))
            db.execute(
                "CREATE TABLE assigned(owner TEXT PRIMARY KEY, "
                "profile TEXT NOT NULL, reason TEXT NOT NULL)"
            )
        elif {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")} != {
            "spec",
            "assigned",
        }:
            raise ValueError("Unrelated stationery registry")
        fixed = {o: (p, r) for o, p, r in db.execute("SELECT owner,profile,reason FROM assigned")}
        if db.execute("SELECT signature, checksum FROM spec").fetchall() != [
            (spec, _digest(fixed))
        ]:
            raise ValueError("Incompatible or altered stationery registry")
        if any(p not in profiles or r not in {"layout", "issuer_prior"} for p, r in fixed.values()):
            raise ValueError("Invalid stationery registry entry")
        plan = _assign(bank, batch, fixed)
        for req in batch:
            selected = profiles[plan[req.owner][0]]
            if (selected.is_sea_waybill, selected.carrier_tier) != (
                req.initial.is_sea_waybill,
                req.initial.carrier_tier,
            ):
                raise ValueError("Incompatible registry profile")
        new = [(o, p, r) for o, (p, r) in plan.items() if o not in fixed]
        if new:
            db.executemany("INSERT INTO assigned VALUES (?,?,?)", new)
            db.execute("UPDATE spec SET checksum=?", (_digest(fixed | plan),))
    return plan


def select_stationery_batch(
    bank: tuple[CarrierStationeryProfile, ...],
    *,
    evidence_path: Path,
    registry_path: Path,
    requests: list[tuple[str, int, MultiPagePacketBlueprint, str]],
) -> tuple[dict[str, CarrierStationeryProfile], dict[str, Any]]:
    """Allocate before Clerk. Pass (document id, seed, packet, document type)."""
    if not isinstance(bank, _IndexedBank) or not bank.verified_sha256:
        raise ValueError("Layout selection requires a bank loaded with its verified manifest")
    batch = _requests(bank, _Reference.load(evidence_path), requests)
    choices = _commit(registry_path, bank, batch)
    index = {p.profile_id: p for p in bank}
    selected = {r.document: index[choices[r.owner][0]] for r in batch}
    trace = {
        r.document: {
            "profile_id": selected[r.document].profile_id,
            "scope": r.reason,
            "allocation": choices[r.owner][1],
        }
        for r in batch
    }
    return selected, {
        "method": _METHOD,
        "evidence_sha256": _EVIDENCE,
        "bank_sha256": bank.verified_sha256,
        "scope_counts": dict(Counter(r.reason for r in batch)),
        "n_groups": len(choices),
        "n_editions": len({p.profile_id for p in selected.values()}),
        "assignment_sha256": _digest(trace),
        "assignments": trace,
    }
