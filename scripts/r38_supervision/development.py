"""Freeze a whole-bill development draw for reader diagnostics only.

Run python -m scripts.r38_supervision.development build|verify. Allocate the
scarce expansion strata first, then historical strata by available group count.
The history table supplies file versions only. No target, grade or difficulty
feature belongs in a reader request. The 24 exposed sources also cover the
six-page refinement subset and the external reader pilot.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from . import store
from .store import address, check, encode, sha

OUT = store.ROOT / "development"
PINS = {
    "native": "9ffeaeffc4b644e798c6efa1c8eb9165342718e79adc2a0d6ac9766bf4ce5577",
    "history": "3fabf5b0d3961e8981e822e51c2e2e94a56bebabbc9d0ccb06b898995f324d78",
    "frames": "3766e749e847c2893b3ff24176b73f48c99d011c775584385d570126e11df0b0",
    "vectors": "997d7ed224e1eb1dd28716dcfee0fe4a3ee39570b3ad7320b50e86744969e941",
    "splits": "5e315026157f3c83c6cf18afe3a590ed1c29964d2efda3149320072e35189a88",
}
# The readiness design requests 20 distinct groups per stratum. There is no
# authorized negative-control pool in the frozen whole-bill selection.
QUOTA = 20
ORDER = ("recovered_local", "new_upstream", "recent_silver", "r34_gold", "older_silver")
VERSIONS = {
    "r34_anonymized": "r34_gold",
    "r34v2_silver": "recent_silver",
    **{f"r33_{v}": "older_silver" for v in ("mining", "relaxed", "untapped", "tail_v3", "tail_v4")},
}


def _read(stage, name):
    root = store.ROOT / stage
    meta = json.loads(store.read_checked(root / "summary.json", PINS[stage]))
    check(
        meta["selection_sha256"] == store.PARENT and meta["training_approved"] is False,
        "Wrong development parent",
    )
    return store.table(root, name + ".jsonl", meta["files"])


def _stratum(bill, source, history):
    if bill["split"] == "train":
        prior = history[bill["sha256"]]
        check(
            prior["split"] == "train"
            and bill["page_index"] in prior["starts"]
            and prior["training_approved"] is False,
            "Unbound historical version",
        )
        return None if prior["version"] == "none" else VERSIONS[prior["version"]]
    check(bill["split"] == "expansion", "Held-out bill reached development")
    if source["origin"] == "upstream":
        return None if source["prior_record"] else "new_upstream"
    check(source["origin"] == "local", "Unknown expansion origin")
    return "recovered_local"


def _eligible(row):
    return (
        row["development_eligible"] is True
        and row["disposition"] == "development"
        and row["split"] in ("train", "expansion")
        and row["use"] == "bill"
        and row["training_approved"] is False
    )


def _sequence(bill, document, pages, sources):
    key = address(bill)
    check(
        document["owner"] == list(key)
        and document["source_sha256"] == key[0]
        and document["sequence_observed"] is True
        and document["pages"]
        and document["training_approved"] is False
        and document["use"] == "bill"
        and document["split"] == bill["split"],
        "Unbound bill sequence",
    )
    result = []
    for pos, ref in enumerate(document["pages"]):
        k = ref["source_sha256"], ref["source_page_index"]
        check(
            ref["page_index"] == pos
            and (ref["role"] == "F" and k == key if pos == 0 else ref["role"] in ("R", "L")),
            "Invalid logical order",
        )
        if ref["artwork"] != "primary":
            check(
                ref["role"] == "L" and ref["artwork"] in ("repeat", "reserved"),
                "Unknown nonprimary page",
            )
            return None  # Do not silently shorten the sequence or import suppressed artwork.
        p, source = pages[k], sources[k[0]]
        check(
            _eligible(p)
            and p["owner"] == list(key)
            and p["role"] == ref["role"]
            and p["split"] == bill["split"]
            and all(bill[f] == p[f] == source[f] for f in ("split_group_id", "isolation_group_id"))
            and source["disposition"] == "development"
            and source["development_eligible"] is True
            and source["training_approved"] is False
            and not source["isolation_boundaries"]
            and not source["benchmark24"],
            "Detached or restricted development page",
        )
        result.append(
            dict(
                p, logical_index=pos, pdf_id=document["pdf_id"], raster_sha256=ref["raster_sha256"]
            )
        )
    check(len(set(map(address, result))) == len(result), "Repeated development page")
    return result


def _features(pages, frames, vectors):
    evidence = []
    for p in pages:
        f, v = frames[address(p)], vectors[address(p)]
        check(
            f["raster_sha256"] == p["raster_sha256"] == v["raster_sha256"]
            and v["training_approved"] is f["training_approved"] is False,
            "Detached condition evidence",
        )
        evidence.append((f, v))
    _, face = evidence[0]
    # These are observed conditions, not estimates of document type or correctness.
    return {
        "pages": len(pages),
        "packet": "".join(p["role"] for p in pages),
        "face_source": face["source_kind"],
        "native_text": bool(face["counts"].get("text")),
        "native_paths": bool(face["counts"].get("path")),
        "deskew": any(f["deskew_applied"] for f, _ in evidence),
        "frame_review": any(f["review_reasons"] for f, _ in evidence),
        "noninitial_start": pages[0]["page_index"] != 0,
    }


def _pool():
    sources = {r["sha256"]: r for r in _read("splits", "sources")}
    blocked = {r["isolation_group_id"] for r in sources.values() if r["benchmark24"]}
    check(sum(r["benchmark24"] for r in sources.values()) == 24, "Changed exposure panel")
    history = {r["sha256"]: r for r in _read("history", "sources")}
    docs = {tuple(d["owner"]): d for d in _read("native", "documents") if d["owner"]}
    pages = {address(r): r for r in _read("splits", "pages")}
    frames = {address(r): r for r in _read("frames", "pages")}
    vectors = {address(r): r for r in _read("vectors", "pages")}
    rejected = Counter()
    pool = []
    for b in _read("splits", "bills"):
        if not _eligible(b):
            rejected["outside_development"] += 1
            continue
        if b["isolation_group_id"] in blocked:
            rejected["exposed_isolation_group"] += 1
            continue
        doc = docs[address(b)]
        members = _sequence(b, doc, pages, sources)
        if members is None:
            rejected["nonprimary_occurrence"] += 1
            continue
        label = _stratum(b, sources[b["sha256"]], history)
        if label is None:
            rejected["no_matching_stratum"] += 1
            continue
        pool.append(
            dict(
                b,
                stratum=label,
                pdf_id=doc["pdf_id"],
                pages=members,
                conditions=_features(members, frames, vectors),
            )
        )
    return pool, dict(rejected)


def draw(pool):
    """Prefer underrepresented observed conditions, with a stable tie break."""
    used, chosen, counts = set(), [], {}
    for name in ORDER:
        rows = [r for r in pool if r["stratum"] == name]
        groups = {r["isolation_group_id"] for r in rows}
        available = groups - used
        seen = Counter()
        rank = {address(r): sha(encode(["r38-development-v1", name, *address(r)])) for r in rows}

        def priority(r, seen=seen, rank=rank):
            return sum(seen[pair] for pair in r["conditions"].items()), rank[address(r)]

        target = min(QUOTA, len(available))
        for _ in range(target):
            candidate = min((r for r in rows if r["isolation_group_id"] not in used), key=priority)
            used.add(candidate["isolation_group_id"])
            chosen.append(candidate)
            seen.update(candidate["conditions"].items())
        counts[name] = dict(
            eligible_bills=len(rows),
            eligible_groups=len(groups),
            remaining_groups=len(available),
            selected=target,
            shortfall=QUOTA - target,
        )
    counts["adverse_controls"] = dict(
        eligible_bills=0,
        eligible_groups=0,
        remaining_groups=0,
        selected=0,
        shortfall=QUOTA,
        reason="no_authorized_controls",
    )
    return chosen, counts


def build(mode):
    code = store.code(sys.modules[__name__])
    pool, rejected = _pool()
    chosen, strata = draw(pool)
    pages = [dict(p, stratum=r["stratum"]) for r in chosen for p in r["pages"]]
    bills = [{**r, "pages": [list(address(p)) for p in r["pages"]]} for r in chosen]
    check(
        len(set(map(address, pages))) == len(pages)
        and len({r["isolation_group_id"] for r in bills}) == len(bills)
        and all(_eligible(r) for r in bills + pages),
        "Development membership conflict",
    )
    counts = dict(
        bills=len(bills),
        pages=len(pages),
        available_bills=len(pool),
        isolation_groups=len(bills),
        strata=strata,
        excluded_bills=rejected,
        page_roles=Counter(p["role"] for p in pages),
        shortfall=sum(d["shortfall"] for d in strata.values()),
    )
    check(store.code(sys.modules[__name__]) == code, "Draw implementation changed")
    store.publish(
        mode,
        OUT,
        dict(pages=pages, bills=bills),
        code=code,
        inputs=PINS,
        counts=counts,
        priority=list(ORDER),
        quota_per_stratum=QUOTA,
        policy="Development only. Full primary sequences, one per isolation group. "
        "Benchmark and external pilot groups excluded. Versions describe file history. "
        "No field labels or approval for training, transfer or acceptance.",
    )
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    print(json.dumps(build(parser.parse_args().mode), sort_keys=True))
