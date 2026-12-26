"""Paid, resumable first reads and validator-guided repair of approved R38 panels."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import cv2
import httpx
from PIL import Image

from . import deskew, frames, native, reader, transport
from .store import PARENT, ROOT, address, check, encode, read_checked, sha, table

# Pin the evidence itself as well as each file referenced by its receipt.
PINS = {
    "development": "95b45eb57575f14d378dd01321116eb7a4ebf729e8f20ac2ebaf02920a28b2d3",
    "frames": "3766e749e847c2893b3ff24176b73f48c99d011c775584385d570126e11df0b0",
    "native": "9ffeaeffc4b644e798c6efa1c8eb9165342718e79adc2a0d6ac9766bf4ce5577",
    "splits": "5e315026157f3c83c6cf18afe3a590ed1c29964d2efda3149320072e35189a88",
}
PANEL = Path("artifacts/step1-layout-tools-bench-24/panel_24_manifest.json")
PANEL_SHA = "5da74607cb0898c25021853144afb263fc13b9b86009aed8c877a83d8a2f0669"
EXPOSED = ("G03", "G04", "G05", "G06", "G07", "G08", "H01", "H02", "H03", "H09", "H10")


def pinned(stage, digest):
    info = json.loads(read_checked(ROOT / stage / "summary.json", digest))
    check(
        info["selection_sha256"] == PARENT and info["training_approved"] is False,
        "Foreign or approved evidence",
    )
    return info


def scope(db, transforms):
    info = pinned("splits", PINS["splits"])
    rows = table(ROOT / "splits", "pages.jsonl", info["files"])
    groups = {address(p): p for p in rows}
    check(
        len(rows) == len(groups) and groups.keys() == db.selected.keys() == transforms.keys(),
        "Conflicting population",
    )
    for k, g in groups.items():
        p = db.selected[k]
        check(
            all(p[f] == g[f] for f in ("owner", "use", "split", "role"))
            and all(row["training_approved"] is False for row in (p, g, transforms[k]))
            and p["raster_sha256"] == transforms[k]["raster_sha256"],
            "Conflicting scope",
        )
    return groups


def exposed(db):
    by_image = defaultdict(list)
    for k, p in db.selected.items():
        by_image[p["raster_sha256"]].append(k)
    pilot = {}
    for row in json.loads(read_checked(PANEL, PANEL_SHA)):
        tag = row["tag"][:3]
        if tag in EXPOSED:
            (key,) = by_image[sha(Path(row["raster_wsl"]).read_bytes())]
            p = db.selected[key]
            check(
                p["use"] == "bill" and p["role"] == "F" and p["split"] == "train", "Bad pilot scope"
            )
            pilot[key] = tag
    check(sorted(pilot.values()) == list(EXPOSED), "Changed pilot cohort")
    return pilot


def index(records, *, pairs=False):
    by_key = defaultdict(list)
    for serial, binding, status, cost, data in records:
        check(binding["selection"] == PARENT, "Foreign ledger lineage")
        if ("first_page" in binding) != pairs:
            continue
        key = address(binding)
        check(
            binding["attempt"] == len(by_key[key]) + 1,
            "Unexpected request lineage",
        )
        by_key[key].append((serial, binding, status, cost, data))
    return dict(by_key)


def validation(page, entry, spans=()):
    _, _, status, _, data = entry
    if status != "answered":
        return dict(parsed=None, errors=["api:" + status], review_reasons=[], diagnostics={})
    check(data["model"] == reader.MODEL_ID and data["finish_reason"] == "stop", "Unusable response")
    return reader.validate_response(
        page, data["content"], reasoning_tokens=data["reasoning_tokens"], verified_spans=spans
    )


def source_image(db, key, transforms):
    return deskew.rectify(frames.image(db.selected[key]), transforms[key])


def payload(page, bgr, feedback=()):
    return reader.build_request(page, Image.fromarray(bgr[:, :, ::-1]), feedback=feedback)


def verify_lineage(key, page, bgr, entries):
    """Rebuild the exact request, including the five superseded sorted-schema probes."""
    stage = None
    errors = ()
    for entry in entries:
        _, binding, outcome, _, _ = entry
        check(
            address(binding) == key and binding["raster"] == page["raster_sha256"],
            "Detached reader call",
        )
        check(
            stage in (None, "probe", "quarantined_route") or (stage == "blind" and errors),
            "Unjustified reread",
        )
        request = payload(page, bgr, errors)
        pin = binding["request_sha256"]
        if stage == "quarantined_route":
            check(pin == sha(transport.prepare(request, by_price=True)), "Unreproducible reroute")
            stage = "blind"
        elif transport.matches_price_request(transport.prepare(request, by_price=True), pin):
            stage = "repair" if errors else "blind"
        elif not errors and pin == sha(transport.prepare(request)):
            stage = "blind"
        elif stage is None and pin == sha(encode(dict(request, provider=transport.ROUTE))):
            stage = "probe"
        else:
            raise ValueError("Unreproducible request")
        if (
            stage == "blind"
            and outcome == "missing_reasoning"
            and isinstance(entry[-1], dict)
            and entry[-1].get("provider") == "PrimaLabs"
        ):
            stage = "quarantined_route"
        if stage == "blind" and outcome == "answered":
            errors = validation(page, entry)["errors"]
    return stage


def development(db, groups):
    info = pinned("development", PINS["development"])
    rows = table(ROOT / "development", "pages.jsonl", info["files"])
    pilot = {}
    for row in rows:
        k = address(row)
        check(
            k not in pilot
            and row["use"] == "bill"
            and row["development_eligible"] is True
            and row["training_approved"] is False
            and row["split"] in ("train", "expansion")
            and all(row[name] == v for name, v in groups[k].items())
            and row["raster_sha256"] == db.pages[k]["raster_sha256"]
            and row["logical_index"] == db.pages[k]["logical_index"],
            "Invalid development use",
        )
        pilot[k] = row["stratum"]
    check(len(pilot) == 199, "Missing development pages")
    return pilot


class Corpus:
    def __init__(self):
        for stage, digest in PINS.items():
            pinned(stage, digest)
        self.db = native.NativeIndex()
        self.transforms = frames.records()
        self.groups = scope(self.db, self.transforms)
        self.pilot = exposed(self.db)
        self.development = development(self.db, self.groups)
        check(
            all(
                self.groups[k]["development_eligible"] is True
                and self.groups[k]["disposition"] == "development"
                for k in self.pilot
            ),
            "Exposed page outside development",
        )
        check(self.pilot.keys().isdisjoint(self.development), "Reused pilot page")

    def page(self, key):
        return frames.aligned(self.db.get(key), self.transforms[key])

    def image(self, key):
        return source_image(self.db, key, self.transforms)


def acquire(corpus, keys, workers, repair):
    transport.init()
    prior = index(transport.records())
    check(
        workers > 0 and set(keys) <= (corpus.pilot.keys() | corpus.development.keys()),
        "Unauthorized request",
    )
    check(len(keys) == len(set(keys)), "Duplicate request")
    check(all(prior[k][-1][2] != "pending" for k in keys if k in prior), "Unsettled calls")
    jobs = []
    known = Counter()
    for key in keys:
        history = prior.get(key, [])
        if not history:
            if not repair:
                jobs.append((key, history, ()))
            continue
        page = corpus.page(key)
        latest = history[-1]
        stage = verify_lineage(key, page, corpus.image(key), history)
        known[latest[2]] += 1
        if repair and stage == "quarantined_route":
            jobs.append((key, history, ()))
        if repair and latest[2] == "answered" and stage == "blind":
            errors = validation(page, latest)["errors"]
            if errors:
                jobs.append((key, history, errors))
    print(f"Verified existing calls by page outcome {dict(known)}", flush=True)
    if not jobs:
        print("No eligible new requests", flush=True)
        return

    def work(client, job):
        key, history, errors = job
        page = corpus.page(key)
        image = corpus.image(key)
        body = payload(page, image, errors)
        del image
        raw = transport.prepare(body, by_price=True)
        del body
        entry = transport.submit(client, key, page["raster_sha256"], raw, len(history) + 1)
        serial, status, data, cost = entry
        val = validation(page, (serial, None, status, cost, data))
        return ("invalid" if val["errors"] else "parsed") if status == "answered" else status, cost

    dispatch(jobs, workers, work)


def dispatch(jobs, workers, work):
    totals = Counter()
    begin = time.monotonic()
    print(f"{len(jobs)} requests scheduled", flush=True)
    total = 0
    with (
        httpx.Client(
            timeout=600,
            trust_env=False,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
            },
        ) as client,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        # Keep the outstanding window bounded so an endpoint outage can't exhaust the budget.
        pending = set()

        while jobs or pending:
            while jobs and len(pending) < workers:
                pending.add(pool.submit(work, client, jobs.pop()))
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                outcome, cost = future.result()
                totals[outcome] += 1
                total += cost
                check(
                    outcome in ("parsed", "invalid", "incomplete"),
                    f"Paid batch stopped on {outcome}",
                )
            print(
                f"{time.monotonic() - begin:.1f}s {dict(totals)} ${total / transport.NANO:.6f}",
                flush=True,
            )


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("exposed", "development"))
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    corpus = Corpus()
    panel = corpus.pilot if args.panel == "exposed" else corpus.development
    acquire(corpus, list(panel), args.workers, args.repair)
