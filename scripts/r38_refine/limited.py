"""Static print review on explicitly permitted fragments and references only.

No ownership of filled entries, authoritative text, document predictions, history
controls or packet comparisons. Two photographed stacks have hand-reviewed
visible windows in upright pixels. Omitted pixels and line IDs never go on wire.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

import cv2
import httpx
import numpy as np
from PIL import Image

from scripts.r38_supervision import (
    acquire,
    controls,
    extents,
    pixels,
    projection,
    reader,
    release,
    transport,
)
from scripts.r38_supervision.store import PARENT, ROOT, address, check, encode, read_checked, sha

from . import interruption, limited_schema, pool, reading, scope

TASK = "limited_read"
WINDOWS = ROOT / "limited_windows" / "windows.jsonl"
WINDOW_PIN = "0d282ab1f79cc43c9a3b24d6fe91f809323ec436c8af34ff1de32957a96a47e1"
_BINDING = {
    "task",
    "selection",
    "membership",
    "windows",
    "sha256",
    "page_index",
    "raster",
    "request_sha256",
    "attempt",
}
_LIMITS = {"local": ("local_only", "visible_evidence_only"), "fixed": ("fixed", "fixed_print_only")}
_FAILURES = {"incomplete", "http_error", "unconfirmed", "wrong_model", "missing_reasoning"}


def modules():
    return [sys.modules[__name__], limited_schema, interruption]


def _visible(page, image, window):
    """Keep the original frame and native numbering. Never overwrite the source."""
    w, h = page["deskew_wh"]
    check(image.shape == (h, w, 3) and image.dtype == np.uint8, "Detached raster dimensions")
    if window is None:
        return page, image, [0, 0, 1000, 1000]
    x, y, u, v = window["visible_xyxy"]
    check(
        window["deskew_wh"] == [w, h]
        and 0 <= x < u <= w
        and 0 <= y < v <= h
        and address(window) == (page["source_sha256"], page["source_page_index"])
        and window["raster"] == page["raster_sha256"],
        "Detached privacy window",
    )
    excluded = []
    lines = []
    for line in page["ocr_lines"]:
        left, top, right, bottom = line["box_deskewed"]
        if line["text"].strip() and not (x <= left and right <= u and y <= top and bottom <= v):
            check(right <= x or bottom <= y or left >= u or top >= v, "Window cuts an OCR box")
            excluded.append(line["native_idx"])
            line = dict(line, text="")
        lines.append(line)
    check(excluded and excluded == window["excluded_line_ids"], "Changed native exclusion set")
    masked = np.full_like(image, 255)
    masked[y:v, x:u] = image[y:v, x:u]
    bounds = [math.ceil(x * 1000 / w), math.ceil(y * 1000 / h), u * 1000 // w, v * 1000 // h]
    return dict(page, ocr_lines=lines), masked, bounds


class Plan:
    def __init__(self, corpus):
        self.corpus = corpus
        self.pages = {
            k: r
            for k, r in scope.membership(corpus).items()
            if r["limited_review_eligible"] is True
        }
        self.withheld = {}
        windows = [json.loads(line) for line in read_checked(WINDOWS, WINDOW_PIN).splitlines()]
        self.windows = {address(r): r for r in windows}
        check(
            len(self.windows) == len(windows) == 2
            and self.windows.keys() <= self.pages.keys()
            and Counter(r["use"] for r in self.pages.values()) == {"local": 397, "fixed": 27},
            "Changed restricted scope",
        )
        for key in self.pages:
            self.guard(key)

    def guard(self, key):
        check(key in self.pages, "Outside limited review membership")
        r = self.pages[key]
        selected = self.corpus.db.selected[key]
        native = self.corpus.db.pages[key]
        group = self.corpus.groups[key]
        check(
            address(r) == address(group) == address(selected) == address(native) == key
            and all(r[k] == v for k, v in group.items())
            and all(r[k] == selected[k] for k in ("split", "use", "owner", "role", "raster_only"))
            and r["raster_sha256"] == selected["raster_sha256"] == native["raster_sha256"]
            and selected["artwork"] == "primary"
            and selected["training_approved"] is False
            and r["split"] in ("train", "expansion")
            and r["disposition"] in ("development", "boundary_review", "limited_only")
            and r["prior_stage_status"] == "unrequested"
            and not r["shipment_boundaries"]
            and r["use"] in _LIMITS
            and r["annotation_lane"] == _LIMITS[r["use"]][0]
            and r["annotation_holds"] == [_LIMITS[r["use"]][1]]
            and r["limited_review_eligible"] is True
            and r["training_approved"]
            is r["annotation_eligible"]
            is r["transfer_approved"]
            is False
            and (
                r["raster_only"] is False
                or (
                    r["use"] == "local"
                    and r["source_basis"] == "rendered_face_only"
                    and selected["source_path"] is None
                )
            ),
            "Invalid limited reading permission",
        )
        if key in self.windows:
            w = self.windows[key]
            check(
                w["membership"] == scope.MEMBERSHIP
                and w["training_approved"] is False
                and w["record"] == native["record_sha256"]
                and w["role"] == r["role"]
                and r["source_basis"] == "clipped"
                and r["use"] == "local",
                "Changed window authority",
            )

    def view(self, key):
        self.guard(key)
        p = self.corpus.page(key)
        check(
            (p["source_sha256"], p["source_page_index"]) == key
            and controls._raw_hash(p) == self.corpus.db.pages[key]["record_sha256"],
            "Detached limited native observation",
        )
        return _visible(p, self.corpus.image(key), self.windows.get(key))


def payload(page, image, bounds, errors=None):
    check(
        page["use"] in _LIMITS
        and page["split"] in ("train", "expansion")
        and page["training_approved"] is False,
        "Limited request on wrong page",
    )
    # Reuse the clean image, indexed image and OCR serializer only. The full
    # page system message and schema must never become part of this request.
    user = reader.build_request(page, Image.fromarray(image[:, :, ::-1]))["messages"][1]
    prompt = limited_schema.PROMPT + "\nVisible window (0..1000): " + json.dumps(bounds)
    messages = [dict(role="system", content=prompt), user]
    if errors and errors != interruption.REPLAY:
        feedback = reading._feedback(errors)
        messages.append(
            dict(
                role="user",
                content="Recheck the original partition. Correct only from visible "
                "evidence and return the entire object. Cell R01 denotes the first region. "
                "Check every box against the visible window. " + json.dumps(feedback),
            )
        )
    body = dict(
        model=reader.MODEL_ID,
        max_tokens=transport.OUTPUT_LIMIT,
        reasoning={"effort": "xhigh"},
        provider=transport.routing(True),
        response_format=dict(type="json_schema", json_schema=limited_schema.SCHEMA),
        messages=messages,
    )
    return json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def binding(page, raw, attempt):
    return dict(
        task=TASK,
        selection=PARENT,
        membership=scope.MEMBERSHIP,
        windows=WINDOW_PIN,
        sha256=page["source_sha256"],
        page_index=page["source_page_index"],
        raster=page["raster_sha256"],
        request_sha256=sha(raw),
        attempt=attempt,
    )


def index(records):
    result = defaultdict(list)
    for entry in records:
        b = entry[1]
        if b.get("task") != TASK:
            continue
        check(
            set(b) == _BINDING
            and b["selection"] == PARENT
            and b["membership"] == scope.MEMBERSHIP
            and b["windows"] == WINDOW_PIN
            and type(b["page_index"]) is int
            and type(b["attempt"]) is int,
            "Wrong limited task binding",
        )
        prior = result[address(b)]
        check(len(prior) < 2 and b["attempt"] == 1 + len(prior), "Limited read order changed")
        prior.append(entry)
    return dict(result)


def _validate(page, bounds, entry):
    _, _, status, _, data = entry
    if status != "answered":
        check(status in _FAILURES, "Unknown or pending limited read")
        return dict(parsed=None, errors=["api:" + status], review_reasons=[], diagnostics={})
    check(
        data["model"] == reader.MODEL_ID
        and data["finish_reason"] == "stop"
        and type(data["reasoning_tokens"]) is int
        and data["reasoning_tokens"] > 0,
        "Unusable limited response",
    )
    return limited_schema.validate(page, data["content"], bounds)


def _replay(view, entries):
    page, image, bounds = view
    check(entries, "Missing limited reads")
    attempts = []
    errors = None
    for attempt, entry in enumerate(entries, 1):
        serial, b, status, cost, data = entry
        check(attempt == 1 or (attempt == 2 and errors), "Unjustified limited read repair")
        check(
            type(b["attempt"]) is int
            and type(b["page_index"]) is int
            and b == binding(page, payload(page, image, bounds, errors), attempt),
            "Detached limited read",
        )
        result = _validate(page, bounds, entry)
        errors = result["errors"] if status == "answered" else None
        if interruption.identified(entry):
            errors = interruption.REPLAY
        attempts.append(
            dict(
                call_id=serial,
                binding=b,
                status=status,
                cost_or_reservation_nano=cost,
                response_sha256=sha(encode(data)),
                training_approved=False,
                errors=result["errors"],
                review_reasons=result["review_reasons"],
                diagnostics=result["diagnostics"],
            )
        )
    return result, attempts


def _mask(result, window):
    # Neither a zero count nor an empty table is evidence about the shipment.
    # Packet and value fields stay null even on a perfectly measured form.
    for field in ("cargo_logical_records", "unresolved_record_line_ids"):
        result[field] = None
    masks = result["masks"]
    masks["cargo_logical_records"] = None
    # A global font vote includes entered text. Keep its physical audit
    # separately. An out-of-scope field is not a request for a new reader.
    result["base_font_family"] = None
    masks["controls"]["base_font_family"] = "unresolved"
    out_of_scope = {
        f"{field}:unknown"
        for field in (*limited_schema.PageEvidence.model_fields, "visual_defects")
    }
    result["review_reasons"] = [
        issue for issue in result["review_reasons"] if issue not in out_of_scope
    ]
    for name in ("cargo_columns", "container_columns", "freight_columns"):
        if result[name] == []:
            result[name] = None
            masks[name] = ["unresolved"] * len(masks[name])
    if window:
        for name in ("outer_margins_norm", "default_border_weight"):
            result[name] = None
            masks["controls"][name] = "unresolved"
        # A crop edge can masquerade as a rule. No complete slot on this
        # fragment is supported without manually checking the uncensored side.
        masks["regions"] = ["unresolved"] * len(masks["regions"])
    result["scope_limits"] = dict(
        evidence="visible_fixed_print_only",
        shipment_facts=False,
        packet=False,
        entered_values=False,
        absence=False,
        transfer=False,
        static_text_reuse=False,
        window=window["visible_xyxy"] if window else None,
        excluded_line_ids=window["excluded_line_ids"] if window else [],
    )


def evaluate(evidence, plan, key, entries):
    check(plan.corpus is evidence.corpus, "Foreign limited evidence")
    page, image, bounds = plan.view(key)
    check(evidence.panels[key] == "limited_" + page["use"], "Wrong limited panel")
    validation, attempts = _replay((page, image, bounds), entries)
    obs = validation["parsed"]
    window = plan.windows.get(key)
    vec = evidence.vec.get(key)
    if page["raster_only"]:
        check(not vec["objects"], "Unexpected objects behind raster-only image")
    if window:
        check(all(o["kind"] == "image" for o in vec["objects"]), "Unexpected window primitives")
    measured = None
    if obs:
        measured = pixels.measure_page(
            image,
            page,
            obs["regions"],
            dpi=page["effective_dpi"],
            vectors=None if window else vec,
            wired=None if window else evidence.wired[key]["candidates"],
        )
    result = projection.build_proposal(page, validation, measured, evidence.vec.pages[key], vec)
    extent = extents.audit(page, result) if obs else None
    _mask(result, window)
    issues = ["restricted_scope:" + page["use"], "static_print_requires_verification"]
    if window:
        issues.append("limited_window")
    if extent and extent["polygon_center_outside"]:
        issues.append("polygon_center_outside")
    if extent and extent["polygon_tolerant_spills"]:
        issues.append("polygon_beyond_tolerance")
    result.update(
        extent_audit=extent,
        native_ref=plan.corpus.db.pages[key],
        stratum=evidence.panels[key],
        split_binding=plan.corpus.groups[key],
        attempts=attempts,
        control_line_ids=[],
        control_spans=0,
        control_issues=[],
    )
    return key, release.gate(result, evidence.baseline(key), issues)


def schedule(plan, records, repair):
    history = index(records)
    check(history.keys() <= plan.pages.keys(), "Foreign limited reads")
    jobs = []
    for k in sorted(plan.pages):
        plan.guard(k)
        prior = history.get(k)
        if prior:
            result, _ = _replay(plan.view(k), prior)
            if repair and len(prior) == 1:
                if interruption.identified(prior[0]):
                    jobs.append((k, interruption.REPLAY))
                elif prior[0][2] == "answered" and result["errors"]:
                    jobs.append((k, result["errors"]))
        elif not repair:
            jobs.append((k, None))
    return jobs


def _work(client, plan, job):
    key, errors = job
    page, image, bounds = plan.view(key)
    raw = payload(page, image, bounds, errors)
    del image
    if client is None:
        return sha(raw)
    request = json.loads(raw, object_pairs_hook=transport._unique)
    check(
        request["model"] == reader.MODEL_ID
        and request["max_tokens"] == transport.OUTPUT_LIMIT
        and request["provider"] == transport.routing(True)
        and request["provider"]["zdr"] is True
        and request["provider"]["data_collection"] == "deny"
        and request["reasoning"] == {"effort": "xhigh"}
        and request["response_format"]
        == dict(type="json_schema", json_schema=limited_schema.SCHEMA)
        and set(request)
        == {"model", "max_tokens", "provider", "reasoning", "response_format", "messages"},
        "Refusing unauthorized limited read",
    )
    del request
    record = binding(page, raw, 2 if errors else 1)
    serial = transport.reserve(record)
    try:
        response = client.post(transport.URL, content=raw, follow_redirects=False)
        status, data, cost = transport.extract(response)
    except (
        httpx.HTTPError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        ArithmeticError,
    ) as exc:
        status, data, cost = "unconfirmed", {"error_type": type(exc).__name__}, transport.RESERVE
    transport.finish(serial, status, data, cost)
    if status != "answered":
        return status, cost
    v = _validate(page, bounds, (serial, record, status, cost, data))
    return ("invalid" if v["errors"] else "parsed"), cost


def run(workers, limit, repair, send):
    check(workers > 0 and (limit is None or limit > 0), "Bad limited window")
    plan = Plan(acquire.Corpus())
    jobs = schedule(plan, scope.snapshot(), repair)[:limit]
    print(
        "Limited print reads",
        len(jobs),
        dict(Counter(plan.pages[k]["use"] for k, _ in jobs)),
        flush=True,
    )

    def work(client, job):
        return _work(client, plan, job)

    if send:
        pool.dispatch(jobs, workers, work)
    else:
        check(len({work(None, j) for j in jobs}) == len(jobs), "Duplicate limited requests")


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--send", action="store_true")
    run(**vars(parser.parse_args()))
