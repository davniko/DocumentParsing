"""Re-read proposed cells under the same spend ledger and routing controls as acquisition."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import cv2
import httpx

from scripts.r38_supervision import acquire, controls, development, reader, transport
from scripts.r38_supervision.store import PARENT, address, check, encode, sha

from . import adjudicate, adjudicate_schema, focus_plan, focused, limited, pool, scope

TASK = "cell_review"
ATTRIBUTE_TASK = "attribute_review"
LANES = ("development", "known_form")

# Use the inventory unit of the initial reader and the three V7 column
# tracks. Do not tell the reviewer which region, if any, is such a unit.
UNITS = "table_bands_v1"
TABLE_BANDS = """
Count a continuous cargo body as one broad canvas, separate from its header.
One band of headings for a single table is one region, including stacked
labels, units and multiple columns. A continuous container schedule body
and a continuous freight grid are each one region within their own function.
Internal column dividers, separate headings within the band, data rows and
multiple entries alone do not make a compound or a missing region.
Still report a compound when one box fuses distinct regions, e.g. a cargo
header and its body, an independent declaration or payment field and a table,
or two separate grids. Do not infer continuity from a shared outer border.
Preserve separate captioned cells outside these bands and report genuine
omissions where requested. Abstain where the boundaries are unclear.
"""


def recorded_units(record):
    """Unversioned ledger entries predate the band rubric. Replay exact bytes only."""
    if "region_units" not in record:
        return None
    check(record["region_units"] == UNITS, "Unknown review inventory unit")
    return UNITS


def check_replay(record, expected):
    if recorded_units(record) is None:
        del expected["region_units"]
    check(expected == record, "Detached review request")


def authorize(plan, key, page, proposal):
    """Bind the physical proposal to the inventory for both issuance and replay."""
    authority = plan.authority[key]
    focus_plan.authorize(page, proposal, authority)
    arm = adjudicate.review_arm(proposal)
    check(
        authority["annotation_lane"] == arm
        and (proposal["stratum"] == "exposed") == (key in plan.corpus.pilot)
        and (
            arm != "development"
            or proposal["stratum"] in (*development.ORDER, "extension", "comparison", "exposed")
        )
        and proposal["native_ref"] == plan.corpus.db.pages[key]
        and proposal["split_binding"] == plan.corpus.groups[key]
        and proposal["regions"]
        and not proposal["reader_errors"],
        "Ineligible full bill review",
    )


def payload(page, proposal, image, errors, *, units=UNITS, clarify=False):
    messages = adjudicate.messages(page, proposal, image)
    if units is not None:
        check(units == UNITS, "Unknown review inventory unit")
        messages[0]["content"] += TABLE_BANDS
    if clarify:
        from . import cell_clarification

        check(units == UNITS and errors is None, "A cell clarification must be blind")
        cell_clarification.instruct(messages, page, proposal)
    messages[0]["content"] += (
        "\nOutput grammar follows. Check the region list, exact partition, then references. "
        "Only cite peers of the SAME role whose instance is primary.\n"
        + json.dumps(adjudicate_schema.Review.model_json_schema(), separators=(",", ":"))
    )
    if errors:
        # Never pass free-form text, annotations or prior span controls back to the reader.
        issues = ["schema_mismatch" if e.startswith("schema:") else e for e in errors]
        messages.append(
            dict(
                role="user",
                content="Recheck the original evidence. Correct these structural issues. "
                "Return the entire answer. " + json.dumps(issues),
            )
        )
    body = dict(
        model=reader.MODEL_ID,
        max_tokens=transport.OUTPUT_LIMIT,
        reasoning={"effort": "xhigh"},
        provider=transport.routing(True),
        response_format=dict(type="json_schema", json_schema=adjudicate.JSON_SCHEMA_SPEC),
        messages=messages,
    )
    return json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def binding(page, proposal, raw, attempt):
    return dict(
        task=TASK,
        region_units=UNITS,
        selection=PARENT,
        sha256=page["source_sha256"],
        page_index=page["source_page_index"],
        raster=page["raster_sha256"],
        proposal_sha256=proposal["proposal_sha256"],
        request_sha256=sha(raw),
        attempt=attempt,
    )


def submit(client, record, raw, *, clarification=None):
    request = json.loads(raw, object_pairs_hook=transport._unique)
    third = record["attempt"] == 3
    check(
        third == (clarification is not None),
        "Bad cell review attempt",
    )
    if record["task"] == ATTRIBUTE_TASK:
        from . import attribute_chain, attribute_review, attributes

        schema = attributes.JSON_SCHEMA_SPEC
        check(record.get("membership") == scope.MEMBERSHIP, "Missing attribute membership")
        attribute_chain.version(record)
        if third:
            attribute_review.verify_clarification(record, raw, clarification)
        else:
            check(
                attribute_review.CLARIFY not in request["messages"][0]["content"],
                "Unexpected clarification",
            )
    else:
        check(record["task"] == TASK, "Wrong review task")
        from . import cell_clarification

        schema = adjudicate.JSON_SCHEMA_SPEC
        cell_clarification.version(record)
        if third:
            cell_clarification.verify_submission(record, raw, clarification)
        else:
            check(
                cell_clarification.GUIDE not in request["messages"][0]["content"],
                "Unexpected cell clarification",
            )
    check(
        record["selection"] == PARENT
        and recorded_units(record) == UNITS
        and request["messages"][0]["role"] == "system"
        and TABLE_BANDS in request["messages"][0]["content"]
        and type(record["attempt"]) is int
        and (record["attempt"] in (1, 2) or third)
        and record["request_sha256"] == sha(raw)
        and request["provider"] == transport.routing(True)
        and request["provider"]["zdr"] is True
        and request["provider"]["data_collection"] == "deny"
        and request["model"] == reader.MODEL_ID
        and request["max_tokens"] == transport.OUTPUT_LIMIT
        and request["reasoning"] == {"effort": "xhigh"}
        and request["response_format"] == dict(type="json_schema", json_schema=schema)
        and set(request)
        == {"model", "max_tokens", "reasoning", "response_format", "provider", "messages"},
        "Bad cell review binding or payment controls",
    )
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
    return serial, record, status, cost, data


def index(records):
    from . import cell_clarification

    result = defaultdict(list)
    for row in records:
        b = row[1]
        if "task" not in b or b["task"] in (limited.TASK, focused.TASK, ATTRIBUTE_TASK):
            continue
        check(
            b["task"] == TASK and b["selection"] == PARENT and "first_page" not in b, "Unknown task"
        )
        entries = result[address(b)]
        check(
            len(entries) < 3 and type(b["attempt"]) is int and b["attempt"] == len(entries) + 1,
            "Review order changed",
        )
        cell_clarification.version(b)
        if b["attempt"] == 3:
            cell_clarification.check_history(entries, row)
        entries.append(row)
    return dict(result)


def validate(page, proposal, entry, spans):
    serial, b, status, cost, data = entry
    check(status != "pending", "Pending review")
    if status == "answered":
        check(
            data["model"] == reader.MODEL_ID
            and data["finish_reason"] == "stop"
            and type(data["reasoning_tokens"]) is int
            and data["reasoning_tokens"] > 0,
            "Unusable review response",
        )
        v = adjudicate.validate(page, proposal, data["content"], verified_spans=spans)
    else:
        v = dict(errors=["api:" + status], review_reasons=[], diagnostics={}, decisions=None)
    return dict(
        **v,
        call_id=serial,
        binding=b,
        status=status,
        cost_or_reservation_nano=cost,
        response_sha256=sha(encode(data)),
        training_approved=False,
    )


def replay(page, proposal, image, entries, spans):
    prior = None
    for attempt, entry in enumerate(entries, 1):
        if attempt == 3:
            check(entry[1]["attempt"] == 3, "Unjustified review repair")
            from . import cell_clarification

            cell_clarification.check_history(entries[:2], entry)
            raw = payload(page, proposal, image, None, clarify=True)
            expected = cell_clarification.binding(
                page, proposal, raw, prior, entry[1]["plan_sha256"]
            )
            check_replay(entry[1], expected)
            prior = dict(**validate(page, proposal, entry, spans), previous_attempt=prior)
            continue
        check(
            attempt == 1 or (attempt == 2 and prior["status"] == "answered" and prior["errors"]),
            "Unjustified review repair",
        )
        raw = payload(
            page,
            proposal,
            image,
            prior["errors"] if prior else None,
            units=recorded_units(entry[1]),
        )
        check_replay(entry[1], binding(page, proposal, raw, attempt))
        prior = dict(**validate(page, proposal, entry, spans), previous_attempt=prior)
    return prior


def run(workers, limit, repair, send):
    # Share the lock with focused and revisit even on the original panel.
    with focused._single_sender(send):
        _original(workers, limit, repair, send)


def _original(workers, limit, repair, send):
    check(workers > 0 and (limit is None or limit > 0), "Bad window")
    corpus = acquire.Corpus()
    plan = scope.Plan(corpus)
    controls_db = controls.Controls()
    records = scope.snapshot()
    existing = index(records)
    cropped = focused.index(records)
    keys = plan.lane("prior")
    check(existing.keys() <= set(keys), "Unexpected review scope")
    jobs = []
    for k in keys:
        plan.guard(k)
        retired = k in cropped or k in corpus.pilot
        if k not in existing:
            if not repair and not retired:
                jobs.append((k, None))
        else:
            page = corpus.page(k)
            prior = replay(
                page, plan.original[k], corpus.image(k), existing[k], controls_db.spans(k, page)
            )
            if (
                repair
                and not retired
                and prior["errors"]
                and prior["status"] == "answered"
                and not prior["previous_attempt"]
            ):
                jobs.append((k, prior["errors"]))
    jobs = jobs[:limit]
    print("New semantic reviews", len(jobs), flush=True)

    def work(client, job):
        k, errors = job
        plan.guard(k)
        page = corpus.page(k)
        proposal = plan.original[k]
        image = corpus.image(k)
        raw = payload(page, proposal, image, errors)
        del image
        if client is None:
            return sha(raw)
        entry = submit(client, binding(page, proposal, raw, 2 if errors else 1), raw)
        v = validate(page, proposal, entry, controls_db.spans(k, page))
        if v["status"] != "answered":
            return v["status"], entry[3]
        return ("invalid" if v["errors"] else "parsed"), entry[3]

    if send and jobs:
        pool.dispatch(jobs, workers, work)
    elif not send:
        check(len({work(None, j) for j in jobs}) == len(jobs), "Duplicate reviews")


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--send", action="store_true")
    parser.add_argument("--repair", action="store_true")
    run(**vars(parser.parse_args()))
