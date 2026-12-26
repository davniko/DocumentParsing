"""Recognize closed incidents only. A network failure alone never permits replay.

The 02968 local write incident retains each maximum hold. For the later stopped
workers, the provider reported a single key-wide USD total for the UTC day.
The excess over all itemized receipts is held as a pool, allocated upward to
whole nanodollars. No individual missing charge or response is inferred.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from scripts.r38_supervision import transport
from scripts.r38_supervision.store import PARENT, ROOT, check, encode, read_checked, sha

INCIDENT = ROOT / "interruption-02968" / "incident.json"
RECEIPT = "8f9ddacdc35417477974619d53d8eed1dddbe14b90eff40e7311c25fe2906db9"
REPLAY = ["lost_local_settlement"]
STOP = ROOT / "interruption-05437"
STOP_RECEIPT = "a44499977c0d528e1aeec44a38a971a773a3b9428035adab573e3bc6a1901482"
BILLING_RECEIPT = "fdd14eebab489ee865f86f74e2fac1441445ffa23c986cbf21971edd833ab8ea"


def report():
    row = json.loads(read_checked(INCIDENT, RECEIPT))
    check(
        row["usage"] == "failed_local_settlement" and row["selection"] == PARENT, "Unknown incident"
    )
    return row


def failure(serial, binding):
    return dict(
        error_type="LocalSettlementFailure",
        incident_sha256=RECEIPT,
        serial=serial,
        binding_sha256=sha(encode(binding)),
    )


def pooled_hold(report, readings):
    """Reconcile a stopped day prefix, preserving all earlier unknown reserves."""
    first, last = (datetime.fromisoformat(report[k]).replace(tzinfo=UTC) for k in ("first", "last"))
    check(
        first <= last and first.date() == last.date() and len(readings) >= 2,
        "Incomplete billing interval",
    )
    previous = last
    amounts = set()
    for r in readings:
        instant = datetime.fromisoformat(r["timestamp_utc"])
        check(
            instant.tzinfo == UTC
            and previous < instant
            and last.date() == instant.date()
            and r["zero_byok"] is True
            and r["period"] == "current_utc_day"
            and r["source"] == "https://openrouter.ai/api/v1/key"
            and r["field"] == "usage_daily"
            and type(r["usage_nano"]) is int,
            "Unusable provider billing observation",
        )
        amounts.add(r["usage_nano"])
        previous = instant
    # A full request timeout plus the storage grace period must have elapsed.
    # No new dispatch or old hold release occurs during this observation.
    check(
        len(amounts) == 1 and (previous - last).total_seconds() >= 660,
        "Unsettled billing observation",
    )
    pending = sum(len(v) for v in report["failed"].values())
    confirmed = report["confirmed_nano"]
    excess = amounts.pop() - confirmed
    check(
        pending > 0
        and 0 < excess <= pending * transport.RESERVE
        and confirmed + report["old_unconfirmed_nano"] + pending * transport.RESERVE
        == report["spend_or_reserved_nano"]
        <= transport.LIMIT,
        "Unreconciled budget",
    )
    return (excess + pending - 1) // pending


def stopped_entry(serial, binding, incident, budget):
    """A first bill attempt can be restored. An exhausted cell repair cannot."""
    is_bill = "task" not in binding and "first_page" not in binding
    kind = "single" if is_bill else "cell_repair"
    digest = sha(encode(binding))
    check(
        type(serial) is int
        and binding["selection"] == PARENT
        and type(binding["attempt"]) is int
        and (
            binding["attempt"] == 1
            if is_bill
            else binding.get("task") == "cell_review" and binding["attempt"] == 2
        )
        and incident["selection"] == PARENT
        and incident["usage"] == "interrupted_workers"
        and incident["failed"][kind].get(str(serial)) == digest
        and budget["incident_sha256"] == STOP_RECEIPT,
        "Unbound interrupted request",
    )
    cost = pooled_hold(incident, budget["observations"])
    return cost, dict(
        error_type="WorkerStopped",
        incident_sha256=STOP_RECEIPT,
        binding_sha256=digest,
        serial=serial,
        category=kind,
        accounting="pooled_daily_hold",
        budget_sha256=sha(encode(budget)),
    )


def identified(entry):
    i, b, status, cost, data = entry
    if (
        status == "unconfirmed"
        and isinstance(data, dict)
        and data.get("error_type") == "WorkerStopped"
    ):
        incident = json.loads(read_checked(STOP / "incident.json", STOP_RECEIPT))
        budget = json.loads(read_checked(STOP / "billing.json", BILLING_RECEIPT))
        check(
            (cost, data) == stopped_entry(i, b, incident, budget),
            "Unbound worker settlement",
        )
        return data["category"] == "single"
    if (
        status != "unconfirmed"
        or not isinstance(data, dict)
        or data.get("error_type") != "LocalSettlementFailure"
    ):
        return False
    check(
        type(i) is int
        and b["selection"] == PARENT
        and b["attempt"] == 1
        and cost == transport.RESERVE
        and data == failure(i, b)
        and report()["failed"]["database_is_locked"].get(str(i)) == data["binding_sha256"],
        "Unbound local settlement failure",
    )
    return True
