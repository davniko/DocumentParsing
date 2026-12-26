"""Only reviewed terminations have pooled holds or allow duplicate transmission."""

from copy import deepcopy

import pytest

from scripts.r38_refine import dispatch
from scripts.r38_refine import interruption as issue
from scripts.r38_supervision import store, transport


@pytest.fixture
def incident():
    one = dict(selection=store.PARENT, attempt=1, key="a")
    two = dict(selection=store.PARENT, attempt=2, task="cell_review", key="b")
    log = dict(
        first="2026-12-23 06:00:00",
        last="2026-12-23 11:00:00",
        usage="interrupted_workers",
        selection=store.PARENT,
        confirmed_nano=1_000_000_000,
        old_unconfirmed_nano=transport.RESERVE,
        spend_or_reserved_nano=1_000_000_000 + 3 * transport.RESERVE,
        failed=dict(
            single={"2": store.sha(store.encode(one))},
            cell_repair={"3": store.sha(store.encode(two))},
        ),
    )
    base = dict(
        usage_nano=1_000_000_003,
        zero_byok=True,
        period="current_utc_day",
        field="usage_daily",
        source="https://openrouter.ai/api/v1/key",
    )
    bill = dict(
        incident_sha256=issue.STOP_RECEIPT,
        observations=[
            dict(base, timestamp_utc="2026-12-23 11:01:00+00:00"),
            dict(base, timestamp_utc="2026-12-23 11:11:00+00:00"),
        ],
    )
    return log, bill, one, two


@pytest.mark.parametrize(
    "change",
    [
        lambda meta, r: r.pop(),
        lambda meta, r: r[0].update(zero_byok=False),
        lambda meta, r: r[1].update(usage_nano=r[1]["usage_nano"] + 1),
        lambda meta, r: r[0].update(period="monthly"),
        lambda meta, r: r[1].update(source="unbound"),
        lambda meta, r: r[1].update(field="wrong"),
        lambda meta, r: r[1].update(timestamp_utc="2026-12-23 11:10:59+00:00"),
        lambda meta, r: r[1].update(timestamp_utc="2026-12-24 11:11:00+00:00"),
        lambda meta, r: meta.update(first="2026-12-22 07:00:00"),
        lambda meta, r: meta.update(old_unconfirmed_nano=0),
        lambda meta, r: meta.update(spend_or_reserved_nano=transport.LIMIT + 1),
        lambda meta, r: [x.update(usage_nano=100) for x in r],
        lambda meta, r: [x.update(usage_nano=transport.LIMIT) for x in r],
        lambda meta, r: r.reverse(),
    ],
)
def test_bad_billing(incident, change):
    log, bill, *_ = incident
    change(log, bill["observations"])
    with pytest.raises(ValueError):
        issue.pooled_hold(log, bill["observations"])


@pytest.mark.parametrize("single", [True, False])
def test_closed_worker_binding(incident, single, monkeypatch, tmp_path):
    log, bill, one, two = incident
    monkeypatch.setattr(issue, "STOP", tmp_path)
    monkeypatch.setattr(issue, "STOP_RECEIPT", store.sha(store.encode(log)))
    bill["incident_sha256"] = issue.STOP_RECEIPT
    monkeypatch.setattr(issue, "BILLING_RECEIPT", store.sha(store.encode(bill)))
    (tmp_path / "incident.json").write_bytes(store.encode(log))
    (tmp_path / "billing.json").write_bytes(store.encode(bill))
    serial, binding = (2, one) if single else (3, two)
    cost, data = issue.stopped_entry(serial, binding, log, bill)
    assert cost == 2
    entry = serial, binding, "unconfirmed", cost, data
    assert issue.identified(entry) is single
    assert dispatch.rejection(None, entry) == (issue.REPLAY if single else None)
    for altered in [
        (serial + 1, *entry[1:]),
        (serial, dict(binding, key="x"), *entry[2:]),
        (*entry[:3], cost + 1, data),
        (*entry[:4], dict(deepcopy(data), category="bad")),
    ]:
        with pytest.raises(ValueError):
            issue.identified(altered)
    (tmp_path / "billing.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        issue.identified(entry)
