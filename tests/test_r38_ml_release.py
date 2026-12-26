"""Run a real certificate chain over a fictitious allocation archive."""

import json
from types import SimpleNamespace

import pytest
from test_r38_allocation_audit import _archive

from scripts.r38_refine import ml_release as ml
from scripts.r38_supervision.store import encode, sha


def _source(monkeypatch, path, *, final=False, count=1):
    _, _, issue = _archive(monkeypatch, path, final=final, count=count)
    issue()
    cert = ml.allocation_audit.directory(3, final) / "summary.json"
    monkeypatch.setattr(ml, "ROOT", path)
    pages = ml.conditional_questions._pages

    def rows(*args):
        for row, *rest in pages(*args):
            yield dict(row, route="measurements"), *rest

    monkeypatch.setattr(ml.conditional_questions, "_pages", rows)

    def evidence(*args):
        extra = dict(
            columns=dict(drawn=[], starts=[], suffix=None),
            font=None,
            boxes={},
            independent={},
            independent_types={},
            tint={},
            controls={},
            entry={},
            freight=False,
            rotation={},
            borders=dict(drawn={}, absent={}, diagnostics={}),
        )
        return (
            extra,
            dict(box_veto={}, narrow_overlap={}, freight=dict(reason="already_observed")),
            SimpleNamespace(boxes=dict.fromkeys(args[-1]["targets"]["region_order"])),
        )

    monkeypatch.setattr(ml.ml_projection, "evidence", evidence)
    return cert, ml.directory(3, final)


@pytest.mark.parametrize("final", [False, True])
def test_full_shards_plus_one_withheld_page(monkeypatch, tmp_path, final):
    cert, dest = _source(monkeypatch, tmp_path, final=final, count=65)
    pin = sha(cert.read_bytes())
    for mode in ("build", "verify"):
        ml.run(mode, 3, pin, final)
    summary = json.loads((dest / "summary.json").read_bytes())
    assert summary["counts"]["all"]["pages"] == 65
    assert summary["routes"] == {"base": 65, "held": 1}
    assert summary["training_approved"] is summary["joint_conditioning_approved"] is False
    tail = json.loads((dest / "fields/0001.jsonl").read_bytes())
    assert tail["field_supervision_approved"] is final and not tail["training_approved"]
    assert tail["loss_weight"] == (1 if final else None)
    for k in ("local", "allocation", "ml"):
        doc = json.loads((dest / f"richness_{k}.jsonl").read_bytes())
        assert doc["breakdown"]["F"]["pages"] == 65
    (held,) = [
        json.loads(line)
        for line in (dest / "index.jsonl").read_bytes().splitlines()
        if json.loads(line)["scope"] == "held"
    ]
    assert held["target"] is held["trace"] is None


@pytest.mark.parametrize(
    "name",
    [
        "parents",
        "code",
        "protocol",
        "approval",
        "transfer",
        "through",
        "final",
        "counts",
        "use",
        "field_approval",
    ],
)
def test_resealed_parent_corruption(monkeypatch, tmp_path, name):
    cert, _ = _source(monkeypatch, tmp_path)
    att = json.loads(cert.read_bytes())
    if name == "parents":
        att["parents"]["unrelated"] = "a" * 64
    if name == "code":
        att["code"] = {}
    if name == "use":
        att["use"] = "approved"
    if name == "approval":
        att["training_approved"] = True
    if name == "field_approval":
        att["field_supervision_approved"] = True
    if name == "transfer":
        att["transfer_certified"] = True
    if name == "protocol":
        att["protocol"] = "wrong"
    if name == "through":
        att["through"] = 3.0
    if name == "final":
        att["final"] = True
    if name == "counts":
        att["counts"]["routes"]["held"] = False
    cert.write_bytes(encode(att))
    with pytest.raises(ValueError):
        ml.run("build", 3, sha(cert.read_bytes()), False)


@pytest.mark.parametrize(
    "name",
    [
        "summary.json",
        "fields/0000.jsonl",
        "evidence/0000.jsonl",
        "index.jsonl",
        "richness_ml.jsonl",
        "extra.jsonl",
    ],
)
def test_detect_corruption(monkeypatch, tmp_path, name):
    cert, dest = _source(monkeypatch, tmp_path)
    pin = sha(cert.read_bytes())
    ml.run("build", 3, pin, False)
    (dest / name).write_bytes(b"{}")
    with pytest.raises(ValueError):
        ml.run("verify", 3, pin, False)
