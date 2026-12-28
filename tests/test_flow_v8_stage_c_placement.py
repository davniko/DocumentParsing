"""Fair paired comparisons must preserve hard failures and unchanged packet inputs."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from document_ocr.synthesis.flow_v8 import grammar as g
from document_ocr.synthesis.flow_v8.packets import MultiPagePacketBlueprint
from document_ocr.synthesis.flow_v8.renderer import RenderPageBlueprint
from scripts import flow_v8_stage_c_placement as trial


def test_noise_independent_of_batch_shape_and_rejections():
    rows = [{"seed": i} for i in [3, 20, 41]]
    reference = trial.noise(rows, 85, 128, "cpu")
    second = trial.noise(list(reversed(rows[1:])), 36, 128, "cpu")
    for k, v in reference.items():
        torch.testing.assert_close(second[k], v.flip(0)[:2, : second[k].size(1)], atol=0, rtol=0)
        assert not torch.equal(v[0], v[2])
    long = trial.noise(rows, 136, 128, "cpu")
    longest = trial.noise(rows, g.MAX_SEQ_LEN, 128, "cpu")
    for k, v in long.items():
        assert torch.equal(v, longest[k][:, : v.size(1)])
        assert torch.equal(v[:, : reference[k].size(1)], reference[k])
    assert long["z_node"].size(1) == 136
    with pytest.raises(ValueError, match="budget"):
        trial.noise(rows, g.MAX_SEQ_LEN + 1, 128, "cpu")


def test_archive_digest_checked_before_deserializing(tmp_path):
    (tmp_path / "replay").mkdir()
    (tmp_path / "replay" / "000.pkl").write_bytes(b"not the archived packet")
    with pytest.raises(ValueError, match="Unrecognized packet"):
        trial.archived_packets(tmp_path)


def test_replace_front_preserves_packet_pages():
    def page(identifier, role):
        return RenderPageBlueprint(
            identifier, role, "full_ruled", False, 0.70, (0.0, 0.0, 1.0, 1.0), (), (), None, None
        )

    front = page("p0", "cover_bl")
    pkt = MultiPagePacketBlueprint(
        "p",
        None,
        "full_ruled",
        False,
        0.70,
        "mode_a_lm",
        front,
        (page("p1", "continuation_rider"),),
        page("p2", "legal_terms"),
        (page("p3", "legal_terms"),),
    )
    replaced = trial.replace_front(pkt, replace(front, aspect_ratio=0.75))
    assert replaced.cover.total_pages == 4
    assert {
        p.aspect_ratio for p in (replaced.cover, *replaced.riders, *replaced.legal_pages())
    } == {0.75}
    assert [p.page_id for p in replaced.all_pages()] == ["p0", "p1", "p2", "p3"]
    assert pkt.cover.aspect_ratio == 0.70
    with pytest.raises(ValueError, match="violates"):
        trial.replace_front(pkt, replace(front, has_freight_grid=True))
    with pytest.raises(ValueError, match="violates"):
        trial.replace_front(pkt, replace(front, form_style="semi_ruled_horiz"))


def test_read_trials_checks_prompts_semantics_and_missing_attempts(tmp_path, monkeypatch):
    req = SimpleNamespace(form_style="full_ruled", has_freight_grid=False, density_bucket="medium")
    cases = {"p": {"req": req}}
    monkeypatch.setattr(trial, "_PANELS", {"replay": 1})
    prompt = g.build_conditioning_prefix("cover_bl", "full_ruled", False, "medium")
    msg = "Sequence too short (5 tokens) to hold a valid topology"
    first = dict(
        panel="replay",
        id="p",
        style="full_ruled",
        grid=False,
        density="medium",
        attempt=1,
        tokens=prompt,
        errors=["parse_error:" + msg],
    )
    path = tmp_path / "x.jsonl"

    def replay(*rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return trial.read_trials(path, cases)

    assert len(replay(first, dict(first, attempt=2))) == 2
    with pytest.raises(ValueError, match="Missing"):
        replay(first, first)
    with pytest.raises(ValueError, match="verdict"):
        replay(dict(first, errors=[]))
    with pytest.raises(ValueError, match="mismatch"):
        replay(dict(first, density="sparse"))
    with pytest.raises(ValueError, match="Changed prompt"):
        replay(first, dict(first, grid=True))


def test_choice_cannot_peek_at_density_or_clerk():
    def good(i):
        return dict(attempt=i, errors=[], hard=[], soft=[])

    bad = good(1) | dict(match=False, clerk={"conserved": False})
    second = good(2) | dict(match=True, clerk={"conserved": True})
    assert trial.choose([second, bad]) == bad
    assert trial.choose([bad | dict(soft=["warn"]), second]) == second
    assert trial.choose([bad | dict(hard=["invalid"]), second | dict(errors=["x"])]) is None


def test_known_print_failure_retained_and_unknown_errors_propagate(monkeypatch):
    rows = [dict(panel="replay", id="p", attempt=i, errors=[], hard=[], soft=[]) for i in (1, 2)]
    monkeypatch.setattr(trial, "place", lambda gen, items: [(r, None) for r in items])

    def fail(key, bp):
        raise ValueError(msg)

    checker = SimpleNamespace(fill=fail)
    for msg in (
        "p_rider_1: occupied space beside rider heading",
        "Freight grid cannot fit readable columns by 6.48 pt",
        "p_p0: unprintable cargo headers ['x']",
    ):
        outcome = list(trial.evaluate(None, checker, [r.copy() for r in rows], 2))
        assert outcome[0][0]["clerk"] == {"error": msg}
    msg = "p_p0: unexpected problem"
    with pytest.raises(ValueError, match="unexpected"):
        list(trial.evaluate(None, checker, rows, 2))


def test_summary_keeps_failed_requests_and_uses_reference_scale():
    reference = (np.array([1.0, 0.0]), np.array([[0.2, 0], [0.5, 0]]), set())
    pair = [dict(errors=["failed"], attempt=i, panel="replay") for i in (1, 2)]
    stats = trial.summarize([pair], 2, reference)
    assert stats["requests"] == 1 and stats["physical"] == stats["conserved"] == stats["joint"] == 0
    assert stats["geometry_distance"] is None
    scale, real, _ = reference
    assert trial.geometry_distance(scale, real, real + np.array([1.0, 1.0])) == pytest.approx(1.4)


def test_summary_has_stable_density_and_grid_order():
    pairs = [
        [dict(panel=panel, density=density, grid=grid, errors=["failed"]) for _ in range(2)]
        for panel in trial._PANELS
        for density in ("sparse", "medium", "dense")
        for grid in (True, False)
    ]
    reference = (np.ones(1), np.zeros((2, 1)), set())
    for groups in trial.summary(pairs, reference).values():
        assert list(groups) == [
            "all",
            "density_dense",
            "density_medium",
            "density_sparse",
            "grid_False",
            "grid_True",
        ]
        assert groups["grid_True"][2]["requests"] == 3
