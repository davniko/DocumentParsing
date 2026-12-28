"""Integrity, evidence and abstention for the Stage C training view."""

import hashlib
import json

import pytest

from scripts import compile_flow_v8_stage_c as stage


def _pair(role="continuation_rider"):
    return {
        "page_role": role,
        "relationship": "continuation",
        "same_shipment": True,
        "first_line_ids": [2],
        "later_line_ids": [2],
        "repeated_reference": {
            "text": "XYZ1234",
            "first_span": [4, 11],
            "later_span": [4, 11],
            "first_id": 2,
            "later_id": 2,
        },
    }


def _field(name):
    return {
        "v2_role_granted": False,
        "semantic_role": None,
        "reader_explicit_role_conflict": False,
        "reader_adverse_instance": False,
        "proposal_role": name,
    }


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["shipper", "notify", "consignee", "cargo_canvas"], "retained_parties"),
        (["port_loading", "port_discharge", "vessel_only", "cargo_canvas"], "retained_route"),
        (["carrier_header_info", "container_schedule_band"], "reduced_body"),
        (["shipper", "notify", "consignee", "page_number"], "no_supported_body"),
    ],
)
def test_shape_follows_observed_roles(names, expected):
    leaves = [_field(name) for name in names]
    assert stage._shape({"leaves": leaves}) == expected
    leaves[-1]["reader_adverse_instance"] = True
    assert stage._shape({"leaves": leaves}) == "no_supported_body"
    leaves[-1].update(v2_role_granted=True, semantic_role="cargo_canvas")
    assert stage._shape({"leaves": leaves}) != "no_supported_body"


@pytest.mark.parametrize(
    ("change", "cell", "visual", "shape", "why"),
    [
        ({"page_role": "legal_terms"}, None, (None, None), "reduced_body", "no_paired_rider"),
        ({"relationship": "repeat"}, None, (None, None), "reduced_body", "no_shared_continuation"),
        ({"same_shipment": False}, None, (None, None), "reduced_body", "no_shared_continuation"),
        ({"repeated_reference": None}, None, (None, None), "reduced_body", "no_exact_reference"),
        ({}, "cover_bl", (None, None), "reduced_body", "cell_disagrees"),
        ({}, None, ("cover_bl", "primary"), "reduced_body", "visual_disagrees"),
        ({}, None, (None, None), "no_supported_body", "structural_disagreement"),
        ({}, None, (None, None), "retained_route", "structural_disagreement"),
        (
            {"page_role": "hybrid_rider"},
            None,
            (None, None),
            "reduced_body",
            "structural_disagreement",
        ),
    ],
)
def test_inadequate_evidence_does_not_assign_a_rider(change, cell, visual, shape, why):
    assert stage._resolution("cover_bl", _pair() | change, cell, visual, shape) == (None, why)


def test_later_cover_fix_and_higher_bar_for_subtype_reversal():
    for role, shape, previous in [
        ("continuation_rider", "reduced_body", "hybrid_rider"),
        ("hybrid_rider", "retained_parties", "continuation_rider"),
    ]:
        pair = _pair(role)
        assert stage._resolution("cover_bl", pair, None, (None, None), shape)[0] == role
        assert stage._resolution(previous, pair, role, (None, None), shape)[0] is None
        visual = (role, stage.RIDER_FUNCTIONS[role])
        assert stage._resolution(previous, pair, None, visual, shape)[0] is None
        assert stage._resolution(previous, pair, role, visual, shape)[0] == role


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _write(path, rows):
    data = b"".join(stage.to_json(row) + b"\n" for row in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return _digest(data)


@pytest.fixture()
def cohort(monkeypatch, tmp_path):
    source, root, destination = (tmp_path / k for k in ("B", "inputs", "C"))
    native = root / "native"
    native.mkdir(parents=True)
    evidence = {k: [] for k in stage.EVIDENCE}
    files = {}
    for split, n in [("train", 4), ("val", 1)]:
        records = []
        for i in range(n):
            staged = "R" if i else "F"
            raster = f"{split}_{i}"
            common = {
                "sha256": split,
                "page_index": i,
                "role": staged,
                "split_group_id": split,
                "isolation_group_id": split,
                "proposal_sha256": f"proposal-{raster}",
            }
            ref = {"sha256": split, "page_index": i, "logical_index": i, "pdf_id": split}
            evidence[stage.INDEX].append(common | ref)
            data = stage.to_json(
                {
                    "source_sha256": split,
                    "source_page_index": i,
                    "page_index": i,
                    "pdf_id": split,
                    "raster_sha256": raster,
                    "ocr_lines": [{"native_idx": 2, "text": "REF XYZ1234"}],
                }
            )
            (native / raster).write_bytes(data)
            evidence[stage.PAGES].append(
                {
                    **common,
                    "native_ref": ref
                    | {
                        "file": raster,
                        "raster_sha256": raster,
                        "record_sha256": _digest(data),
                        "offset": 0,
                        "length": len(data),
                    },
                }
            )
            if i:
                evidence[stage.PAIRS].append(
                    {
                        "binding": {
                            "sha256": split,
                            "page_index": i,
                            "raster": raster,
                            "first_page": [split, 0, f"{split}_0"],
                        },
                        "status": "answered",
                        "errors": [],
                        "parsed": _pair(),
                    }
                )
            records.append(
                {
                    "page_key": stage._key(split, i),
                    "logical_index": i,
                    "assigned_split": split,
                    "staged_role": staged,
                    "isolation_group_id": split,
                    "split_group_id": split,
                    "page_role_proposal": "cover_bl",
                    "page_role_v2": "hybrid_rider" if i == 3 else None,
                    "leaves": [_field("cargo_canvas" if i != 2 else "page_number")],
                    "overlays": [],
                    "cluster_sampling_weight": 0.5,
                    "visual_cluster_id": 7,
                }
            )
        filename = f"{split}_pages.jsonl"
        files[filename] = {"rows": n, "sha256": _write(source / filename, records)}
    manifest = stage.to_json(
        {
            "protocol": "test",
            "files": files,
            "v2_summary_sha256": "test",
            "compiled_counts": {"covers_train": 1, "covers_val": 1},
            "visual_clusters": {"n_train_clusters": 1},
        }
    )
    (source / "manifest.json").write_bytes(manifest)
    monkeypatch.setattr(stage, "B_MANIFEST", _digest(manifest))
    monkeypatch.setattr(stage, "EVIDENCE", {k: _write(root / k, v) for k, v in evidence.items()})
    return source, root, destination


def test_reproducible_projection_preserves_every_unaffected_field(cohort):
    source, root, destination = cohort
    initial = {p.name: p.read_bytes() for p in source.iterdir()}
    m = stage.compile_stage_c(*cohort)
    assert m["role_audit"]["dispositions"]["train"] == {"repair": 1, "quarantine": 1, "retain": 2}
    assert (destination / "val_pages.jsonl").read_bytes() == initial["val_pages.jsonl"]
    before = [json.loads(line) for line in initial["train_pages.jsonl"].splitlines()]
    after = [
        json.loads(line) for line in (destination / "train_pages.jsonl").read_bytes().splitlines()
    ]
    assert after == [before[0], before[1] | {"page_role_proposal": "continuation_rider"}, before[3]]
    assert (destination / "page_roles.jsonl").read_bytes().find(b"XYZ1234") == -1
    assert {p.name: p.read_bytes() for p in source.iterdir()} == initial
    repeat = destination.with_name("repeated")
    assert stage.compile_stage_c(source, root, repeat) == m
    for target in destination.iterdir():
        assert target.read_bytes() == (repeat / target.name).read_bytes()
    with pytest.raises(FileExistsError):
        stage.compile_stage_c(*cohort)


@pytest.mark.parametrize("damage", ["parent", "evidence", "body", "native"])
def test_damage_refuses_publication(cohort, damage):
    source, root, destination = cohort
    path = {
        "parent": source / "manifest.json",
        "evidence": root / stage.INDEX,
        "body": source / "val_pages.jsonl",
        "native": root / "native/train_1",
    }[damage]
    text = path.read_bytes()
    path.write_bytes(text.replace(b"XYZ1234", b"XYZ1235") if damage == "native" else b" " + text)
    with pytest.raises(ValueError):
        stage.compile_stage_c(*cohort)
    assert not destination.exists()


def test_pair_cannot_borrow_a_different_shipment_or_reference(cohort):
    _, root, _ = cohort
    pages = stage._index(root, stage.PAGES)
    pairs = stage._index(root, stage.PAIRS)
    k = stage._key("train", 1)
    first = stage._bind_pair(pages, pages[k], pairs[k])
    with pytest.raises(ValueError, match="pair"):
        stage._bind_pair(pages, pages[k] | {"split_group_id": "foreign"}, pairs[k])
    for text in ("XYZ123", "OTHER"):
        pair = _pair()
        pair["repeated_reference"]["text"] = text
        with pytest.raises(ValueError, match="reference"):
            stage._verify_reference(root, first, pages[k], pair)
