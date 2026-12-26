"""Synthetic, independent role and falsification controls. No private inputs."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_r38_verified_style import _case

from scripts.r38_refine import anchor_roles as ar
from scripts.r38_supervision import controls, frames
from scripts.r38_supervision.store import PARENT, address, encode, sha

_NAME = "EXAMPLE HEADING VALUE"


def _sample(
    monkeypatch,
    *,
    heading="Shipper:",
    text=_NAME,
    extras=(),
    fields=None,
    role="shipper",
    second=None,
):
    row, p, page = _case()
    k = address(row)
    lines = []
    sem = row["semantic"]
    q = dict(region_id="R01", first=dict(semantic_role=role), second=second)
    sem.update(regions=[q], spans=[])
    owners = dict(
        training_approved=False, reuse_approved=False, spans=[], captions=[dict(region_id="R01")]
    )
    region = p["regions"][0]
    region.update(
        box_norm_canonical=[0, 0, 1, 1], semantic_role=role, static_line_ids=[0], clerk_line_ids=[]
    )
    for i, raw in enumerate([heading, text, *extras]):
        top = 20 * i
        line = dict(
            text=raw,
            conf=1.0,
            detection_index=i,
            native_idx=i,
            box_raw=[8, top, 91, top + 12],
            polygon_raw=[[8, top], [91, top], [91, top + 12], [8, top + 12]],
        )
        lines.append(line)
        if i:
            region["clerk_line_ids"].append(i)
        region["ownership_confidence_mask"][str(i)] = "proposed"
        kind = "entry" if i else "fixed"
        loc = dict(native_idx=i, start=0, end=len(raw))
        sem["spans"].append(
            dict(**loc, first=dict(kind=kind, region_id="R01", mask="proposed"), second=None)
        )
        owners["spans"].append(
            dict(
                **loc,
                semantic_index=i,
                focus_index=None,
                region_id="R01",
                kind="unresolved",
                layout_supported=False,
                reasons=["no_fine_class"],
            )
        )
    err, corners, boxes = frames.projection(page, lines)
    for line, quad, box in zip(lines, corners.tolist(), boxes.tolist(), strict=True):
        line.update(box_deskewed=box, raw_box_corners_deskewed=quad)
    page.update(ocr_lines=lines, inverse_error_px=err)
    p["inverse_error_px"] = err
    p["native_ref"]["record_sha256"] = controls._raw_hash(page)
    p["attempts"] = [
        dict(
            binding=dict(selection=PARENT, sha256=k[0], page_index=k[1], raster=p["raster_sha256"]),
            status="answered",
            training_approved=False,
            call_id=1,
        )
    ]
    p["split_binding"]["owner"] = list(k)
    p.pop("proposal_sha256")
    digest = p["proposal_sha256"] = sha(encode(p))
    for r in (row, row["ink"], row["style"]["refs"], sem["refs"]):
        r["proposal_sha256"] = digest
    for r in (row["style"]["refs"], sem["refs"]):
        r.update(
            native_record_sha256=p["native_ref"]["record_sha256"],
            review_sha256="check" if second else None,
            proof_spans=[],
        )
    row.update(
        allocation=dict(allocation_px={}, training_approved=False, proposal_sha256=digest),
        targeted=None,
    )
    db = SimpleNamespace(selected={k: dict(group_id="group")}, pages={k: p["native_ref"]})
    a = dict(
        **p["split_binding"],
        annotation_eligible=True,
        shipment_boundaries=[],
        annotation_holds=[],
        transfer_approved=False,
    )
    plan = SimpleNamespace(
        authority={k: a},
        pages={k},
        guard=lambda k: None,
        corpus=SimpleNamespace(db=db, groups={k: p["split_binding"]}),
    )

    def load(faces):
        assert faces == {k: "group"}
        return {k: ("r34v2_silver", {"shipper": _NAME} if fields is None else fields)}

    monkeypatch.setattr(ar, "_load", load)
    return plan, (row, p, page, owners)


def _read(plan, args):
    return ar.Index(plan, {address(args[0]): args[1]}).analyze(*args)


@pytest.mark.parametrize(
    "role,caption",
    [
        ("shipper", "Shipper"),
        ("consignee", "CONSIGNEE"),
        ("notify", "Notify Party:"),
        ("delivery_agent", "Delivery agent"),
        ("bl_number", "B/L NO."),
        ("port_loading", "Port of loading"),
        ("voyage_only", "Voy. No."),
    ],
)
def test_role_only_requires_positive_literal_title_and_verbatim_typed_value(
    monkeypatch, role, caption
):
    plan, args = _sample(monkeypatch, role=role, heading=caption, fields={role: _NAME})
    pristine = deepcopy(args)
    out = _read(plan, args)
    assert args == pristine and out == _read(plan, args)
    (region,) = out["regions"]
    assert region["supported_role"] == role and region["candidate"]
    assert region["proof"]["native_idx"] == 1 and region["proof"]["caption_idx"] == 0
    assert _NAME not in encode(out).decode()
    assert not out["training_approved"] and not out["reuse_approved"]
    assert ar in ar.modules()


@pytest.mark.parametrize(
    "case",
    [
        dict(heading="Shipper or consignee"),
        dict(heading="Booking reference"),
        dict(text=_NAME.lower()),
        dict(text="Company " + _NAME),
        dict(extras=("SHIPPER",)),
        dict(extras=("Contact: example heading-value",)),
        dict(extras=("Contact: EXAMPLE", "HEADING-VALUE")),
        dict(role="consignee"),
        dict(role="other_ref_box"),
        dict(fields={}),
        dict(second=dict(semantic_role="consignee", instance="primary")),
        dict(second=dict(semantic_role="shipper", instance="repeat")),
        dict(second=dict(semantic_role="shipper", instance="compound")),
    ],
)
def test_crossed_repeated_masked_or_missing_values_never_supply_roles(monkeypatch, case):
    plan, args = _sample(monkeypatch, **case)
    (r,) = _read(plan, args)["regions"]
    assert not r["supported_role"] and r["reasons"]


@pytest.mark.parametrize(
    "cause", ["wall", "incoming", "ownership", "review", "crop", "mask", "other_crop"]
)
def test_rechecks_and_native_containment_can_only_veto(monkeypatch, cause):
    plan, args = _sample(monkeypatch)
    m, _, _, owners = args
    if cause == "wall":
        m["allocation"]["allocation_px"]["R01"] = [12, 0, 100, 200]
    elif cause == "incoming":
        owners["captions"][0]["incoming_disputes"] = [1]
    elif cause == "ownership":
        owners["spans"][1]["reasons"] = ["disputed_cell"]
    elif cause == "review":
        for r in (m["style"]["refs"], m["semantic"]["refs"]):
            r["review_sha256"] = "failed"
    elif cause == "crop":
        m["targeted"] = dict(
            regions=[dict(region_id="R01", semantic_role=dict(status="disputed"), focus=None)]
        )
    elif cause == "mask":
        m["semantic"]["spans"][0]["first"]["mask"] = "unresolved"
    elif cause == "other_crop":
        m["targeted"] = dict(regions=[dict(region_id="R02", focus=dict(semantic_role="shipper"))])
    (r,) = _read(plan, args)["regions"]
    assert not r["supported_role"] and r["reasons"]


def test_repeated_party_names_references_and_addresses_do_not_establish_a_cell():
    target = dict(
        parties=dict(
            shipper=dict(name=_NAME),
            consignee=dict(addressLine="c/o example heading-value"),
            notifyParties=[dict(sameAs="CN", name="ALIAS")],
        ),
        billOfLadingNumber="BL-A",
        bookingNumber="BL-A",
    )
    assert not ar._fields(target, True)
    assert not ar._fields(dict(billOfLadingNumber="BL-A"), False)
    assert ar._fields(dict(billOfLadingNumber="BL-A"), True) == {"bl_number": "BL-A"}
    assert not ar._fields(
        dict(parties=dict(notifyParties=[dict(name="ALPHA"), dict(name="BETA")])), True
    )
    assert ar._position([2, 4, 8, 7], dict(one=[0, 0, 9, 10], two=[6, 0, 10, 10])) is None


@pytest.mark.parametrize("change", ["hash", "unpaid", "auth", "source", "raw", "owners", "crop"])
def test_permission_binding_and_digest_errors_fail_closed(monkeypatch, change):
    plan, args = _sample(monkeypatch)
    m, p, page, owners = args
    if change == "hash":
        p["proposal_sha256"] = "tamper"
    elif change == "unpaid":
        p["attempts"] = []
    elif change == "auth":
        plan.authority[address(m)]["shipment_boundaries"] = ["control"]
    elif change == "source":
        p["split"] = "val"
    elif change == "raw":
        page["ocr_lines"][1]["text"] = "wrong"
    elif change == "owners":
        owners["spans"].pop()
    else:
        page["ocr_lines"][1]["box_deskewed"][0] = 0
    with pytest.raises(ValueError):
        _read(plan, args)


def test_source_selection_and_bill_path_ambiguity(monkeypatch):
    source = dict(
        sha256="file",
        split="train",
        group_id="g",
        version="r34_anonymized",
        training_approved=False,
        loss_mask=False,
        starts=[7],
    )
    index = dict(
        source,
        kind="bill",
        status="proposal",
        reasons=[],
        path="billOfLadingNumber",
        proposed_start=7,
        corroborated_control=True,
    )
    meta = dict(use="review_after_blind_read_only", files={})
    monkeypatch.setattr(ar.store, "manifest", lambda *a: meta)
    monkeypatch.setattr(ar.controls, "HISTORY_PIN", sha(encode(meta)))
    monkeypatch.setattr(
        ar.store, "table", lambda _d, n, _p: [source] if n == "sources.jsonl" else [index]
    )

    def targets(sources):
        for key in sources:
            yield key, dict(billOfLadingNumber="ABC", parties=dict(shipper=dict(name=_NAME)))

    monkeypatch.setattr(ar.verified_packet_history, "_targets", targets)
    k = "file", 7
    version, fields = ar._load({k: "g"})[k]
    assert version == "r27" and fields == dict(bl_number="ABC", shipper=_NAME)
    index["reasons"] = ["duplicate_target_value"]
    assert ar._load({k: "g"})[k][1] == dict(shipper=_NAME)
    source["starts"] = [7, 8]
    assert ar._load({k: "g"}) == {}
    source.update(starts=[7], split="val")
    with pytest.raises(ValueError, match="Detached historical cover"):
        ar._load({k: "g"})
    assert not ar._load({})


def test_absent_history_and_failed_read_do_not_create_supervision(monkeypatch):
    plan, args = _sample(monkeypatch)
    m, p, page, owners = args
    monkeypatch.setattr(ar, "_load", lambda faces: {})
    (cell,) = _read(plan, args)["regions"]
    assert cell["supported_role"] is None and not cell["candidate"]
    p.update(stage_status="reader_failed", reader_errors=["parse"], regions=None)
    p.pop("proposal_sha256")
    m.update(stage_status="reader_failed", semantic=None, typography=None, style=None, ink=None)
    m["proposal_sha256"] = p["proposal_sha256"] = sha(encode(p))
    owners.update(spans=None, captions=None)
    assert _read(plan, (m, p, page, owners))["regions"] is None
