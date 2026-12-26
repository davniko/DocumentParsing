"""Synthetic evidence for unidentified later sheets. No corpus or live calls."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_r38_packet import _VALUE, _region
from test_r38_page_resolution import F, L, R, _line
from test_r38_verified_packet import _case as _packet

from scripts.r38_refine import later_sheet, page_resolution, page_scope
from scripts.r38_refine import packet as packet_reader
from scripts.r38_supervision.store import address, encode


def _case(monkeypatch, z, *, alarm=False, precise=False):
    (doc, proposals, pairs, native), _, _, read = _packet(monkeypatch)
    for p in proposals:
        p["diagnostics"] = dict(conflicting_native_ids=[])
        p.update(raster_only=False, transport="ocean", review_reasons=[])
        p["reader_evidence"]["transport"] = dict(observation="Cited mode", line_ids=[1])
        p["masks"]["controls"]["transport"] = "proposed"
    pairs[0]["parsed"].update(page_role="hybrid_rider", later_line_ids=[1, 3])
    pairs[1]["parsed"].update(page_role="hybrid_rider", relationship="continuation")
    doc["pages"][2]["controls"]["page_role"]["value"] = proposals[2]["page_role"] = "hybrid_rider"
    members = {
        address(v["native_ref"]): dict(
            v["split_binding"],
            annotation_eligible=True,
            annotation_lane="development",
            transfer_approved=False,
            limited_review_eligible=False,
            shipment_boundaries=[],
            annotation_holds=[],
        )
        for v in proposals
    }
    sheets = {
        k: {
            1: _line("BL: " + _VALUE, "bl_number", "mixed"),
            2: _line(a, "legal_col_1"),
            3: replace(_line(b, "cargo_canvas", "clerk"), box=(0, 21, 20, 42)),
            4: _line(f"PAGE {i} OF 3", "page_number", "clerk"),
        }
        for i, (k, a, b) in enumerate(
            ((F, "cover", "first"), (R, "rider", "adjacent"), (L, "conditions", "disclaimer")), 1
        )
    }
    for k, entries in sheets.items():
        q = proposals[k[1] - F[1]]
        if k == L:
            entries[3] = replace(entries[3], role="legal_col_2", kind="static")
            if alarm:
                entries[2] = replace(entries[2], role="cargo_canvas", kind="clerk")
                q["unresolved_record_line_ids"] = [2]
        else:
            q["cargo_logical_records"][0].update(
                line_ids=[3], record_type="goods_item" if precise else "clause"
            )
        q["regions"] = q["regions"][:1]
        for i in [2, 3, 4]:
            t = entries[i]
            r = _region(str(i), t.role)
            r[t.kind + "_line_ids"] = [i]
            r["ownership_confidence_mask"][str(i)] = "proposed"
            q["regions"].append(r)
        for r in q["regions"]:
            r["box_norm_canonical"] = [0, 0, 1, 1]
        native[k]["ocr_lines"] = [dict(native_idx=0, text="")] + [
            dict(native_idx=j, text=w.text) for j, w in entries.items()
        ]
    links, _ = read()
    link = links[z]
    packet = packet_reader.analyze(doc, proposals, pairs, native_pages=native)
    p = proposals[z[1] - F[1]]
    monkeypatch.setattr(page_resolution, "_native", lambda s, k: sheets[k])
    s = SimpleNamespace(
        proposals=dict(zip([F, R, L], proposals, strict=True)),
        members=members,
        plan=SimpleNamespace(guard=members.__getitem__),
    )
    inputs = SimpleNamespace(s=s, packets={p["pdf_id"]: packet})
    index = page_resolution._Index(inputs, {})
    meta = dict(
        sha256=z[0],
        page_index=z[1],
        logical_index=p["page_index"],
        annotation_lane="development",
        pdf_id=p["pdf_id"],
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
    )
    m = dict(
        **meta,
        semantic=dict(
            page_role=dict(first=p["page_role"], second=None, status="candidate"),
            refs=dict(native_record_sha256=p["native_ref"]["record_sha256"]),
            regions=[],
            records=[],
        ),
        variation=dict(evidence=[]),
        typography=dict(lines=[]),
    )
    spans = [
        dict(
            native_idx=i,
            start=0,
            end=len(sheets[z][i].text),
            kind="unresolved",
            reasons=["no_fine_class"],
            layout_supported=False,
        )
        for i in [2, 3]
    ]
    spans.append(
        dict(
            native_idx=1,
            kind="entry",
            start=4,
            end=4 + len(_VALUE),
            layout_supported=True,
            reasons=[],
        )
    )
    o = dict(
        **meta,
        reuse_approved=False,
        screen=dict(**meta, blocks=["page_role_evidence", "unresolved_type_cap"]),
        font=meta,
        scope=page_scope.analyze(p, packet, link),
        packet=link,
        local=dict(owners=dict(spans=spans)),
    )
    return inputs, index, m, o, sheets, packet


@pytest.mark.parametrize("key", [L, R])
def test_qualified_sheet_preserves_original_conflict_without_choosing_reader(monkeypatch, key):
    x, index, m, o, _, packet = _case(monkeypatch, key)
    before = deepcopy((x.s.proposals, m, o, packet))
    assert page_resolution.resolve(x, key, m, o, index=index) is None
    result = later_sheet.resolve(x, key, m, o, index=index)
    assert result["function"] == "later_sheet" and result["resolved_role"] is None
    assert result["remove_blocks"] == o["scope"]["blocks"] + ["page_scope_unresolved"]
    assert set(result["evidence"]["distinct_lines"]) == {2, 3}
    assert result["evidence"]["paired_entry"] == (3 if key == R else None)
    if key == L:
        assert result["evidence"]["packet_reasons"] == ["terms", "packet_conflict"]
        assert result["evidence"]["ordinals"] == [4, 4, 4]
    assert before == (x.s.proposals, m, o, packet)
    assert _VALUE.encode() not in encode(result) and b"adjacent" not in encode(result)
    assert not any(
        result[k]
        for k in (
            "loss_mask",
            "training_approved",
            "reuse_approved",
            "identity_certified",
            "transfer_approved",
        )
    )


def test_stronger_rider_proof_and_terms_alarm_stay_separate(monkeypatch):
    x, index, m, o, _, _ = _case(monkeypatch, R, precise=True)
    assert page_resolution.resolve(x, R, m, o, index=index)["function"] == "continuation"
    assert later_sheet.resolve(x, R, m, o, index=index) is None
    x, index, m, o, _, _ = _case(monkeypatch, L, alarm=True)
    assert "entered_cargo_on_terms" in o["scope"]["blocks"]
    assert later_sheet.resolve(x, L, m, o, index=index) is None


@pytest.mark.parametrize(
    "fault",
    [
        "cover",
        "earlier_cover",
        "unread",
        "incomplete",
        "identity",
        "middle",
        "ordinal",
        "same_text",
        "competing",
        "earlier_copy",
        "reference",
        "another_path",
        "repeated",
        "mixed_mode",
        "ordinal_pdf",
        "reference_pdf",
        "entered_disagreement",
    ],
)
def test_ordinal_and_header_match_never_clear_a_material_conflict(monkeypatch, fault):
    x, index, m, o, sheets, packet = _case(monkeypatch, L)
    if fault == "cover":
        m["semantic"]["page_role"]["second"] = "cover_bl"
    elif fault == "earlier_cover":
        x.s.proposals[R]["page_role"] = "cover_bl"
    elif fault == "unread":
        x.s.proposals[R]["reader_errors"].append("failed")
    elif fault == "incomplete":
        o["packet"]["earlier_body_observed"] = False
    elif fault == "identity":
        packet["pages"][1]["same_shipment"] = None
    elif fault == "middle":
        packet["pages"][1]["reference"]["later"]["entered"] = False
    elif fault == "ordinal":
        sheets[R][4] = replace(sheets[R][4], text="PAGE 3 OF 3")
    elif fault == "same_text":
        sheets[R][3] = replace(sheets[R][3], text="Dis-claimer")
    elif fault == "competing":
        packet["restrictions"] = o["packet"]["limits"] = ["competing_bill_values"]
    elif fault == "earlier_copy":
        packet["pages"][1]["reasons"].append("possible_copy")
    elif fault == "reference":
        packet["pages"][2]["reference"]["later"]["full_entry"] = False
    elif fault == "another_path":
        o["packet"]["bill"]["reasons"].insert(0, "different_bill_citation")
        o["scope"] = page_scope.analyze(x.s.proposals[L], packet, o["packet"])
    elif fault == "repeated":
        packet["pages"][1]["artwork"] = "repeat"
    elif fault == "ordinal_pdf":
        m["typography"]["lines"].append(dict(native_idx=4, pdf_status="text_disagrees"))
    elif fault == "reference_pdf":
        m["typography"]["lines"].append(dict(native_idx=1, pdf_status="text_disagrees"))
    elif fault == "entered_disagreement":
        o["local"]["owners"]["spans"][-1]["reasons"] = ["entered_stationery_disagreement"]
    else:
        x.s.proposals[F]["transport"] = "road"
    assert later_sheet.resolve(x, L, m, o, index=index) is None


@pytest.mark.parametrize(
    "fault",
    [
        "overlap",
        "duplicate",
        "changed",
        "uncited",
        "print",
        "disagreement",
        "disputed",
        "span",
        "number",
        "opposed",
        "class",
        "single",
        "prior",
    ],
)
def test_two_distinct_lines_and_uncontested_citation_required(monkeypatch, fault):
    x, index, m, o, sheets, packet = _case(monkeypatch, R)
    w = sheets[R]
    items = o["local"]["owners"]["spans"]
    if fault == "overlap":
        w[2] = replace(w[2], box=(0, 15, 20, 22))
    elif fault == "duplicate":
        w[2] = replace(w[2], text=w[3].text)
        items[0]["end"] = len(w[2].text)
    elif fault == "changed":
        packet["pages"][1]["changed_entry_line_ids"] = [2]
    elif fault == "uncited":
        packet["pages"][1]["later_line_ids"] = [1]
    elif fault == "print":
        m["variation"]["evidence"] = [dict(native_idx=3, peer_group_counts={"repeated_print": 3})]
    elif fault == "disagreement":
        m["typography"]["lines"].append(dict(native_idx=3, pdf_status="text_disagrees"))
    elif fault == "disputed":
        items[0]["reasons"] = ["ownership_disputed"]
    elif fault == "span":
        items[0]["start"] = 1
    elif fault == "number":
        w[2] = replace(w[2], text="12345")
    elif fault == "opposed":
        m["semantic"]["page_role"]["second"] = "legal_terms"
    elif fault == "class":
        m["semantic"]["records"].append(
            dict(first=None, second={"record_type": "clause"}, spans=[{"native_idx": 3}])
        )
    elif fault == "single":
        del w[2]
    else:
        sheets[F][2] = replace(sheets[F][2], text="ride-r")
    assert later_sheet.resolve(x, R, m, o, index=index) is None


@pytest.mark.parametrize("fault", ["approval", "scope", "index", "held", "reference"])
def test_restricted_and_stale_sources_are_errors(monkeypatch, fault):
    x, index, m, o, sheets, _ = _case(monkeypatch, L)
    if fault == "approval":
        o["training_approved"] = True
    elif fault == "scope":
        o["scope"]["blocks"] = []
    elif fault == "index":
        index = page_resolution._Index(object(), {})
    elif fault == "held":
        x.s.members[R]["annotation_holds"].append("held")
    else:
        sheets[R][1] = replace(sheets[R][1], text="BL: REFERENCE-Y")
    with pytest.raises(ValueError):
        later_sheet.resolve(x, L, m, o, index=index)
