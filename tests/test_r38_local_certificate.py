"""Independent certificate checks for the local V7 fields and their provenance."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_r38_certificate import sample
from test_r38_corroboration import local
from test_r38_layout_targets import evidence, put
from test_r38_screen import case as case

from scripts.r38_refine import certify, layout_targets, local_certificate, masks, screen
from scripts.r38_supervision.store import address, encode, sha


def _measurement(offset):
    return dict(file="measurements/0000.jsonl", offset=offset, length=9, sha256="h")


@pytest.mark.parametrize(
    "bad", [None, _measurement(1), _measurement(False), dict(_measurement(0), sha256="other")]
)
def test_measurement_not_self_authenticated(bad):
    pages = {0: dict(measurement=_measurement(0)), 1: dict(measurement=None)}
    manifest = deepcopy(pages)
    certify._measurements(manifest, pages)
    manifest[0]["measurement"] = bad
    with pytest.raises(ValueError):
        certify._measurements(manifest, pages)
    with pytest.raises(ValueError):
        certify._measurements({0: pages[0]}, pages)


def _screen(case, obs, row):
    obs["screen"] = screen.screen(*case)
    row["stage2_screen"] = obs["screen"]["blocks"]
    row["warnings"] = obs["screen"]["warnings"].copy()


@pytest.fixture
def page(case):
    p, member, m, packet = case
    p["split"] = member["split"] = "expansion"
    p.update(aspect_ratio=0.625, doc_type=None, carrier_tier=None, has_freight_table=None)
    row, y = sample()
    _, _, o, old, _, _ = local()
    row.update(old)
    for k in ("sha256", "page_index", "split", "pdf_id", "split_group_id", "isolation_group_id"):
        row[k] = member[k]
    row.update(header_alarm=None, observation=dict(file="o"), measurement=_measurement(0))
    y.update({k: row[k] for k in certify._ID})
    d = y["targets"]
    put(d["conditioning"], has_freight_table=None)
    put(
        d["page"],
        aspect_ratio=0.625,
        margin_left=0.0,
        margin_bottom=0.25,
        default_border_weight="thin",
    )
    o.update(
        p["native_ref"],
        annotation_lane="development",
        proposal_sha256="q",
        scope=dict(page_role="cover_bl", warnings=[], blocks=[]),
        font=dict(base_font_family=None, family_mask=False),
        physical_replay=None,
        recovery=None,
    )
    local_obs = o["local"]
    local_obs["controls"]["controls"]["aspect_ratio"] = 0.625
    local_obs["controls"].update(blocks=[])
    for field in ("rules", "more", "opens", "ends", "paths"):
        local_obs[field] = dict(regions=[], review_reasons=[])
    local_obs["chrome"]["regions"] = []
    local_obs.update(owners=dict(captions=[]), fill=dict(regions=[]), zeros=dict(regions=[]))
    m["semantic"]["spans"] = []
    row["role_anchor"] = dict(
        proposal_sha256="q", version=None, regions=[], training_approved=False, reuse_approved=False
    )
    d["region_order"] = []
    for i, (r, item) in enumerate(zip(p["regions"], m["semantic"]["regions"], strict=True)):
        rid = r["id"] = item["region_id"] = f"R{i + 1:02d}"
        d["region_order"].append(rid)
        item["fields"] = dict.fromkeys(
            ("semantic_role", "region_kind", "orientation"), "matched_proposal"
        )
        row["role_anchor"]["regions"].append(
            dict(id=rid, candidate=False, supported_role=None, proof=None)
        )
        local_obs["chrome"]["regions"].append(
            dict(id=rid, static_chrome_kind=None, caption_placement=None)
        )
        local_obs["fill"]["regions"].append(dict(id=rid, mask=True, fill_style="none"))
        local_obs["zeros"]["regions"].append(dict(region_id=rid, source=None, masks={}))
        local_obs["owners"]["captions"].append(
            dict(
                region_id=rid,
                orientation="horizontal",
                n_static_lines_bucket="1",
                caption_h_norm=0.01,
                masks=dict(orientation=True, n_static_lines_bucket=True, caption_h_norm=True),
            )
        )
        for field in ("rules", "more", "opens", "ends", "paths"):
            edges = {s: evidence() for s in masks.SIDES}
            if field == "rules":
                edges.update(
                    left=evidence(0, "thin"),
                    bottom=evidence((i + 1) / 4, "thin"),
                    right=evidence(0.5, "thin") if i else evidence(),
                )
            local_obs[field]["regions"].append(dict(id=rid, edges=edges))
        put(
            d["regions"][i],
            **item["first"],
            fill_style="none",
            orientation="horizontal",
            n_static_lines_bucket="1",
            caption_h_norm=0.01,
            x1=0,
            border_left="thin",
            y2=(i + 1) / 4,
            border_bottom="thin",
        )
        if i:
            put(d["regions"][i], x2=0.5, border_right="thin")
    _screen(case, o, row)
    row["joint_gaps"] = layout_targets.gaps(d)
    source = SimpleNamespace(
        members={address(row): member}, ev=SimpleNamespace(corpus=SimpleNamespace()), attributes={}
    )
    inputs = SimpleNamespace(s=source, packets={p["pdf_id"]: packet})
    return inputs, None, p, m, o, row, y, True


def test_baseline_and_disputed_placement(page):
    before = deepcopy(page)
    certify._validate(*page)
    assert page == before
    m, row = page[3], page[5]
    m["semantic"]["spans"].append(dict(placement_status="disputed"))
    with pytest.raises(ValueError, match="gaps"):
        certify._validate(*page)
    row["joint_gaps"] = sorted([*row["joint_gaps"], "disputed_placement"])
    certify._validate(*page)
    row["joint_gaps"].append("invented")
    with pytest.raises(ValueError, match="gaps"):
        certify._validate(*page)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: put(d["regions"][0], x2=0.5),
        lambda d: put(d["regions"][0], border_bottom="none"),
        lambda d: put(d["regions"][0], border_left=None),
        lambda d: put(d["regions"][1], x2=None, border_right=None),
        lambda d: put(d["regions"][0], semantic_role="signature"),
        lambda d: put(d["regions"][0], region_kind="party_box"),
        lambda d: put(d["regions"][1], semantic_role=None),
        lambda d: put(d["regions"][2], orientation="rotated_ccw_90"),
        lambda d: put(d["regions"][1], fill_style="light_tint"),
        lambda d: put(d["regions"][1], caption_h_norm=0.03),
        lambda d: put(d["regions"][1], n_static_lines_bucket="6_15"),
        lambda d: put(d["page"], base_font_family="Helvetica"),
        lambda d: put(d["page"], default_border_weight="medium"),
        lambda d: put(d["page"], margin_left=None),
    ],
)
def test_type_correct_but_unsupported_value_or_mask(page, mutation):
    _, _, _, _, _, row, y, _ = page
    d = y["targets"]
    mutation(d)
    # A bad export could also have counted its own forged fields correctly.
    row["joint_gaps"] = layout_targets.gaps(d)
    certify.validate_record(row, y, True)
    with pytest.raises(ValueError):
        certify._validate(*page)


@pytest.mark.parametrize(
    "failure",
    [
        "lost_angle",
        "changed_screen",
        "compound",
        "column_overflow",
        "rule_alarm",
        "history",
        "failed_focus",
        "scope",
        "warning",
    ],
)
def test_cannot_drop_a_block_from_the_export(page, case, failure):
    _, _, p, m, o, row, y, _ = page
    if failure in ("lost_angle", "changed_screen"):
        p["signal_disagree_deg"] = 0.501
    elif failure == "compound":
        m["semantic"]["regions"][0]["second"]["instance"] = "compound"
    elif failure == "column_overflow":
        p["regions"][0]["table_column_headers"] = [[i] for i in range(8)]
    elif failure == "rule_alarm":
        row["header_alarm"] = dict(verified=True)
    elif failure == "history":
        o["physical_replay"] = dict(proposal_sha256="q", target_conflict=True)
    elif failure == "failed_focus":
        o["recovery"] = dict(focus=dict(failed=True))
    elif failure == "scope":
        o["scope"]["blocks"].append("possible_copy")
    if failure != "changed_screen":
        _screen(case, o, row)
    if failure == "warning":
        row["warnings"] = []
    assert not row["blocks"]
    certify.validate_record(row, y, True)
    with pytest.raises(ValueError):
        certify._validate(*page)


def test_confirmed_cargo_alarm_clears_only_its_own_issue(page, case, monkeypatch):
    ctx, _, p, _, o, row, y, _ = page
    p.update(
        cargo_columns=None,
        primitive_sha256="v",
        pixel_audit=dict(internal_header_rules={"cargo": [2]}),
    )
    o["local"]["columns"]["tables"]["cargo"]["reasons"] = ["internal_header_rules"]
    proof = dict(
        **p["native_ref"],
        proposal_sha256="q",
        primitive_sha256="v",
        training_approved=False,
        reuse_approved=False,
        verified=True,
        reasons=[],
        proof=dict(original_alarms=[2], without_wall=[]),
    )
    row["header_alarm"] = proof
    ctx.s.ev.corpus.page = lambda _: {}
    monkeypatch.setattr(certify.dataset.internal_rules, "analyze", lambda *a, **kw: proof)
    _screen(case, o, row)
    row["warnings"].append("verified_header_flank_track_withheld")
    certify._validate(*page)
    p["signal_disagree_deg"] = 1
    _screen(case, o, row)
    row["warnings"].append("verified_header_flank_track_withheld")
    with pytest.raises(ValueError):
        certify._validate(*page)
    p["signal_disagree_deg"] = 0
    _screen(case, o, row)
    row["warnings"].append("verified_header_flank_track_withheld")
    put(y["targets"]["tables"]["cargo"][0], used=True)
    with pytest.raises(ValueError, match="cargo veto"):
        certify._validate(*page)


def test_ineligible_anchor_does_not_override_an_unsupported_role(page):
    _, _, _, m, _, row, y, _ = page
    m["semantic"]["regions"][0]["fields"]["semantic_role"] = "candidate"
    with pytest.raises(ValueError, match="local support"):
        certify._validate(*page)
    row["role_anchor"]["regions"][0].update(supported_role="shipper", candidate=True)
    with pytest.raises(ValueError, match="Ineligible historical"):
        certify._validate(*page)
    put(y["targets"]["regions"][0], semantic_role=None)
    row["joint_gaps"] = layout_targets.gaps(y["targets"])
    row["role_anchor"]["regions"][0].update(supported_role=None, candidate=False)
    certify._validate(*page)


def test_disputed_orientation_and_confirmed_zero_are_separate(page):
    _, _, _, m, o, _, y, _ = page
    v = y["targets"]["regions"][0]
    m["semantic"]["regions"][0]["fields"]["orientation"] = "disputed"
    put(v, orientation=None, caption_h_norm=None)
    certify._validate(*page)
    o["local"]["zeros"]["regions"][0].update(
        source="verified",
        caption_h_norm=0,
        n_static_lines_bucket="0",
        masks=dict(caption_h_norm=True, n_static_lines_bucket=True),
    )
    put(v, n_static_lines_bucket="0", caption_h_norm=0)
    o["local"]["owners"]["captions"][0]["source"] = "observed"
    with pytest.raises(ValueError, match="Contradictory zero"):
        certify._validate(*page)
    o["local"]["owners"]["captions"][0].update(
        source=None,
        caption_h_norm=None,
        n_static_lines_bucket=None,
        masks=dict(orientation=True, caption_h_norm=False, n_static_lines_bucket=False),
    )
    certify._validate(*page)
    put(v, n_static_lines_bucket=None, caption_h_norm=None)
    with pytest.raises(ValueError, match="caption"):
        certify._validate(*page)


def test_alternate_keeps_unmoved_proofs(page):
    _, _, p, m, o, row, y, _ = page
    d = y["targets"]
    row["alternate_sha256"] = "alt"
    o["alternate"] = dict(changes=[dict(region_id="R01", side="right")])
    put(d["regions"][0], x2=0.49, border_right="thin")
    local_certificate.validate(d, p, m, o, row)
    put(d["regions"][0], border_bottom=None)
    with pytest.raises(ValueError, match="border"):
        local_certificate.validate(d, p, m, o, row)
    put(d["regions"][0], border_bottom="thin")
    o["local"]["paths"]["regions"][0]["edges"]["right"] = evidence(0.5)
    with pytest.raises(ValueError, match="side evidence"):
        local_certificate.validate(d, p, m, o, row)


@pytest.mark.parametrize(
    "event",
    [
        "good",
        "moved_anchor",
        "index_error",
        "native_error",
        "wrong_order",
        "extra",
        "detached_screen",
        "missing",
    ],
)
def test_sharded_native_replay(page, event, monkeypatch, tmp_path):
    inputs, _, p, m, o, row, y, final = page
    k = address(row)
    p["split"] = inputs.s.members[k]["split"] = row["split"] = y["split"] = "train"
    inputs.blocks = [(k,)]
    inputs.s.proposals = {k: p}
    inputs.s.plan = object()
    m["semantic"]["regions"][0]["fields"]["semantic_role"] = "candidate"
    row["role_anchor"]["regions"][0].update(
        supported_role="shipper", candidate=True, proof=dict(native_idx=1)
    )
    frozen = deepcopy(row["role_anchor"])
    if event == "moved_anchor":
        row["role_anchor"]["regions"][0]["proof"]["native_idx"] = True
    if event == "detached_screen":
        row["stage2_screen"] = ["reader_errors"]
    native = object()

    def frame(key):
        assert k == key
        if event == "native_error":
            raise ValueError("native_error")
        return native

    def index(plan, covers):
        assert plan is inputs.s.plan and covers == {k: p}
        if event == "index_error":
            raise ValueError("index_error")

        def replay(actual, proposal, body, owners):
            assert (
                actual is m and proposal is p and body is native and owners is o["local"]["owners"]
            )
            return frozen

        return SimpleNamespace(analyze=replay)

    monkeypatch.setattr(certify.anchor_roles, "Index", index)
    inputs.s.ev.corpus.page = frame
    key = (k[0], k[1] + 1) if event == "wrong_order" else k
    items = [(key, m, o, row["observation"])]
    if event == "extra":
        items *= 2
    if event == "missing":
        items.clear()
    obs = SimpleNamespace(inputs=inputs, rows=lambda: iter(items))
    raw = encode(y)
    name = row["target"]["file"]
    row["target"].update(length=len(raw), sha256=sha(raw))
    (tmp_path / name).parent.mkdir()
    (tmp_path / name).write_bytes(raw)
    files = {name: sha(raw)}
    checked = certify._checked_rows(tmp_path, files, set(files), obs, {k: row}, final)
    if event == "good":
        assert list(checked) == [(k, m, row, y)]
    else:
        with pytest.raises(ValueError, match=event if event.endswith("error") else None):
            list(checked)
