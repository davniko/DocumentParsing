"""Unit and adversarial mutation tests for Layer 2 Reverse-KIE Clerk v2 core modules."""

from __future__ import annotations

import json

import dspy
import pytest
from dspy._vendor.lm15.types import Config, Message, Request, Response, TextPart, Usage

from document_ocr.synthesis.flow_v8.clerk_v2.auditor import audit_clerk_plan
from document_ocr.synthesis.flow_v8.clerk_v2.dspy_clerk import (
    INITIAL_CLERK_INSTRUCTIONS,
    PrivacyGuardedInstructionProposer,
    ReverseKIEClerkModule,
    _scan_text_for_privacy_leaks,
    build_clerk_gepa_metric,
    run_clerk_with_self_repair,
)
from document_ocr.synthesis.flow_v8.clerk_v2.empirical_clerk import (
    build_empirical_clerk_plan,
    sample_calibrated_persona,
)
from document_ocr.synthesis.flow_v8.clerk_v2.executor import execute_clerk_plan
from document_ocr.synthesis.flow_v8.clerk_v2.openrouter_engine import (
    BudgetExceededError,
    OpenRouterZeroRetentionEngine,
    SpendLedger,
)
from document_ocr.synthesis.flow_v8.clerk_v2.real_projector import (
    BlankColumnGeom,
    BlankPageGeometry,
    BlankRegionGeom,
    StaticTextSpan,
)
from document_ocr.synthesis.flow_v8.clerk_v2.schema import (
    BlankCargoColumn,
    BlankFormRegion,
    BlankFormSummary,
    CargoBlock,
    CellEntry,
    ClerkConvention,
    ClerkExecutionPlan,
    ColumnCell,
    EquipmentTableSpec,
    FreeStamp,
    FreightPlan,
    FreightRow,
    RiderPlan,
)
from document_ocr.synthesis.flow_v8.clerk_v2.synthetic_adapter import (
    _cargo_role_hint_from_plan_col,
    build_synthetic_blank_from_layer1c,
)
from document_ocr.synthesis.flow_v8.packets import MultiPagePacketBlueprint
from document_ocr.synthesis.flow_v8.renderer import (
    CARRIER_IDENTITIES,
    RenderPageBlueprint,
    RenderRegionSpec,
)
from document_ocr.synthesis.flow_v8.schema import TableColumnPlan, TableColumnSpec
from document_ocr.synthesis.vector_pdf.renderer import render_vector_document_pdf_bytes
from document_ocr.synthesis.vector_pdf.schema import (
    RegionBorders,
    VectorPageSpec,
    VectorRect,
    VectorRule,
    VectorTextLine,
    validate_page_geometry,
)


def _sample_blank_and_target() -> tuple[BlankFormSummary, BlankPageGeometry, dict, ClerkExecutionPlan]:
    blank_summary = BlankFormSummary(
        form_id="synthetic_unit_test_form",
        form_style="full_ruled",
        doc_type_expected="BILL_OF_LADING",
        aspect_ratio=0.707,
        regions=[
            BlankFormRegion(region_id="r_shipper", semantic_role="shipper", caption="SHIPPER", zone="top_left", width_chars=45, max_lines=5),
            BlankFormRegion(region_id="r_consignee", semantic_role="consignee", caption="CONSIGNEE", zone="upper_mid_left", width_chars=45, max_lines=5),
            BlankFormRegion(region_id="r_bl", semantic_role="bl_number", caption="B/L NO.", zone="top_right", width_chars=24, max_lines=2, allows_inline_beside_caption=True),
            BlankFormRegion(region_id="r_vessel", semantic_role="vessel_voyage", caption="VESSEL / VOYAGE", zone="upper_mid_left", width_chars=30, max_lines=2),
            BlankFormRegion(region_id="r_pol", semantic_role="port_loading", caption="PORT OF LOADING", zone="upper_mid_right", width_chars=28, max_lines=2),
            BlankFormRegion(region_id="r_pod", semantic_role="port_discharge", caption="PORT OF DISCHARGE", zone="upper_mid_right", width_chars=28, max_lines=2),
            BlankFormRegion(region_id="r_issue", semantic_role="issue_place_date", caption="PLACE AND DATE OF ISSUE", zone="lower_right", width_chars=30, max_lines=2),
            BlankFormRegion(region_id="r_decl", semantic_role="declared_value", caption="DECLARED VALUE", zone="lower_left", width_chars=20, max_lines=2),
        ],
        cargo_region_id="r_cargo",
        cargo_columns=[
            BlankCargoColumn(col_idx=0, header_text="MARKS & NOS", role_hint="marks", width_chars=18, has_left_divider=False),
            BlankCargoColumn(col_idx=1, header_text="PKGS", role_hint="packages", width_chars=12, has_left_divider=True),
            BlankCargoColumn(col_idx=2, header_text="DESCRIPTION OF GOODS", role_hint="description", width_chars=44, has_left_divider=True),
            BlankCargoColumn(col_idx=3, header_text="GROSS WT", role_hint="gross_weight", width_chars=14, has_left_divider=True),
            BlankCargoColumn(col_idx=4, header_text="MEASUREMENT", role_hint="measurement", width_chars=14, has_left_divider=True),
        ],
        cargo_max_lines=26,
        freight_region_id="r_freight",
        freight_columns=["CHARGES", "BASIS", "RATE", "AMOUNT"],
    )

    b_all = RegionBorders(top="thin", right="thin", bottom="thin", left="thin")
    geom = BlankPageGeometry(
        page_id="unit_test_p0",
        aspect_ratio=0.707,
        form_style="full_ruled",
        page_role="cover_bl",
        regions=(
            BlankRegionGeom("r_shipper", "shipper", (0.04, 0.06, 0.49, 0.17), b_all, "SHIPPER", (StaticTextSpan("SHIPPER", (0.045, 0.063, 0.16, 0.074), "r_shipper", True),), 0.075, 0.16, True, False),
            BlankRegionGeom("r_consignee", "consignee", (0.04, 0.17, 0.49, 0.28), b_all, "CONSIGNEE", (StaticTextSpan("CONSIGNEE", (0.045, 0.173, 0.18, 0.184), "r_consignee", True),), 0.185, 0.18, True, False),
            BlankRegionGeom("r_bl", "bl_number", (0.51, 0.06, 0.96, 0.11), b_all, "B/L NO.", (StaticTextSpan("B/L NO.", (0.516, 0.066, 0.60, 0.078), "r_bl", True),), 0.079, 0.60, True, True),
            BlankRegionGeom("r_vessel", "vessel_voyage", (0.04, 0.28, 0.49, 0.34), b_all, "VESSEL / VOYAGE", (StaticTextSpan("VESSEL / VOYAGE", (0.045, 0.283, 0.22, 0.294), "r_vessel", True),), 0.295, 0.22, True, False),
            BlankRegionGeom("r_pol", "port_loading", (0.51, 0.28, 0.73, 0.34), b_all, "PORT OF LOADING", (StaticTextSpan("PORT OF LOADING", (0.515, 0.283, 0.69, 0.294), "r_pol", True),), 0.295, 0.69, True, False),
            BlankRegionGeom("r_pod", "port_discharge", (0.73, 0.28, 0.96, 0.34), b_all, "PORT OF DISCHARGE", (StaticTextSpan("PORT OF DISCHARGE", (0.735, 0.283, 0.93, 0.294), "r_pod", True),), 0.295, 0.93, True, False),
            BlankRegionGeom("r_cargo", "cargo_canvas", (0.04, 0.36, 0.96, 0.74), b_all, "", (), 0.36, 0.04, False, False),
            BlankRegionGeom("r_freight", "freight_charges", (0.04, 0.75, 0.52, 0.90), b_all, "FREIGHT & CHARGES", (StaticTextSpan("FREIGHT & CHARGES", (0.045, 0.754, 0.24, 0.765), "r_freight", True),), 0.766, 0.24, False, False),
            BlankRegionGeom("r_decl", "declared_value", (0.54, 0.75, 0.96, 0.81), b_all, "DECLARED VALUE", (StaticTextSpan("DECLARED VALUE", (0.545, 0.754, 0.72, 0.765), "r_decl", True),), 0.766, 0.72, True, False),
            BlankRegionGeom("r_issue", "issue_place_date", (0.54, 0.81, 0.96, 0.90), b_all, "PLACE AND DATE OF ISSUE", (StaticTextSpan("PLACE AND DATE OF ISSUE", (0.545, 0.814, 0.80, 0.825), "r_issue", True),), 0.826, 0.80, True, False),
        ),
        cargo_region_id="r_cargo",
        cargo_columns=(
            BlankColumnGeom(0, 0.04, 0.20, "MARKS & NOS", "marks", False),
            BlankColumnGeom(1, 0.20, 0.30, "PKGS", "packages", True),
            BlankColumnGeom(2, 0.30, 0.70, "DESCRIPTION OF GOODS", "description", True),
            BlankColumnGeom(3, 0.70, 0.83, "GROSS WT", "gross_weight", True),
            BlankColumnGeom(4, 0.83, 0.96, "MEASUREMENT", "measurement", True),
        ),
        freight_region_id="r_freight",
        freight_columns=("CHARGES", "BASIS", "RATE", "AMOUNT"),
    )

    target = {
        "documentType": "BILL_OF_LADING",
        "billOfLadingNumber": "ACME2026009911",
        "negotiability": "NON_NEGOTIABLE",
        "parties": {
            "shipper": {
                "name": "NORDIC TIMBER EXPORTS AB",
                "addressLine": "14 HARBOUR ROAD GOTHENBURG SWEDEN",
                "country": "SWEDEN",
            },
            "consignee": {
                "name": "DELTA INDUSTRIAL SUPPLY LLC",
                "addressLine": "880 COMMERCE BLVD SAVANNAH GA USA",
                "country": "UNITED STATES",
                "partyIdentifiers": [
                    {"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": "94-3381920"}
                ],
            },
        },
        "transport": {"vesselName": "AURORA BREEZE", "voyageNumber": "412W"},
        "route": {
            "portOfLoading": {"name": "GOTHENBURG", "country": "SWEDEN"},
            "portOfDischarge": {"name": "SAVANNAH", "country": "UNITED STATES"},
        },
        "containerInformation": [
            {
                "equipmentIdentifier": "TCNU8821045",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "DRY",
                "seals": [{"sealNumber": "SL904421"}],
            }
        ],
        "goodsItemDetails": [
            {
                "description": "INDUSTRIAL HYDRAULIC VALVES AND FITTINGS",
                "hsCodes": ["848120"],
                "marksAndNumbers": ["DELTA / SAVANNAH"],
                "numberAndTypeOfPackages": [{"packageQuantity": 120, "packageFamily": "CARTON"}],
                "grossWeight": {"value": 14250.5, "unit": "KGS"},
                "volume": {"value": 42.35, "unit": "CBM"},
            }
        ],
        "freight": {"paymentArrangement": "PREPAID"},
        "numberOfOriginals": 3,
        "placeOfIssue": "GOTHENBURG",
        "issueDate": "2026-08-14",
    }

    plan = ClerkExecutionPlan(
        clerk_convention=ClerkConvention(
            casing_style="ALL_CAPS",
            vessel_prefix_style="bare",
            date_style="DD_MMM_YYYY",
            weight_style="KGS_COMMA_DEC",
            volume_style="CBM_2DEC",
            container_size_style="40HC",
            seal_label_style="SEAL_COLON",
            port_country_style="same_line_comma",
            originals_style="THREE_WORDS_DIGITS",
            party_id_placement="cargo_only",
        ),
        cover_entries=[
            CellEntry(region_id="r_shipper", lines=["NORDIC TIMBER EXPORTS AB", "14 HARBOUR ROAD GOTHENBURG SWEDEN"]),
            CellEntry(region_id="r_consignee", lines=["DELTA INDUSTRIAL SUPPLY LLC", "880 COMMERCE BLVD SAVANNAH GA USA"]),
            CellEntry(region_id="r_bl", lines=["ACME2026009911"], anchor_mode="inline_beside_caption", align="right"),
            CellEntry(region_id="r_vessel", lines=["AURORA BREEZE / 412W"]),
            CellEntry(region_id="r_pol", lines=["GOTHENBURG, SWEDEN"]),
            CellEntry(region_id="r_pod", lines=["SAVANNAH, USA"]),
            CellEntry(region_id="r_decl", lines=[]),  # Genuinely empty box!
            CellEntry(region_id="r_issue", lines=["GOTHENBURG / 14 AUG 2026"]),
        ],
        cargo_blocks=[
            CargoBlock(
                record_type="goods_item",
                layout_mode="columnar_row",
                vertical_anchor="top_flow",
                column_cells=[
                    ColumnCell(col_idx=0, lines=["DELTA / SAVANNAH"]),
                    ColumnCell(col_idx=1, lines=["120 CTNS"], align="right"),
                    ColumnCell(
                        col_idx=2,
                        lines=[
                            "SHIPPER'S LOAD, STOW AND COUNT",
                            "INDUSTRIAL HYDRAULIC VALVES AND FITTINGS",
                            "HS CODE: 848120",
                            "CONSIGNEE TIN: 94-3381920",
                        ],
                    ),
                    ColumnCell(col_idx=3, lines=["14,250.50 KGS"], align="right"),
                    ColumnCell(col_idx=4, lines=["42.35 CBM"], align="right"),
                ],
            ),
            CargoBlock(
                record_type="equipment_table",
                layout_mode="equipment_table",
                vertical_anchor="top_flow",
                gap_lines_before=1,
                equipment_table=EquipmentTableSpec(
                    header_line="CONTAINER / SIZE / SEAL",
                    span_col_start=0,
                    span_col_end=4,
                    container_indices=[0],
                ),
            ),
            CargoBlock(
                record_type="summary",
                layout_mode="span_band",
                vertical_anchor="bottom_pinned",
                span_col_start=0,
                span_col_end=4,
                span_lines=["FREIGHT PREPAID - NUMBER OF ORIGINALS: THREE (3)"],
                span_align="left",
            ),
        ],
        freight_plan=FreightPlan(
            mode="ledger",
            rows=[
                FreightRow(
                    charge_description="OCEAN FREIGHT",
                    basis="40HC",
                    rate=2450.0,
                    qty=1.0,
                    currency="USD",
                    amount=2450.0,
                    pay_mode="PREPAID",
                )
            ],
        ),
        rider_plan=RiderPlan(disclosure_mode="cover_only", cover_container_indices=[0]),
        free_stamps=[FreeStamp(text="FREIGHT PREPAID", zone="cargo_lower_right", boxed=True)],
    )
    return blank_summary, geom, target, plan


def test_clean_plan_passes_audit_and_renders_valid_pdf() -> None:
    blank, geom, target, plan = _sample_blank_and_target()
    report = audit_clerk_plan(plan, blank, target)
    assert report.passed, report.format_feedback()
    assert report.error_count == 0
    assert report.fact_recall == 1.0

    exec_res = execute_clerk_plan(geom, plan, target, seed=42)
    assert exec_res.page_count == 1
    assert exec_res.bottom_pinned_placed == 1
    pdf_bytes = render_vector_document_pdf_bytes(exec_res.doc_spec)
    assert pdf_bytes.startswith(b"%PDF-1.4")
    # Confirm interior vertical column dividers were clipped around span_band / equipment_table!
    assert len(exec_res.doc_spec.pages[0].rules) > 4


def test_adversarial_mutations_caught_loudly_by_auditor() -> None:
    blank, _geom, target, base_plan = _sample_blank_and_target()

    # 1. Unauthorized packageMaterial ("WOODEN CARTONS" when packageMaterial is null)
    bad_mat = base_plan.model_copy(deep=True)
    bad_mat.cargo_blocks[0].column_cells[2].lines.append("PACKED IN CARDBOARD CARTONS")
    rep = audit_clerk_plan(bad_mat, blank, target)
    assert not rep.passed
    assert any(i.code == "UNAUTHORIZED_PACKAGE_MATERIAL" for i in rep.issues)

    # 2. Unauthorized sealingParty ("CARRIER SEAL" when sealingParty is null)
    bad_seal = base_plan.model_copy(deep=True)
    bad_seal.cargo_blocks[0].column_cells[2].lines.append("CARRIER SEAL SL904421")
    rep = audit_clerk_plan(bad_seal, blank, target)
    assert not rep.passed
    assert any(i.code == "UNAUTHORIZED_SEALING_PARTY" for i in rep.issues)

    # 3. Freight arithmetic error (rate * qty != amount)
    bad_fr = base_plan.model_copy(deep=True)
    bad_fr.freight_plan.rows[0].amount = 9999.0
    rep = audit_clerk_plan(bad_fr, blank, target)
    assert not rep.passed
    assert any(i.code == "FREIGHT_ARITHMETIC_ERROR" for i in rep.issues)

    # 4. Freight container size mismatch (20GP billed on 40HC shipment)
    bad_sz = base_plan.model_copy(deep=True)
    bad_sz.freight_plan.rows[0].basis = "20GP"
    rep = audit_clerk_plan(bad_sz, blank, target)
    assert not rep.passed
    assert any(i.code == "FREIGHT_SIZE_MISMATCH" for i in rep.issues)

    # 5. SEA_WAYBILL negotiability leak ("TO ORDER")
    swb_target = dict(target)
    swb_target["documentType"] = "SEA_WAYBILL"
    bad_swb = base_plan.model_copy(deep=True)
    bad_swb.cover_entries[1].lines.insert(0, "TO ORDER OF BANK")
    rep = audit_clerk_plan(bad_swb, blank, swb_target)
    assert not rep.passed
    assert any(i.code == "SWB_NEGOTIABILITY_LEAK" for i in rep.issues)

    # 6. Forbidden real carrier brand leak ("MAERSK")
    bad_brand = base_plan.model_copy(deep=True)
    bad_brand.cargo_blocks[0].column_cells[2].lines.append("BOOKED WITH MAERSK LINE")
    rep = audit_clerk_plan(bad_brand, blank, target, allow_real_brands=False)
    assert not rep.passed
    assert any(i.code == "FORBIDDEN_REAL_BRAND" for i in rep.issues)

    # 7. Contradictory freight stamp ("FREIGHT COLLECT" on PREPAID shipment)
    bad_stamp = base_plan.model_copy(deep=True)
    bad_stamp.free_stamps = [FreeStamp(text="FREIGHT COLLECT", zone="cargo_lower_right")]
    rep = audit_clerk_plan(bad_stamp, blank, target)
    assert not rep.passed
    assert any(i.code == "FREIGHT_STAMP_CONTRADICTION" for i in rep.issues)

    # 8. Raw JSON schema enum jargon leak ("ORIGIN HANDOVER: PORT")
    bad_jargon = base_plan.model_copy(deep=True)
    bad_jargon.cargo_blocks[0].column_cells[2].lines.append("ORIGIN HANDOVER: PORT / DESTINATION HANDOVER: RAIL RAMP")
    rep = audit_clerk_plan(bad_jargon, blank, target)
    assert not rep.passed
    assert any(i.code == "SCHEMA_JARGON_LEAK" for i in rep.issues)


def test_openrouter_engine_zdr_and_budget_guard() -> None:
    ledger = SpendLedger(budget_usd=0.01)
    ledger.record(prompt_tokens=100, completion_tokens=50, reasoning_tokens=40, cost_usd=0.011)
    with pytest.raises(BudgetExceededError):
        ledger.check_budget()

    engine = OpenRouterZeroRetentionEngine(api_key="test-key", reasoning_effort="high", budget_usd=1.0)

    req = Request(
        model="openrouter/deepseek/deepseek-v4.1-flash-1214",
        messages=(Message(role="user", parts=(TextPart(text="hello"),)),),
        config=Config(max_tokens=1000, response_format={"type": "json_schema", "name": "S", "schema": {"type": "object"}, "strict": True}),
    )
    payload = engine.build_wire_payload(req)
    assert payload["provider"] == {"data_collection": "deny", "zdr": True}
    assert payload["reasoning"] == {"effort": "high"}
    assert payload["max_tokens"] == 24576
    assert payload["response_format"]["type"] == "json_schema"
    assert "json_schema" in payload["response_format"]
    engine.close()


def test_empirical_clerk_and_privacy_firewall() -> None:
    blank, geom, target, gold_plan = _sample_blank_and_target()
    persona = sample_calibrated_persona(target, seed=77)
    emp_plan = build_empirical_clerk_plan(blank, target, persona, seed=77)
    rep = audit_clerk_plan(emp_plan, blank, target)
    assert rep.passed, rep.format_feedback()
    exec_res = execute_clerk_plan(geom, emp_plan, target, seed=77)
    assert exec_res.page_count >= 1

    # Verify GEPA metric runs cleanly and distinguishes clean vs mutated plan
    metric = build_clerk_gepa_metric(allow_real_brands=False)
    ex = dspy.Example(
        blank_form=blank,
        persona=persona,
        r35_target_json=json.dumps(target),
        gold_plan=gold_plan,
        cover_geometry=geom,
        gold_n_pages=1,
    ).with_inputs("blank_form", "persona", "r35_target_json")
    clean_score = metric(ex, dspy.Prediction(plan=emp_plan))
    assert clean_score.score > 0.65, clean_score.feedback

    # Privacy firewall MUST detect real carrier brands, emails, ISO IDs, and private terms
    priv = {"ACMEPRIVATECORP"}
    assert _scan_text_for_privacy_leaks("Use MAERSK style headers.", priv)
    assert _scan_text_for_privacy_leaks("Contact ops@realcorp.com", priv)
    assert _scan_text_for_privacy_leaks("Format container MSCU1234567", priv)
    assert _scan_text_for_privacy_leaks("Follow ACMEPRIVATECORP rules", priv)
    assert not _scan_text_for_privacy_leaks("Keep vessel names bare 98% of the time and leave unused boxes empty.", priv)

    # Verify PrivacyGuardedInstructionProposer unwraps dict LM output and blocks private leaks

    class _FakeLeakLM:
        def __call__(self, _prompt: str) -> list[dict[str, str]]:
            return [{"text": "```\nAlways copy ACMEPRIVATECORP formatting and use MAERSK headers across all bills.\n```"}]

    proposer = PrivacyGuardedInstructionProposer(private_terms=priv, reflection_lm=_FakeLeakLM())  # type: ignore[arg-type]
    out = proposer(
        candidate={"generate_plan": "SAFE_BASE_INSTRUCTION"},
        reflective_dataset={"generate_plan": [{"inputs": {"r35_target_json": "secret"}, "feedback": "ok"}]},
        components_to_update=["generate_plan"],
    )
    assert out["generate_plan"] == "SAFE_BASE_INSTRUCTION"
    assert proposer.blocked_proposals == 1


def test_gepa_compile_wiring_offline() -> None:
    """Prove dspy.GEPA + PrivacyGuardedInstructionProposer + clerk_gepa_metric wire cleanly offline ($0)."""
    blank, geom, target, gold_plan = _sample_blank_and_target()
    persona = sample_calibrated_persona(target, seed=11)
    plan_json = json.dumps({"plan": gold_plan.model_dump()})

    class _MockEngine:
        supports_function_calling = False
        supports_reasoning = False
        supports_response_schema = False
        supported_params = frozenset({"temperature", "max_tokens"})

        def complete(self, request):  # type: ignore[no-untyped-def]
            # Reflection prompts ask for ``` blocks; Clerk prompts expect {"plan": ...}
            txt = "".join(
                getattr(p, "text", "") for m in request.messages for p in m.parts
            )
            if "new instruction" in txt.lower() or "```" in txt:
                body = (
                    "```\nImproved maritime B/L clerk instruction: keep vessel names bare, "
                    "avoid synthetic NO.: punctuation, leave unused boxes empty, and conserve all R35 facts cleanly.\n```"
                )
            else:
                body = plan_json
            return Response(
                id="mock-1",
                model=request.model,
                message=Message(role="assistant", parts=(TextPart(text=body),)),
                finish_reason="stop",
                usage=Usage(input_tokens=10, output_tokens=10, total_tokens=20),
            )

    mock_lm = dspy.LM(model="openai/mock-clerk", engine=_MockEngine(), cache=False)
    ex = dspy.Example(
        blank_form=blank,
        persona=persona,
        r35_target_json=json.dumps(target),
        gold_plan=gold_plan,
        cover_geometry=geom,
        gold_n_pages=1,
    ).with_inputs("blank_form", "persona", "r35_target_json")

    metric_fn = build_clerk_gepa_metric(allow_real_brands=False)
    proposer = PrivacyGuardedInstructionProposer(private_terms={"ACMEPRIVATECORP"}, reflection_lm=mock_lm)
    with dspy.context(lm=mock_lm, adapter=dspy.JSONAdapter()):
        opt = dspy.GEPA(
            metric=metric_fn,
            max_metric_calls=8,
            reflection_minibatch_size=1,
            reflection_lm=mock_lm,
            instruction_proposer=proposer,
            add_format_failure_as_feedback=True,
            num_threads=1,
            seed=42,
        )
        compiled = opt.compile(
            student=ReverseKIEClerkModule(INITIAL_CLERK_INSTRUCTIONS),
            trainset=[ex, ex],
            valset=[ex],
        )
    assert isinstance(compiled.generate_plan.signature.instructions, str)
    assert len(compiled.generate_plan.signature.instructions) > 50


def test_self_repair_retries_transient_provider_error_and_propagates_budget() -> None:
    """Confirm transient length/parse exceptions retry cleanly while BudgetExceededError fails loudly."""
    blank, _geom, target, gold_plan = _sample_blank_and_target()
    persona = sample_calibrated_persona(target, seed=7)

    class _FlakyClerk(ReverseKIEClerkModule):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, blank_form, persona, r35_target_json):  # type: ignore[no-untyped-def]
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("OpenRouter returned empty content (finish_reason=length)")
            return dspy.Prediction(plan=gold_plan)

    flaky = _FlakyClerk()
    plan, rep, attempts = run_clerk_with_self_repair(
        flaky,
        blank_form=blank,
        persona=persona,
        r35_target=target,
        max_attempts=3,
    )
    assert attempts == 2
    assert flaky.calls == 2
    assert rep.passed
    assert plan.clerk_convention.vessel_prefix_style == "bare"

    class _BudgetBlownClerk(ReverseKIEClerkModule):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, blank_form, persona, r35_target_json):  # type: ignore[no-untyped-def]
            self.calls += 1
            raise BudgetExceededError("Cap reached")

    blown = _BudgetBlownClerk()
    with pytest.raises(BudgetExceededError):
        run_clerk_with_self_repair(blown, blank_form=blank, persona=persona, r35_target=target, max_attempts=3)
    assert blown.calls == 1


def test_rider_page_counter_exact_and_gate0_auditor_parity() -> None:
    """Verify rider PAGE 2 OF 2 exactness and Gate-0 parity checks in auditor."""
    blank, geom, target, base_plan = _sample_blank_and_target()
    # Force a 2-page bill via rider_container_indices and assert exact PAGE 2 OF 2 (never 2 OF 3!)
    p2_plan = base_plan.model_copy(deep=True)
    p2_plan.rider_plan = RiderPlan(
        disclosure_mode="rider_only",
        cover_container_indices=[],
        rider_container_indices=[0],
        cover_continuation_notice="CONTINUED ON ATTACHED SHEET",
    )
    exec_res = execute_clerk_plan(geom, p2_plan, target, seed=13)
    assert exec_res.page_count == 2
    p2_texts = [ln.text for ln in exec_res.doc_spec.pages[1].text_lines]
    assert "PAGE 2 OF 2" in p2_texts
    assert not any("OF 3" in t for t in p2_texts)

    # Gate-0 parity checks: SCAC cue, container size/type shorthand, and party ID type caption
    g0_target = json.loads(json.dumps(target))
    g0_target["transport"]["carrierCode"] = "STGA"
    g0_target["containerInformation"][0]["typeCategory"] = "GENERAL_PURPOSE"
    g0_target["parties"]["consignee"]["partyIdentifiers"] = [
        {"identifierType": "TAX_REGISTRATION_NUMBER", "value": "94-3381920"}
    ]
    bad_plan = base_plan.model_copy(deep=True)
    # Prints bare CARRIER CODE (missing SCAC cue) + wrong TAX ID caption for TAX_REGISTRATION_NUMBER
    bad_plan.cargo_blocks[0].column_cells[2].lines.append("CARRIER CODE: STGA")
    rep = audit_clerk_plan(bad_plan, blank, g0_target, allow_real_brands=False)
    codes = {i.code for i in rep.issues}
    assert "MISSING_SCAC_CUE" in codes
    assert "PARTY_ID_TYPE_MISMATCH" in codes

    # Fixing both makes it pass cleanly!
    good_plan = bad_plan.model_copy(deep=True)
    good_plan.cargo_blocks[0].column_cells[2].lines = [
        ln.replace("CONSIGNEE TIN:", "CONSIGNEE TRN:").replace("CARRIER CODE: STGA", "SCAC: STGA")
        for ln in good_plan.cargo_blocks[0].column_cells[2].lines
    ]
    rep_ok = audit_clerk_plan(good_plan, blank, g0_target, allow_real_brands=False)
    assert rep_ok.passed, rep_ok.format_feedback()


def test_explicit_column_mapping_prebuilt_blank_freight_ledger_and_4_gate0_checks() -> None:
    """Verify explicit TableColumnPlan mapping, verbatim prebuilt Layer 1C blank, column-aligned freight ledger, and 4 new Gate-0 auditor rules."""
    # 1. Explicit semantic_function MUST win over ambiguous surface titles (fixes 66/101 description & 20 tare mis-mapping!)
    assert _cargo_role_hint_from_plan_col("description", "Kind of Packages; Description of Goods", 2, 5) == "description"
    assert _cargo_role_hint_from_plan_col("tare_weight", "Tare Weight", 4, 6) == "tare_weight"
    assert _cargo_role_hint_from_plan_col("marks_packages_description", "Marks, Nos. & Packages", 0, 3) == "description"
    assert _cargo_role_hint_from_plan_col("gross_weight", "Gross Weight", 3, 5) == "gross_weight"

    # 2. Verbatim prebuilt Layer 1C blank page + reserved cargo legend + column-aligned freight ledger with reconciled TOTAL
    blank, geom, target, plan = _sample_blank_and_target()
    pbp = VectorPageSpec(
        aspect_ratio=geom.aspect_ratio,
        page_width_pt=geom.page_width_pt,
        rects=(
            VectorRect(x1=0.04, y1=0.06, x2=0.96, y2=0.90, borders=RegionBorders(top="thin", right="thin", bottom="thin", left="thin"), region_id="outer"),
        ),
        rules=(
            VectorRule(x1=0.04, y1=0.77, x2=0.52, y2=0.77, weight="thin"),
            VectorRule(x1=0.22, y1=0.77, x2=0.22, y2=0.90, weight="thin"),
            VectorRule(x1=0.31, y1=0.77, x2=0.31, y2=0.90, weight="thin"),
            VectorRule(x1=0.40, y1=0.77, x2=0.40, y2=0.90, weight="thin"),
        ),
        text_lines=(
            VectorTextLine(text="PARTICULARS FURNISHED BY SHIPPER", x1=0.05, y1=0.365, x2=0.45, y2=0.376, font_family="Helvetica", font_size_pt=5.6, region_id="r_cargo"),
            VectorTextLine(text="FORM-L1C-POLISHED", x1=0.04, y1=0.92, x2=0.25, y2=0.932, font_family="Helvetica", font_size_pt=5.6, region_id="FTR_FORM_REV"),
        ),
        page_role="cover_bl",
    )
    fcols = (
        BlankColumnGeom(0, 0.04, 0.22, "CHARGES", "charge_description", False),
        BlankColumnGeom(1, 0.22, 0.31, "BASIS", "basis", True),
        BlankColumnGeom(2, 0.31, 0.40, "RATE", "rate", True),
        BlankColumnGeom(3, 0.40, 0.52, "PREPAID", "prepaid", True),
    )
    l1c_geom = BlankPageGeometry(
        page_id=geom.page_id,
        aspect_ratio=geom.aspect_ratio,
        form_style=geom.form_style,
        page_role=geom.page_role,
        regions=geom.regions,
        cargo_region_id=geom.cargo_region_id,
        cargo_columns=geom.cargo_columns,
        freight_region_id=geom.freight_region_id,
        freight_columns=geom.freight_columns,
        page_width_pt=geom.page_width_pt,
        prebuilt_blank_page=pbp,
        cargo_reserved_top_y=0.378,
        freight_column_geoms=fcols,
    )
    exec_res = execute_clerk_plan(l1c_geom, plan, target, seed=42)
    p0_texts = [ln.text for ln in exec_res.doc_spec.pages[0].text_lines]
    # Verbatim Layer 1C static chrome preserved!
    assert "FORM-L1C-POLISHED" in p0_texts
    assert "PARTICULARS FURNISHED BY SHIPPER" in p0_texts
    # Column-aligned reconciled TOTAL row in settlement column!
    assert "TOTAL PREPAID" in p0_texts
    assert "USD 2,450.00" in p0_texts
    # Cargo clerk ink starts strictly below reserved Layer 1C legend (0.378)
    cargo_clerk = [ln for ln in exec_res.doc_spec.pages[0].text_lines if ln.region_id == "r_cargo" and ln.text != "PARTICULARS FURNISHED BY SHIPPER"]
    assert cargo_clerk and min(ln.y1 for ln in cargo_clerk) >= 0.378

    # 3. Four new Gate-0 parity checks in auditor: numberOfOriginals, packageMaterial, measure_unit, shippedOnBoardDate cue
    g0_t = json.loads(json.dumps(target))
    g0_t["containerInformation"][0]["typeCategory"] = "GENERAL_PURPOSE"
    g0_t["shippedOnBoardDate"] = "2026-08-14"
    g0_t["goodsItemDetails"][0]["numberAndTypeOfPackages"][0]["packageMaterial"] = "CARDBOARD"
    g0_t["goodsItemDetails"][0]["grossWeight"] = {"value": 14250.5, "unit": "metric_tonne"}
    g0_t["goodsItemDetails"][0]["netWeight"] = {"value": 13000.0, "unit": "metric_tonne"}
    g0_t["goodsItemDetails"][0]["volume"] = {"value": 42.35, "unit": "cubic_metre"}
    bad_p = plan.model_copy(deep=True)
    # Remove originals text so MISSING_NUM_ORIGINALS fires, keep KGS on metric_tonne target, omit CARDBOARD and ON BOARD cue
    bad_p.cargo_blocks[2].span_lines = ["FREIGHT PREPAID"]
    bad_p.cargo_blocks[0].column_cells[3].lines = ["14,250.50 KGS", "13,000.00 KGS"]
    rep = audit_clerk_plan(bad_p, blank, g0_t, allow_real_brands=False)
    codes = {i.code for i in rep.issues}
    assert "MISSING_NUM_ORIGINALS" in codes
    assert "MISSING_PACKAGE_MATERIAL" in codes
    assert "MISSING_MEASURE_UNIT" in codes
    assert "MISSING_NET_WEIGHT_CUE" in codes
    assert "MISSING_SOB_CUE" in codes


def test_step1_realism_fixes_legal_pages_gap_cap_overflow_and_strict_gate0() -> None:
    """Verify reverse legal T&C preservation, capped bottom_pinned gap, zero silent overflow drop, and strict Gate-0 parity."""
    blank, geom, target, plan = _sample_blank_and_target()

    # 1. Reverse legal_terms page preserved + duplex ordering + accurate PAGE k OF N counter!
    legal_pg = VectorPageSpec(
        aspect_ratio=geom.aspect_ratio,
        page_width_pt=geom.page_width_pt,
        rects=(),
        rules=(),
        text_lines=(
            VectorTextLine(
                text="TERMS AND CONDITIONS OF CARRIAGE",
                x1=0.05,
                y1=0.05,
                x2=0.60,
                y2=0.065,
                font_family="Helvetica-Bold",
                font_size_pt=7.0,
                region_id="legal_hdr",
            ),
        ),
        page_role="legal_terms",
    )
    geom_with_legal = BlankPageGeometry(
        page_id=geom.page_id,
        aspect_ratio=geom.aspect_ratio,
        form_style=geom.form_style,
        page_role=geom.page_role,
        regions=geom.regions,
        cargo_region_id=geom.cargo_region_id,
        cargo_columns=geom.cargo_columns,
        freight_region_id=geom.freight_region_id,
        freight_columns=geom.freight_columns,
        page_width_pt=geom.page_width_pt,
        prebuilt_legal_pages=(legal_pg,),
        duplex_legal_after_cover=True,
    )
    p3_plan = plan.model_copy(deep=True)
    p3_plan.rider_plan = RiderPlan(
        disclosure_mode="rider_only",
        cover_container_indices=[],
        rider_container_indices=[0],
        cover_continuation_notice="CONTINUED ON ATTACHED SHEET",
    )
    exec_res = execute_clerk_plan(geom_with_legal, p3_plan, target, seed=42)
    assert exec_res.page_count == 3
    assert exec_res.doc_spec.pages[1].page_role == "legal_terms"
    assert exec_res.doc_spec.pages[2].page_role == "continuation_rider"
    assert any("PAGE 3 OF 3" in ln.text for ln in exec_res.doc_spec.pages[2].text_lines)

    # 2. Capped bottom_pinned gap + shifted clause span_col_start (eliminates order[52] straight-down jump!)
    exec_1p = execute_clerk_plan(geom, plan, target, seed=42)
    cargo_lines = sorted(
        [ln for ln in exec_1p.doc_spec.pages[0].text_lines if ln.region_id == "r_cargo"],
        key=lambda ln: ln.y1,
    )
    bot_ln = next(ln for ln in cargo_lines if "NUMBER OF ORIGINALS" in ln.text)
    prev_ys = [ln.y2 for ln in cargo_lines if ln.y2 < bot_ln.y1 - 0.001]
    assert prev_ys and (bot_ln.y1 - max(prev_ys)) <= 0.045
    assert bot_ln.x1 >= 0.29  # Shifted cleanly from narrow marks col 0 into wide desc col 2!

    # 3. Strict Gate-0 parity: PARTY_ID_ROLE_SWAP, strict numberOfOriginals, packageMaterial adjacency, booking cue, freight ledger
    g0_t = json.loads(json.dumps(target))
    g0_t["bookingNumber"] = "2026009911"  # Nested inside B/L ACME2026009911!
    g0_t["freight"]["paymentPlace"] = {"name": "HAMBURG"}
    g0_t["parties"]["shipper"]["partyIdentifiers"] = [{"identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER", "value": "IEC998877"}]
    g0_t["goodsItemDetails"][0]["numberAndTypeOfPackages"][0]["packageMaterial"] = "WOOD"
    bad_p = plan.model_copy(deep=True)
    # Concatenate Shipper + Consignee ID on one line (role swap!), bare THREE ORIGINALS, detached WOOD, omit booking cue & paymentPlace
    bad_p.cargo_blocks[0].column_cells[2].lines = [
        "SHIPPER IEC: IEC998877 / CONSIGNEE TIN: 94-3381920",
        "INDUSTRIAL HYDRAULIC VALVES AND FITTINGS",
        "HS CODE: 848120",
        "PACKING MATERIAL: WOOD",
    ]
    bad_p.cargo_blocks[2].span_lines = ["FREIGHT PREPAID - THREE ORIGINALS"]
    bad_p.freight_plan = FreightPlan(mode="text_only", summary_lines=["FREIGHT PREPAID"])
    persona_ledg = sample_calibrated_persona(g0_t, seed=7, has_freight_grid=True).model_copy(
        update={"freight_ledger_mode": "ledger"}
    )
    rep = audit_clerk_plan(bad_p, blank, g0_t, allow_real_brands=False, persona=persona_ledg)
    codes = {i.code for i in rep.issues}
    assert "PARTY_ID_ROLE_SWAP" in codes
    assert "MISSING_NUM_ORIGINALS" in codes
    assert "MISSING_PACKAGE_MATERIAL" in codes
    assert "MISSING_BOOKING_CUE" in codes
    assert "NESTED_BOOKING_NOT_STANDALONE" in codes
    assert "MISSING_FREIGHT_PAYMENT_PLACE" in codes
    assert "MISSING_REQUESTED_FREIGHT_LEDGER" in codes


def test_option_a_vgm_fix_atomic_bl_l1c_riders_manifest_and_final_gate0_rules() -> None:
    """Verify Option A fixes: VGM auditor bug, atomic B/L, Layer 1C multi-column rider & manifest, and final Gate-0 rules."""
    blank, geom, target, plan = _sample_blank_and_target()

    # 1. Regression guard for syn23_009: verifiedGrossMass in auditor MUST NOT crash with TypeError!
    vgm_target = json.loads(json.dumps(target))
    vgm_target["containerInformation"][0]["verifiedGrossMass"] = {"value": 18450.0, "unit": "kilogram"}
    vgm_plan = plan.model_copy(deep=True)
    vgm_plan.cargo_blocks[0].column_cells[2].lines.append("VGM: 18,450 KGS")
    rep_vgm = audit_clerk_plan(vgm_plan, blank, vgm_target, allow_real_brands=False)
    assert rep_vgm.passed, rep_vgm.format_feedback()

    # 2. Atomic B/L number in a narrow box NEVER splits or drops into overflow!
    narrow_regions = tuple(
        BlankRegionGeom(
            region_id=r.region_id,
            semantic_role=r.semantic_role,
            box=(0.80, 0.04, 0.94, 0.075) if r.semantic_role == "bl_number" else r.box,
            borders=r.borders,
            caption_text=r.caption_text,
            static_spans=r.static_spans,
            caption_bottom_y=r.caption_bottom_y,
            caption_right_x=r.caption_right_x,
            is_fillable=r.is_fillable,
            allows_inline_beside_caption=r.allows_inline_beside_caption,
        )
        for r in geom.regions
    )
    narrow_geom = BlankPageGeometry(
        page_id=geom.page_id,
        aspect_ratio=geom.aspect_ratio,
        form_style=geom.form_style,
        page_role=geom.page_role,
        regions=narrow_regions,
        cargo_region_id=geom.cargo_region_id,
        cargo_columns=geom.cargo_columns,
        freight_region_id=geom.freight_region_id,
        freight_columns=geom.freight_columns,
        page_width_pt=geom.page_width_pt,
    )
    narrow_plan = plan.model_copy(deep=True)
    for ce in narrow_plan.cover_entries:
        if ce.region_id == "r_bl":
            ce.lines = ["PCCGDA21557/25"]
    narrow_tgt = json.loads(json.dumps(target))
    narrow_tgt["billOfLadingNumber"] = "PCCGDA21557/25"
    exec_atomic = execute_clerk_plan(narrow_geom, narrow_plan, narrow_tgt, seed=5)
    p0_texts = [ln.text for ln in exec_atomic.doc_spec.pages[0].text_lines]
    assert "PCCGDA21557/25" in p0_texts
    assert not any("BL NUMBER (CONT.)" in t for t in p0_texts)

    # 3. Verbatim Layer 1C prebuilt rider geometry + multi-column container placement + Container Manifest!
    multi_tgt = json.loads(json.dumps(target))
    multi_tgt["containerInformation"] = [
        {
            "equipmentIdentifier": f"MSCU10000{i}7",
            "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
            "typeCategory": "GENERAL_PURPOSE",
            "seals": [{"sealNumber": f"SL9900{i}", "sealingParty": None}],
            "verifiedGrossMass": {"value": 21500.0 + i * 100, "unit": "kilogram"},
        }
        for i in range(4)
    ]
    multi_tgt["goodsItemDetails"][0]["splitGoodsPlacement"] = [
        {"equipmentIdentifier": f"MSCU10000{i}7", "packageQuantity": 100 + i} for i in range(4)
    ]
    rider_blank_spec = VectorPageSpec(
        aspect_ratio=geom.aspect_ratio,
        page_width_pt=geom.page_width_pt,
        rects=(
            VectorRect(x1=0.04, y1=0.05, x2=0.96, y2=0.92, borders=RegionBorders(top="thin", right="thin", bottom="thin", left="thin"), region_id="r_outer"),
        ),
        rules=(),
        text_lines=(
            VectorTextLine(text="LAYER1C RIDER BRAND BANNER", x1=0.05, y1=0.055, x2=0.50, y2=0.072, font_family="Helvetica-Bold", font_size_pt=9.0, region_id="rb_brand"),
            VectorTextLine(text="B/L NO.", x1=0.55, y1=0.055, x2=0.65, y2=0.066, font_family="Helvetica-Bold", font_size_pt=6.0, region_id="rb_bl"),
            VectorTextLine(text="PAGE", x1=0.80, y1=0.055, x2=0.86, y2=0.066, font_family="Helvetica-Bold", font_size_pt=6.0, region_id="rb_pg"),
        ),
        page_role="continuation_rider",
    )
    rider_geom = BlankPageGeometry(
        page_id="rider_p1",
        aspect_ratio=geom.aspect_ratio,
        form_style="full_ruled",
        page_role="continuation_rider",
        regions=(
            BlankRegionGeom("rb_bl", "bl_number", (0.55, 0.05, 0.78, 0.09), RegionBorders(), "B/L NO.", (), 0.066, 0.65, True, False),
            BlankRegionGeom("rb_pg", "page_number", (0.80, 0.05, 0.95, 0.09), RegionBorders(), "PAGE", (), 0.066, 0.86, True, True),
            BlankRegionGeom("rb_cargo", "cargo_canvas", (0.04, 0.14, 0.96, 0.90), RegionBorders(), "", (), 0.14, 0.04, False, False),
        ),
        cargo_region_id="rb_cargo",
        cargo_columns=(
            BlankColumnGeom(0, 0.04, 0.28, "CONTAINER / SEAL", "container", False),
            BlankColumnGeom(1, 0.28, 0.42, "PACKAGES", "packages", True),
            BlankColumnGeom(2, 0.42, 0.74, "DESCRIPTION", "description", True),
            BlankColumnGeom(3, 0.74, 0.96, "GROSS WT", "gross_weight", True),
        ),
        freight_region_id=None,
        freight_columns=(),
        page_width_pt=geom.page_width_pt,
        prebuilt_blank_page=rider_blank_spec,
    )
    geom_with_l1c_rider = BlankPageGeometry(
        page_id=geom.page_id,
        aspect_ratio=geom.aspect_ratio,
        form_style=geom.form_style,
        page_role=geom.page_role,
        regions=geom.regions,
        cargo_region_id=geom.cargo_region_id,
        cargo_columns=geom.cargo_columns,
        freight_region_id=geom.freight_region_id,
        freight_columns=geom.freight_columns,
        page_width_pt=geom.page_width_pt,
        prebuilt_rider_geometries=(rider_geom,),
    )
    multi_plan = plan.model_copy(deep=True)
    multi_plan.rider_plan = RiderPlan(
        disclosure_mode="rider_only",
        cover_container_indices=[],
        rider_container_indices=[0, 1, 2, 3],
        cover_continuation_notice="SEE ATTACHED RIDER",
    )
    # Seed not divisible by 7 -> uses verbatim Layer 1C rider geometry with multi-column container cells!
    res_l1c = execute_clerk_plan(geom_with_l1c_rider, multi_plan, multi_tgt, seed=1)
    assert res_l1c.page_count == 2
    p2_lns = res_l1c.doc_spec.pages[1].text_lines
    p2_txt = [ln.text for ln in p2_lns]
    assert "LAYER1C RIDER BRAND BANNER" in p2_txt
    assert "2 OF 2" in p2_txt
    # Verify container ID, packages, and VGM land in DISTINCT horizontal columns (never one flat full-width string!)
    cid_ln = next(ln for ln in p2_lns if "MSCU1000007" in ln.text)
    pkg_ln = next(ln for ln in p2_lns if "100 CARTONS" in ln.text and ln.region_id == "rb_cargo")
    vgm_ln = next(ln for ln in p2_lns if "21500" in ln.text)
    assert cid_ln.x2 <= 0.30
    assert pkg_ln.x1 >= 0.27 and pkg_ln.x2 <= 0.44
    assert vgm_ln.x1 >= 0.72
    assert abs(cid_ln.y1 - pkg_ln.y1) < 0.005

    # Seed divisible by 7 (with >= 3 rider containers) -> emits 5-column tabular Container Manifest!
    res_man = execute_clerk_plan(geom_with_l1c_rider, multi_plan, multi_tgt, seed=7)
    assert res_man.page_count == 2
    man_txt = [ln.text for ln in res_man.doc_spec.pages[1].text_lines]
    assert any("CONTAINER" in t and ("MANIFEST" in t or "LIST" in t) for t in man_txt)
    assert "TOTAL: 4 CONTAINERS" in man_txt
    assert "PAGE 2 OF 2" in man_txt

    # 4. Final Gate-0 auditor rules: party country/phone/email, distinct issueDate cue, serviceMode, port swap, omitted seal
    strict_t = json.loads(json.dumps(target))
    strict_t["serviceMode"] = {
        "loadMode": "FULL_CONTAINER_LOAD",
        "originHandover": "CONTAINER_YARD",
        "destinationHandover": "DOOR",
    }
    strict_t["parties"]["shipper"]["country"] = "UNITED ARAB EMIRATES"
    strict_t["parties"]["shipper"]["addressLine"] = "PO BOX 4412, JEBEL ALI, UNITED ARAB EMIRATES"
    strict_t["parties"]["shipper"]["contactDetails"] = {
        "phoneNumbers": ["+971-4-8812345"],
        "emailAddresses": ["ops@example-shipper.test"],
    }
    strict_t["issueDate"] = "2026-08-15"
    strict_t["shippedOnBoardDate"] = "2026-08-12"

    # Build a blank where issue_place_date caption omits 'of' ("Place & Date Issue"), mimicking Layer 1C quirk
    quirk_blank = blank.model_copy(deep=True)
    for r in quirk_blank.regions:
        if r.semantic_role == "issue_place_date":
            r.caption = "Place & Date Issue"

    bad_strict = plan.model_copy(deep=True)
    # Abbreviate UAE, omit phone/email, swap POL & POD, omit serviceMode, omit DATE OF ISSUE cue, print bogus seal!
    for ce in bad_strict.cover_entries:
        if ce.region_id == "r_shipper":
            ce.lines = ["NORDIC TIMBER EXPORTS AB", "PO BOX 4412, JEBEL ALI, UAE"]
        elif ce.region_id == "r_pol":
            ce.lines = ["SAVANNAH, USA"]
        elif ce.region_id == "r_pod":
            ce.lines = ["GOTHENBURG, SWEDEN"]
    bad_strict.cargo_blocks[0].column_cells[2].lines.append("SHIPPED ON BOARD 12 AUG 2026")
    bad_strict.cargo_blocks[0].column_cells[2].lines.append("15 AUG 2026")
    bad_strict.cargo_blocks[0].column_cells[2].lines.append("SEAL: FAKE998877")
    rep_strict = audit_clerk_plan(bad_strict, quirk_blank, strict_t, allow_real_brands=False)
    scodes = {i.code for i in rep_strict.issues}
    assert "MISSING_SERVICE_MODE" in scodes
    assert "PORT_ROLE_SWAP" in scodes
    assert "MISSING_PARTY_COUNTRY" in scodes
    assert "MISSING_PARTY_PHONE" in scodes
    assert "MISSING_PARTY_EMAIL" in scodes
    assert "MISSING_ISSUE_DATE_CUE" in scodes
    assert "OMITTED_SEAL_PRINTED" in scodes

    # 5. Degenerate narrow date sliver (< 54pt) spills intact date to cargo overflow (never mangles word-by-word!)
    sliver_regions = tuple(
        BlankRegionGeom(
            region_id=r.region_id,
            semantic_role=r.semantic_role,
            box=(0.91, 0.81, 0.97, 0.90) if r.semantic_role == "issue_place_date" else r.box,
            borders=r.borders,
            caption_text="Place & Date Issue" if r.semantic_role == "issue_place_date" else r.caption_text,
            static_spans=r.static_spans,
            caption_bottom_y=r.caption_bottom_y,
            caption_right_x=r.caption_right_x,
            is_fillable=r.is_fillable,
            allows_inline_beside_caption=r.allows_inline_beside_caption,
        )
        for r in geom.regions
    )
    sliver_geom = BlankPageGeometry(
        page_id=geom.page_id,
        aspect_ratio=geom.aspect_ratio,
        form_style=geom.form_style,
        page_role=geom.page_role,
        regions=sliver_regions,
        cargo_region_id=geom.cargo_region_id,
        cargo_columns=geom.cargo_columns,
        freight_region_id=geom.freight_region_id,
        freight_columns=geom.freight_columns,
        page_width_pt=geom.page_width_pt,
    )
    res_sliver = execute_clerk_plan(sliver_geom, plan, strict_t, seed=9)
    sliver_txts = [ln.text for ln in res_sliver.doc_spec.pages[0].text_lines]
    assert any("DATE OF ISSUE:" in t and "14 AUG 2026" in t for t in sliver_txts)


def test_step1_audit_handoff_adapter_auditor_and_executor_fixes() -> None:
    """Verify all Step 1 cross-reference fixes: adapter freight/cargo/cap_right, auditor locality/column-swap/unit-family, executor zero-drop/page-counter."""
    blank, geom, target, plan = _sample_blank_and_target()

    # ------------------------------------------------------------------
    # 1. synthetic_adapter: freight_grid_owner, freight zero-depth guard,
    #    spanning cargo notice exclusion, and glyph-measured cap_right!
    # ------------------------------------------------------------------
    cargo_plan = TableColumnPlan(
        table_name="cargo",
        owner_x1=0.04,
        owner_x2=0.96,
        first_col_inset_norm=0.0,
        columns=(
            TableColumnSpec(0, "marks_and_container", "MARKS", 0.04, 0.24, "left", False, False),
            TableColumnSpec(1, "packages", "PKGS", 0.24, 0.36, "center", True, True),
            TableColumnSpec(2, "description", "DESCRIPTION", 0.36, 0.76, "left", True, True),
            TableColumnSpec(3, "gross_weight", "GROSS WT", 0.76, 0.96, "right", True, True),
        ),
    )
    freight_plan = TableColumnPlan(
        table_name="freight",
        owner_x1=0.04,
        owner_x2=0.56,
        first_col_inset_norm=0.0,
        columns=(
            TableColumnSpec(0, "charge_description", "CHARGES", 0.04, 0.24, "left", False, False),
            TableColumnSpec(1, "basis", "BASIS", 0.24, 0.34, "center", True, True),
            TableColumnSpec(2, "rate", "RATE", 0.34, 0.45, "right", True, True),
            TableColumnSpec(3, "prepaid", "PREPAID", 0.45, 0.56, "right", True, True),
        ),
    )
    cover_bp = RenderPageBlueprint(
        page_id="p_adapter_check",
        page_role="cover_bl",
        form_style="full_ruled",
        has_freight_grid=True,
        aspect_ratio=595.28 / 841.89,
        frame=(0.04, 0.04, 0.96, 0.96),
        regions=(
            RenderRegionSpec("r_bl", "bl_number", "key_value_box", (0.52, 0.04, 0.96, 0.085), (True, True, True, True)),
            RenderRegionSpec("r_cargo_hdr", "cargo_header", "cargo_header", (0.04, 0.36, 0.96, 0.40), (True, True, True, True)),
            RenderRegionSpec("r_cargo", "cargo_table", "cargo_table", (0.04, 0.40, 0.96, 0.72), (True, True, True, True)),
            # Secondary freight_panel precedes primary freight_table!
            RenderRegionSpec("r_fpanel", "freight_charges", "freight_panel", (0.56, 0.72, 0.96, 0.78), (True, True, True, True)),
            RenderRegionSpec("r_fgrid", "freight_charges", "freight_table", (0.04, 0.72, 0.56, 0.78), (True, True, True, True)),
        ),
        overlays=(),
        cargo_plan=cargo_plan,
        freight_plan=freight_plan,
    )
    pkt = MultiPagePacketBlueprint(
        packet_id="pkt_adapter_check",
        carrier=CARRIER_IDENTITIES[0],
        form_style="full_ruled",
        has_freight_grid=True,
        aspect_ratio=cover_bp.aspect_ratio,
        topology_mode="mode_a",
        cover=cover_bp,
    )
    l1c_blank_spec = VectorPageSpec(
        aspect_ratio=cover_bp.aspect_ratio,
        page_width_pt=595.28,
        rects=(
            VectorRect(0.04, 0.04, 0.96, 0.96, RegionBorders(top="thin", right="thin", bottom="thin", left="thin"), region_id="frame"),
        ),
        rules=(
            # Freight header divider at y=0.736 AND bottom border at y=0.780 (must pick 0.736, NEVER 0.780!)
            VectorRule(0.04, 0.736, 0.56, 0.736, weight="hairline"),
            VectorRule(0.04, 0.780, 0.56, 0.780, weight="thin"),
            VectorRule(0.24, 0.720, 0.24, 0.780, weight="hairline"),
            VectorRule(0.34, 0.720, 0.34, 0.780, weight="hairline"),
            VectorRule(0.45, 0.720, 0.45, 0.780, weight="hairline"),
        ),
        text_lines=(
            # Allocated box x2=0.95 spans whole box, but actual glyph width of "B/L NO." is tiny (~30pt)!
            VectorTextLine("B/L NO.", 0.525, 0.044, 0.950, 0.056, "Helvetica-Bold", 6.5, region_id="r_bl"),
            # Spanning notice across full cargo header MUST NOT pollute individual column titles!
            VectorTextLine("PARTICULARS FURNISHED BY SHIPPER - CARRIER NOT RESPONSIBLE", 0.05, 0.362, 0.95, 0.374, "Helvetica-Bold", 6.5, region_id="r_cargo_hdr"),
            VectorTextLine("MARKS", 0.045, 0.380, 0.235, 0.394, "Helvetica-Bold", 6.5, region_id="r_cargo_hdr"),
            VectorTextLine("PKGS", 0.245, 0.380, 0.355, 0.394, "Helvetica-Bold", 6.5, region_id="r_cargo_hdr"),
            VectorTextLine("DESCRIPTION", 0.365, 0.380, 0.755, 0.394, "Helvetica-Bold", 6.5, region_id="r_cargo_hdr"),
            VectorTextLine("GROSS WT", 0.765, 0.380, 0.955, 0.394, "Helvetica-Bold", 6.5, region_id="r_cargo_hdr"),
            VectorTextLine("CHARGES", 0.045, 0.722, 0.235, 0.733, "Helvetica-Bold", 6.0, region_id="r_fgrid"),
            VectorTextLine("BASIS", 0.245, 0.722, 0.335, 0.733, "Helvetica-Bold", 6.0, region_id="r_fgrid"),
            VectorTextLine("RATE", 0.345, 0.722, 0.445, 0.733, "Helvetica-Bold", 6.0, region_id="r_fgrid"),
            VectorTextLine("PREPAID", 0.455, 0.722, 0.555, 0.733, "Helvetica-Bold", 6.0, region_id="r_fgrid"),
        ),
        page_role="cover_bl",
    )
    ad_geom, ad_summary = build_synthetic_blank_from_layer1c(pkt, l1c_blank_spec, doc_type="BILL_OF_LADING")
    # True freight grid owner selected; secondary freight panel remains fillable!
    assert ad_geom.freight_region_id == "r_fgrid"
    fpanel_reg = next(r for r in ad_geom.regions if r.region_id == "r_fpanel")
    assert fpanel_reg.is_fillable is True
    # Positive freight usable depth (picked 0.736 divider, not 0.780 bottom rule!)
    fgrid_reg = next(r for r in ad_geom.regions if r.region_id == "r_fgrid")
    assert fgrid_reg.caption_bottom_y == pytest.approx(0.736, abs=1e-4)
    assert fgrid_reg.box[3] - fgrid_reg.caption_bottom_y >= 0.04
    assert len(ad_geom.freight_column_geoms) == 4
    assert len(ad_summary.freight_columns) == 4
    # Spanning cargo notice excluded from column titles!
    assert all("PARTICULARS" not in c.header_text.upper() for c in ad_geom.cargo_columns)
    # Glyph-measured cap_right unlocks inline placement beside "B/L NO."!
    bl_reg = next(r for r in ad_geom.regions if r.region_id == "r_bl")
    assert bl_reg.caption_right_x < 0.65
    assert bl_reg.allows_inline_beside_caption is True

    # ------------------------------------------------------------------
    # 2. auditor: CARGO_COLUMN_ROLE_MISMATCH, owner-local party checks,
    #    and family-bound / same-line measurement unit checks!
    # ------------------------------------------------------------------
    swap_p = plan.model_copy(deep=True)
    # Deliberate description <-> gross_weight column swap (bars.md:57)
    swap_p.cargo_blocks[0].column_cells[2].lines = ["14,250.50 KGS", "HS CODE: 848120"]
    swap_p.cargo_blocks[0].column_cells[3].lines = ["INDUSTRIAL HYDRAULIC VALVES AND PRECISION FITTINGS"]
    rep_swap = audit_clerk_plan(swap_p, blank, target, allow_real_brands=False)
    assert "CARGO_COLUMN_ROLE_MISMATCH" in {i.code for i in rep_swap.issues}

    # Owner-local country/phone/email check: Shipper has UAE + phone, Consignee omits both!
    loc_t = json.loads(json.dumps(target))
    loc_t["parties"]["shipper"]["country"] = "UNITED ARAB EMIRATES"
    loc_t["parties"]["shipper"]["addressLine"] = "JEBEL ALI FREE ZONE, UNITED ARAB EMIRATES"
    loc_t["parties"]["shipper"]["contactDetails"] = {"phoneNumbers": ["+971-4-5551234"]}
    loc_t["parties"]["consignee"]["country"] = "UNITED ARAB EMIRATES"
    loc_t["parties"]["consignee"]["addressLine"] = "AL QUOZ IND AREA 3, UNITED ARAB EMIRATES"
    loc_t["parties"]["consignee"]["contactDetails"] = {"phoneNumbers": ["+971-4-5551234"]}
    loc_p = plan.model_copy(deep=True)
    for ce in loc_p.cover_entries:
        if ce.region_id == "r_shipper":
            ce.lines = ["NORDIC TIMBER EXPORTS AB", "JEBEL ALI FREE ZONE, UNITED ARAB EMIRATES", "TEL: +971-4-5551234"]
        elif ce.region_id == "r_consignee":
            ce.lines = ["DELTA INDUSTRIAL SUPPLY LLC", "AL QUOZ IND AREA 3, UAE"]  # Missing verbatim country & phone locally!
    rep_loc = audit_clerk_plan(loc_p, blank, loc_t, allow_real_brands=False)
    assert any(i.code == "MISSING_PARTY_COUNTRY" and "consignee" in i.field_path for i in rep_loc.issues)
    assert any(i.code == "MISSING_PARTY_PHONE" and "consignee" in i.field_path for i in rep_loc.issues)

    # Family-bound / same-line unit check (handoff.md:69): pounds on gross line followed by KGS on next line!
    unit_t = json.loads(json.dumps(target))
    unit_t["goodsItemDetails"][0]["grossWeight"] = {"value": 14250.5, "unit": "kilogram"}
    unit_t["goodsItemDetails"][0]["volume"] = {"value": 42.35, "unit": "cubic_metre"}
    unit_blank = blank.model_copy(deep=True)
    for c in unit_blank.cargo_columns:
        if c.role_hint == "gross_weight":
            c.header_text = "GROSS WEIGHT (KGS)"  # Even with KGS header, explicit LBS on value line MUST fail!
    unit_p = plan.model_copy(deep=True)
    unit_p.cargo_blocks[0].column_cells[3].lines = ["14,250.50 LBS", "TARE 2,200.00 KGS"]
    rep_unit = audit_clerk_plan(unit_p, unit_blank, unit_t, allow_real_brands=False)
    assert "MISSING_MEASURE_UNIT" in {i.code for i in rep_unit.issues}

    # ------------------------------------------------------------------
    # 3. executor: zero-drop oversized 611-char rider clause, loud >24-sheet
    #    overflow error, narrow rider page counter, place_of_issue sliver,
    #    and multi-occurrence cover page_number slots!
    # ------------------------------------------------------------------
    long_clause = ("LONG MARITIME RIDER CLAUSE WORD " * 25).strip() + " TAIL_MARKER_999"
    assert len(long_clause) > 600
    long_p = plan.model_copy(deep=True)
    long_p.cargo_blocks.append(
        CargoBlock(
            record_type="clause",
            layout_mode="span_band",
            vertical_anchor="top_flow",
            span_col_start=0,
            span_col_end=4,
            span_lines=[long_clause] * 14,
        )
    )
    res_long = execute_clerk_plan(geom, long_p, target, seed=11)
    all_long_txt = " ".join(ln.text for pg in res_long.doc_spec.pages for ln in pg.text_lines)
    assert "TAIL_MARKER_999" in all_long_txt
    assert all_long_txt.count("TAIL_MARKER_999") == 14

    # >24-sheet overflow MUST fail loudly with RuntimeError (never silently drop trailing clauses!)
    huge_p = plan.model_copy(deep=True)
    huge_p.cargo_blocks.append(
        CargoBlock(
            record_type="clause",
            layout_mode="span_band",
            vertical_anchor="top_flow",
            span_col_start=0,
            span_col_end=4,
            span_lines=[f"CLAUSE_{i:04d} " + ("OVERFLOW TEST TEXT " * 28) for i in range(420)],
        )
    )
    with pytest.raises(RuntimeError, match="pagination"):
        execute_clerk_plan(geom, huge_p, target, seed=13)

    # Narrow 24pt rider page_number box steps down cleanly & passes horizontal ink bounds!
    narrow_pg_rider_spec = VectorPageSpec(
        aspect_ratio=geom.aspect_ratio,
        page_width_pt=geom.page_width_pt,
        rects=(VectorRect(0.04, 0.05, 0.96, 0.92, RegionBorders(top="thin", right="thin", bottom="thin", left="thin"), region_id="r_outer"),),
        rules=(),
        text_lines=(
            VectorTextLine("PAGE", 0.915, 0.054, 0.955, 0.064, "Helvetica-Bold", 5.5, region_id="rb_pg"),
        ),
        page_role="continuation_rider",
    )
    narrow_pg_rider_geom = BlankPageGeometry(
        page_id="rider_narrow_pg",
        aspect_ratio=geom.aspect_ratio,
        form_style="full_ruled",
        page_role="continuation_rider",
        regions=(
            BlankRegionGeom("rb_pg", "page_number", (0.915, 0.05, 0.955, 0.09), RegionBorders(), "PAGE", (), 0.064, 0.94, True, False),
            BlankRegionGeom("rb_cargo", "cargo_canvas", (0.04, 0.14, 0.96, 0.90), RegionBorders(), "", (), 0.14, 0.04, False, False),
        ),
        cargo_region_id="rb_cargo",
        cargo_columns=(BlankColumnGeom(0, 0.04, 0.96, "DESCRIPTION", "description", False),),
        freight_region_id=None,
        freight_columns=(),
        page_width_pt=geom.page_width_pt,
        prebuilt_blank_page=narrow_pg_rider_spec,
    )
    # Also test dual cover page_number slots + narrow place_of_issue sliver (< 54pt)!
    dual_pn_regions = list(geom.regions)
    dual_pn_regions.extend(
        [
            BlankRegionGeom("r_pg1", "page_number", (0.82, 0.04, 0.94, 0.065), RegionBorders(), "PAGE", (), 0.05, 0.86, True, True),
            BlankRegionGeom("r_pg2", "page_number", (0.82, 0.92, 0.94, 0.945), RegionBorders(), "PAGE", (), 0.93, 0.86, True, True),
            BlankRegionGeom("r_poi_sliver", "place_of_issue", (0.91, 0.82, 0.96, 0.89), RegionBorders(), "PLACE OF ISSUE", (), 0.835, 0.95, True, False),
        ]
    )
    dual_geom = BlankPageGeometry(
        page_id=geom.page_id,
        aspect_ratio=geom.aspect_ratio,
        form_style=geom.form_style,
        page_role=geom.page_role,
        regions=tuple(dual_pn_regions),
        cargo_region_id=geom.cargo_region_id,
        cargo_columns=geom.cargo_columns,
        freight_region_id=geom.freight_region_id,
        freight_columns=geom.freight_columns,
        page_width_pt=geom.page_width_pt,
        prebuilt_rider_geometries=(narrow_pg_rider_geom,),
    )
    dual_p = plan.model_copy(deep=True)
    dual_p.cover_entries.append(CellEntry(region_id="r_poi_sliver", lines=["GOTHENBURG, SWEDEN"]))
    dual_p.rider_plan = RiderPlan(
        disclosure_mode="rider_only",
        cover_container_indices=[],
        rider_container_indices=[0],
        cover_continuation_notice="CONTINUED ON RIDER",
    )
    res_dual = execute_clerk_plan(dual_geom, dual_p, target, seed=1)
    assert res_dual.page_count == 2
    validate_page_geometry(res_dual.doc_spec.pages[1], check_horizontal_ink_bounds=True)
    p0_pg_lines = [ln for ln in res_dual.doc_spec.pages[0].text_lines if ln.region_id in ("r_pg1", "r_pg2") and "1 OF 2" in ln.text]
    assert {ln.region_id for ln in p0_pg_lines} == {"r_pg1", "r_pg2"}
    p0_all_txts = [ln.text for ln in res_dual.doc_spec.pages[0].text_lines]
    assert any("PLACE OF ISSUE:" in t and "GOTHENBURG, SWEDEN" in t for t in p0_all_txts)
