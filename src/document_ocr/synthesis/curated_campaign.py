"""Full-scenario current-schema synthesis: plan, word, render and validate."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import random
import re
import time
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from document_ocr.atomic import atomic_publish_bytes, read_regular_file_bytes
from document_ocr.hashing import sha256_file
from document_ocr.labeling_agents.direct_grounding import order_consignment_candidates
from document_ocr.labeling_agents.target_normalization import normalize_target_casing
from document_ocr.synthesis.country_presentations import (
    DEFAULT_MANIFEST_SHA256,
    DEFAULT_REGISTRY_MANIFEST,
    CountryPresentationConfig,
)
from document_ocr.synthesis.country_presentations import (
    Registry as CountryPresentations,
)
from document_ocr.synthesis.curated import (
    CuratedSynthesisConfig,
    Runner,
    SourceContract,
    assign,
    digest,
    flat,
    interpolate,
    locate,
    save,
)
from document_ocr.synthesis.curated_auxiliary import (
    augment_auxiliary_blueprint,
    auxiliary_surfaces,
    load_auxiliary_contract,
    validate_identifier_privacy,
)
from document_ocr.synthesis.curated_casing import CasingPolicy, TargetCasing
from document_ocr.synthesis.curated_commodity_brief import commodity_brief
from document_ocr.synthesis.curated_contacts import (
    CONTACT_PROMPT,
    apply_contacts,
    contact_output_type,
    contact_parties,
    contact_prompt,
    contact_surfaces,
    unpack_contacts,
)
from document_ocr.synthesis.curated_contacts import (
    request_hash as contact_request_hash,
)
from document_ocr.synthesis.curated_countries import (
    bind_postal_country_alias_owners,
    prepare_country_rendering,
)
from document_ocr.synthesis.curated_descriptions import validate_description_regions
from document_ocr.synthesis.curated_dg_wording import dg_wording_context
from document_ocr.synthesis.curated_equipment import PrintedEquipmentMix
from document_ocr.synthesis.curated_equipment_aliases import (
    EquipmentAliasRegistry,
    apply_equipment_aliases,
)
from document_ocr.synthesis.curated_equipment_inventory import (
    compile_equipment_inventory,
    project_equipment_inventory,
    rebase_equipment_inventory_headers,
)
from document_ocr.synthesis.curated_handling import validate_rendered_handling
from document_ocr.synthesis.curated_hs import hs_digits
from document_ocr.synthesis.curated_identifiers import declared_identifier_values
from document_ocr.synthesis.curated_ownership import (
    apply_dependent_text,
    lexical_expression,
    load_owned_blueprint,
    ownership_surfaces,
)
from document_ocr.synthesis.curated_packaging import (
    compile_package_count_context,
    contained_packing_context,
    project_package_aliases_with_context,
    validate_contained_quantity_sampling,
)
from document_ocr.synthesis.curated_party_geography import (
    postal_field_geography_requirement,
    postal_geography_expression,
    validate_postal_component_identities,
)
from document_ocr.synthesis.curated_phones import (
    PhoneRenderingPolicy,
    prepare_phone_rendering,
    validate_phone_source_completeness,
)
from document_ocr.synthesis.curated_physical import (
    PhysicalRenderPlan,
    PhysicalSupport,
    prepare_physical_render,
    printed_tare_equipment_domain,
    project_nested_equipment_handling,
    validate_source_physical_requirements,
)
from document_ocr.synthesis.curated_private_contacts import (
    private_contact_contract,
    source_contact_parties,
    validate_private_person_coverage,
)
from document_ocr.synthesis.curated_product_references import (
    product_reference_baselines,
    product_reference_fields,
    product_references,
)
from document_ocr.synthesis.curated_publication import (
    publish_campaign,
    review_contract_hash,
    review_request_hash,
    review_runner_evidence,
)
from document_ocr.synthesis.curated_routes import validate_route_values
from document_ocr.synthesis.curated_sampling import (
    source_variant_counts,
    validate_instruction_inheritance,
)
from document_ocr.synthesis.curated_scenarios import (
    FilePin,
    GoodsIdentity,
    ScenarioCatalog,
    ScenarioLocation,
    ScenarioSamplingConfig,
    ShipmentScenario,
    SourceCapabilities,
    SourceLoadAccounting,
    _pin,
)
from document_ocr.synthesis.curated_templates import (
    SamplingBlueprint,
    render_sampling_blueprint,
    validate_postal_country_owner,
    wrap_owned_text,
)
from document_ocr.synthesis.curated_wording import (
    IDENTITY_KIND_REQUIREMENTS,
    POSTAL_CORRECTION_PROMPT,
    WORDING_PROMPT,
    RenderedReview,
    RenderedReviewRequest,
    WordingBatch,
    WordingField,
    WordingRequest,
    goods_wording_requirement,
    mass_in_kilograms,
    native_wording_prompt,
    normalize_wording_text,
    postal_geography_counts,
    rendered_review_prompt,
    repeated_goods_descriptions,
    review_output_type,
    unpack_review,
    unpack_wording,
    validate_postal_geography,
    validate_postal_identity,
    validate_wording,
    wording_output_type,
)
from document_ocr.synthesis.curated_wording_receipts import (
    validate_wording_receipt,
    wording_request_hash,
)
from document_ocr.synthesis.generators import (
    DeterministicStream,
    generate_container_number,
    generate_from_surface_pattern,
    surface_pattern,
)
from document_ocr.synthesis.package_aliases import PACKAGE_ALIASES, validate_package_alias_registry
from document_ocr.synthesis.package_presentations import (
    PackagePresentationPolicy,
    PackagePresentations,
)
from document_ocr.synthesis.package_registry import load_package_registry
from document_ocr.synthesis.template_compiler import contact_values
from document_ocr.synthesis.template_compiler.descendant import _number_to_words
from document_ocr.synthesis.vessel_lexical import vessel_name_fit_exclusion_reason


class AliasSamplingPolicy(BaseModel):
    """Independent reviewed wordings; absent policy preserves source rendering."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    equipment_registry: FilePin | None = None
    package_registry: FilePin
    package_mode: Literal["source", "registry"] = "source"
    presentations: PackagePresentationPolicy | None = None

    @model_validator(mode="after")
    def counted_package_registry(self):
        if self.package_registry.records is None:
            raise ValueError("alias package registry requires an explicit entry count")
        return self


def party_path(path: str) -> str | None:
    match = re.match(r"documentPatch\.parties\.[^.]+", path)
    return match[0] if match else None


def related_actor_contexts(blueprint: SamplingBlueprint) -> dict[str, dict]:
    """Certify separately generated actors without inventing extraction roles."""
    declarations = blueprint.ownership_data.get("related_actors", {})
    if not isinstance(declarations, dict):
        raise ValueError("related actors require a variable-to-context mapping")
    if not declarations:
        return declarations
    variables = {v.key: v for v in blueprint.contract.variables}
    leaves = flat(blueprint.target)
    for key, declaration in declarations.items():
        context_party = declaration.get("context_party") if isinstance(declaration, dict) else None
        context_carrier = (
            declaration.get("context_carrier") if isinstance(declaration, dict) else None
        )
        if (
            key not in variables
            or variables[key].kind not in {"name", "postal"}
            or not isinstance(declaration, dict)
            or "relationship" not in declaration
            or (context_party is None) == (context_carrier is None)
            or set(declaration) - {"context_party", "context_carrier", "relationship", "location"}
            or declaration["relationship"]
            not in {
                "on_behalf",
                "care_of",
                "account_of",
                "agent_for",
                "invoice_party",
                "exporter",
                "manufacturer",
                "via",
                "shipping_mark",
            }
        ):
            raise ValueError("related actor requires a known lexical key and explicit relationship")
        role = context_party
        if context_carrier is not None:
            if (
                set(declaration) != {"context_carrier", "relationship"}
                or declaration["relationship"] != "agent_for"
                or variables[key].kind != "name"
                or blueprint.ownership_data.get("identity_kinds", {}).get(key) != "organization"
                or not isinstance(context_carrier, dict)
                or set(context_carrier) != {"binding", "source_name"}
                or not all(
                    isinstance(context_carrier[field], str) and context_carrier[field].strip()
                    for field in ("binding", "source_name")
                )
            ):
                raise ValueError(
                    "carrier-related actor requires one organization name acting for a "
                    "source-certified fixed carrier"
                )
            carrier_binding = blueprint.historical_bindings.get(context_carrier["binding"])
            if (
                carrier_binding is None
                or carrier_binding.get("render_mode") != "carrier_static"
                or carrier_binding.get("value_kind") != "organization"
                or carrier_binding.get("target_paths") != ["documentPatch.parties.carrier.name"]
                or not carrier_binding.get("occurrences")
                or {occurrence.get("source_text") for occurrence in carrier_binding["occurrences"]}
                != {context_carrier["source_name"]}
            ):
                raise ValueError(
                    "related actor carrier context is not a source-certified fixed carrier"
                )
            expected = len(carrier_binding["occurrences"])
            if (
                len(re.findall(re.escape(context_carrier["source_name"]), blueprint.source))
                != expected
            ):
                raise ValueError("related actor fixed carrier source occurrence count differs")
            role = None
        if "location" in declaration:
            location = ScenarioLocation.model_validate(declaration["location"])
            if not all(value.strip() for value in location.model_dump().values()) or not re.search(
                r"(?<!\w)" + re.escape(location.country) + r"(?!\w)", blueprint.source, re.I
            ):
                raise ValueError("related actor location requires printed source country evidence")
        if context_party is not None:
            role = context_party
            if (
                not isinstance(role, str)
                or party_path(role + ".name") != role
                or not any(path.startswith(role + ".") for path in leaves)
            ):
                raise ValueError("related actor context must name a present concrete party")
            if any(
                binding.path == role + ".name" and "{" + key + "}" in binding.expression
                for binding in blueprint.contract.targets
            ):
                raise ValueError("related actor cannot be concatenated into its context party name")
        variable = variables[key]
        if variable.kind == "name":
            pattern = (
                r"(?<!\w)"
                + r"\s+".join(re.escape(token) for token in variable.value.split())
                + r"(?!\w)"
            )
            owned = [locate(blueprint.source, occurrence) for occurrence in variable.occurrences]
            for match in re.finditer(pattern, blueprint.source, re.I):
                start = len(blueprint.source[: match.start()].encode())
                end = len(blueprint.source[: match.end()].encode())
                if not any(a <= start and end <= b for a, b in owned):
                    raise ValueError(
                        f"related actor has an unowned repeated source identity: {key}"
                    )
    return declarations


def validate_lexical_owners(blueprint: SamplingBlueprint) -> None:
    """Every lexical target needs a mutable owner of its semantic kind."""
    kinds = {variable.key: variable.kind for variable in blueprint.contract.variables}
    generated = {
        binding.path: {
            kinds[key]
            for key in re.findall(r"\{([a-z][a-z0-9_]*)\}", binding.expression)
            if key in kinds
        }
        for binding in blueprint.contract.targets
    }
    missing = []
    for path in flat(blueprint.target):
        expected = None
        if path.endswith(".addressLine"):
            expected = "postal"
        elif path.endswith(".description"):
            expected = "product"
        elif ".parties." in path and path.endswith(".name"):
            expected = "name"
        if expected is not None and expected not in generated.get(path, set()):
            missing.append(path)
    if missing:
        raise ValueError(f"lexical targets lack mutable source wording owners: {sorted(missing)}")
    related_actor_contexts(blueprint)
    private_contact_contract(blueprint)
    product_references(blueprint)


def certified_identity_kinds(blueprint: SamplingBlueprint) -> dict[str, str]:
    """Read explicit source declarations, never infer identity shape from wording."""
    declarations = blueprint.ownership_data.get("identity_kinds", {})
    name_keys = {v.key for v in blueprint.contract.variables if v.kind == "name"}
    if not isinstance(declarations, dict) or (
        set(declarations) - name_keys
        or any(
            not isinstance(kind, str) or kind not in IDENTITY_KIND_REQUIREMENTS
            for kind in declarations.values()
        )
    ):
        raise ValueError("identity kinds require known name keys and explicit supported meanings")
    return declarations


def identity_review_context(blueprint: SamplingBlueprint, values: dict[str, str]) -> str:
    """Expose certified component meaning and actual generated text to review."""
    declarations = certified_identity_kinds(blueprint)
    related = related_actor_contexts(blueprint)
    people = private_contact_contract(blueprint).get("names", {})
    if not declarations and not related and not people:
        return ""
    components = []
    for key, kind in declarations.items():
        paths = [
            binding.path
            for binding in blueprint.contract.targets
            if "{" + key + "}" in binding.expression
        ]
        if not paths and key in related:
            actor = related[key]
            context = actor.get("context_party")
            if context is None:
                context = "fixed public carrier " + actor["context_carrier"]["source_name"]
            paths = [f"related {actor['relationship']} actor for {context}"]
        if not paths and key in people:
            paths = [f"source-only {people[key]['role']}"]
        if not paths or key not in values:
            raise ValueError("certified identity review requires owned generated components")
        components.append(
            f"{', '.join(paths)} ({kind}): {IDENTITY_KIND_REQUIREMENTS[kind]}\n"
            f"Generated component:\n{values[key]}"
        )
    context = (
        "\nSOURCE-CERTIFIED IDENTITY COMPONENTS\n" + "\n\n".join(components) if components else ""
    )
    variables = {v.key: v for v in blueprint.contract.variables}
    relationships = []
    for key, actor in related.items():
        if key not in values:
            raise ValueError("related actor review requires its generated component")
        paths = [
            binding.path
            for binding in blueprint.contract.targets
            if "{" + key + "}" in binding.expression
        ]
        ownership = ", ".join(paths) if paths else "source-only context; no extraction-party field"
        context = actor.get("context_party")
        if context is None:
            context = "fixed public carrier " + actor["context_carrier"]["source_name"]
        relationships.append(
            f"{actor['relationship']} with {context}: {ownership}\n"
            f"Reviewed source meaning: {variables[key].meaning}\n"
            f"Generated {variables[key].kind}:\n{values[key]}"
        )
    if relationships:
        context += (
            "\nSOURCE-CERTIFIED RELATED ACTOR OWNERSHIP\n"
            "The primary target represents A only. Independently named B is relationship "
            "context, not an omitted second party role. Source-only postal context must "
            "not be transferred into A's address merely because it follows B in the "
            "same printed box. Explicit care-of recipient routing stays in the address.\n"
            + "\n\n".join(relationships)
        )
    return context


def apply_replacements(target: dict, replacements: dict) -> dict:
    result = deepcopy(target)
    for path, value in replacements.items():
        assign(result, path, deepcopy(value))
    return result


_DOCUMENT_IDENTIFIER_SUFFIXES = (
    ".billOfLadingNumber",
    ".masterBillOfLadingNumber",
    ".originalBillOfLadingNumber",
    ".voyageNumber",
)


def shifted_public_date(value: str, stream: DeterministicStream) -> str:
    """Use one shipment-wide date offset for all printed date occurrences."""
    shift = timedelta(days=30 + stream.derive("date-shift").randbelow(730))
    return (date.fromisoformat(value) + shift).isoformat()


def sample_vessel_name(
    candidates: tuple[str, ...],
    stream: DeterministicStream,
    *,
    digit_suffix_probability: float = 0.0,
) -> str:
    """Deterministically sample a vessel name with optional real-world digit suffix."""

    chosen = candidates[stream.derive("vessel-name").randbelow(len(candidates))]
    if (
        digit_suffix_probability > 0.0
        and not any(ch.isdigit() for ch in chosen)
        and not re.search(r"\b(?:I|II|III|IV|V|VI|VII|VIII|IX|X)\b$", chosen)
        and (
            stream.derive("vessel-digit-suffix").randbelow(10_000) / 10_000.0
            < digit_suffix_probability
        )
    ):
        suffix_digit = 2 + stream.derive("vessel-digit-value").randbelow(8)
        chosen = f"{chosen} {suffix_digit}"
    return chosen


def public_identity_updates(
    target: dict, scenario: ShipmentScenario, stream: DeterministicStream
) -> dict:
    """Generate identifiers and contacts once, preserving repeated identities."""
    result = deepcopy(target)
    leaves = flat(result)
    identities = {}
    date_paths = [p for p in leaves if p.endswith((".issueDate", ".shippedOnBoardDate"))]
    for path, old in leaves.items():
        value = old
        if path in date_paths:
            value = shifted_public_date(old, stream)
        elif path.endswith(".equipmentIdentifier"):
            identity = ("container", old)
            if identity not in identities:
                identities[identity] = generate_container_number(
                    owner_and_category=old[:4], stream=stream.derive(old), excluded={old}
                )
            value = identities[identity]
        elif path.endswith(_DOCUMENT_IDENTIFIER_SUFFIXES) or ".sealNumbers[" in path:
            identity = ("identifier", old)
            if identity not in identities:
                identities[identity] = generate_from_surface_pattern(
                    pattern=surface_pattern(old),
                    stream=stream.derive(old),
                    additional_excluded=old,
                )
            value = identities[identity]
        elif ".contactDetails." in path:
            role = party_path(path)
            if role not in scenario.party_localities:
                raise ValueError(f"contact has no sampled party locality: {path}")
            geo = scenario.party_localities[role]
            identity = (path.rsplit(".", 1)[-1].split("[")[0], old, geo.country_code)
            if identity not in identities:
                channel = stream.derive(repr(identity))
                if ".phoneNumbers[" in path or path.endswith(".faxNumber"):
                    generator = (
                        contact_values.fax if path.endswith(".faxNumber") else contact_values.phone
                    )
                    identities[identity] = generator(channel, country_code=geo.country_code)
                elif ".emailAddresses[" in path or ".websiteUrls[" in path:
                    # Company-conditioned wording runs after company names exist.
                    continue
                elif path.endswith(".contactName"):
                    # Contact names are language; they join the wording request.
                    continue
                else:
                    raise ValueError(f"unsupported contact field: {path}")
            value = identities[identity]
        if value != old:
            assign(result, path, value)
    return result


def contact_wording_fields(
    blueprint: SamplingBlueprint, scenario: ShipmentScenario
) -> dict[str, tuple[WordingField, tuple[str, ...]]]:
    """Share a person's generated name across the same printed party identity."""
    grouped: dict[str, tuple[WordingField, list[str]]] = {}
    lexical_paths = {
        b.path
        for b in blueprint.contract.targets
        if any(
            v.kind == "name" and "{" + v.key + "}" in b.expression
            for v in blueprint.contract.variables
        )
    }
    for path, old in flat(blueprint.target).items():
        if not path.endswith(".contactName") or path in lexical_paths:
            continue
        geo = scenario.party_localities[party_path(path)]
        key = "contact_" + digest([old, geo.country_code])[:12]
        if key not in grouped:
            count = len(old.split(";"))
            field = WordingField(
                key,
                "contact name",
                old,
                f"Generate {count} new fictional contact name(s) appropriate to {geo.country}. "
                "Separate multiple people with '; '.",
            )
            grouped[key] = (field, [])
        grouped[key][1].append(path)
    return {key: (field, tuple(paths)) for key, (field, paths) in grouped.items()}


def host_product_wording(
    blueprint: SamplingBlueprint, scenario: ShipmentScenario
) -> dict[str, str]:
    """Retain the existing non-DG whole-unit policy; all DG prose is model-owned."""
    if scenario.provenance.get("capabilities", {}).get("family") in {
        "dg_chemical",
        "dg_vehicle",
    } or any(goods.get("dangerousGoods") for goods in scenario.cargo.get("goodsItemDetails", [])):
        return {}
    if scenario.provenance.get("physicalProfile") not in {
        "source_whole_units",
        "reviewed_whole_units",
    }:
        return {}
    keys = [v.key for v in blueprint.contract.variables if v.kind == "product"]
    if len(keys) != 1 or len(scenario.goods_identities) != 1:
        raise ValueError("exact product wording requires one certified commodity region")
    return {keys[0]: scenario.goods_identities[0].phrase.upper()}


def wording_request(
    blueprint: SamplingBlueprint,
    scenario: ShipmentScenario,
    sample_id: str,
    *,
    goods_only: bool = False,
    physical_plan: PhysicalRenderPlan | None = None,
) -> WordingRequest:
    bindings = blueprint.contract.targets
    target_paths = flat(blueprint.target)
    identity_kinds = certified_identity_kinds(blueprint)
    related_actors = related_actor_contexts(blueprint)
    people = private_contact_contract(blueprint).get("names", {})
    postal_country_owners: dict[str, set[str]] = {}
    for region in () if goods_only else blueprint.regions:
        if region.kind != "postal" or region.curated_key is None:
            continue
        for path in region.target_paths:
            if path.endswith(".country") and (owner := party_path(path)) is not None:
                postal_country_owners.setdefault(region.curated_key, set()).add(owner)
    identities = list(scenario.goods_identities)
    product_hs = blueprint.ownership_data.get("product_hs_indices", {})
    if product_hs:
        product_variables = {v.key for v in blueprint.contract.variables if v.kind == "product"}
        if (
            not isinstance(product_hs, dict)
            or set(product_hs) != product_variables
            or any(
                type(index) is not int or not 0 <= index < len(identities)
                for index in product_hs.values()
            )
        ):
            raise ValueError(
                "reviewed product/HS ownership must cover every product with a sampled identity"
            )
    product_keys = {v.key for v in blueprint.contract.variables if v.kind == "product"}
    product_groups = [
        binding
        for binding in bindings
        if binding.path.endswith(".description")
        and product_keys.intersection(re.findall(r"\{([a-z][a-z0-9_]*)\}", binding.expression))
    ]
    covered = {
        key
        for binding in product_groups
        for key in re.findall(r"\{([a-z][a-z0-9_]*)\}", binding.expression)
        if key in product_keys
    }
    if covered != product_keys:
        raise ValueError("product regions require explicit description target ownership")
    dangerous_goods = any(
        goods.get("dangerousGoods") for goods in scenario.cargo.get("goodsItemDetails", [])
    )
    if dangerous_goods:
        source_values = {variable.key: variable.value for variable in blueprint.contract.variables}
        source_targets = flat(blueprint.target)
        for binding in product_groups:
            if " ".join(interpolate(binding.expression, source_values).split()).upper() != (
                " ".join(source_targets[binding.path].split()).upper()
            ):
                raise ValueError("DG description assembly differs from its approved source block")
    host_products = host_product_wording(blueprint, scenario)
    source_word_count = sum(
        len(variable.occurrences[0].text.split())
        for variable in blueprint.contract.variables
        if variable.kind == "product" and variable.key not in host_products
    )
    fields = []
    for variable in blueprint.contract.variables:
        if variable.kind not in {"name", "postal", "product"}:
            continue
        if goods_only and variable.kind != "product":
            continue
        if variable.key in host_products:
            continue
        owners = [b for b in bindings if "{" + variable.key + "}" in b.expression]
        roles = sorted({p for binding in owners if (p := party_path(binding.path)) is not None})
        if variable.key in people:
            role = people[variable.key]["role"] + " name"
            requirement = (
                "New fictional personal name only, matching the example's name structure. "
                "This person is source-only context, not an extraction party. Preserve the "
                "surrounding public company and signing/declaration wording."
            )
        elif variable.key in related_actors:
            actor = related_actors[variable.key]
            context = actor.get("context_party")
            if context is None:
                context = "fixed public carrier " + actor["context_carrier"]["source_name"]
            role = f"{context} related {actor['relationship']} {variable.kind}"
            requirement = (
                f"Separate fictional actor in the printed {actor['relationship']} relationship "
                f"with {context}. This is not an additional extraction-party "
                "function and must not be merged into that party's legal name. "
            )
            if variable.kind == "name":
                requirement += (
                    "Generate one distinct identity only, matching the example's legal/trading "
                    "or personal identity structure; exclude postal, contact and relationship "
                    "framing. Independently owned repeated occurrences reuse this identity."
                )
                assembled_names = sorted(
                    binding.expression
                    for binding in owners
                    if binding.path.endswith(".name")
                    and binding.expression.strip() != "{" + variable.key + "}"
                )
                if assembled_names:
                    requirement += (
                        f" Reviewed identity component scope: {variable.meaning}. "
                        "The template assembles the complete name as "
                        + json.dumps(assembled_names)
                        + ". Generate this variable's identity core only; do not repeat "
                        "legal suffixes or other fixed wording outside its placeholder."
                    )
            else:
                geo = (
                    ScenarioLocation.model_validate(actor["location"])
                    if "location" in actor
                    else scenario.party_localities[actor["context_party"]]
                )
                requirement += (
                    f"Generate postal components only in {geo.name}, {geo.country} "
                    f"({geo.country_code}), matching the example's address hierarchy. "
                    "Exclude names, contacts, tax data and relationship framing."
                )
                requirement += f" Reviewed component scope: {variable.meaning}"
        elif roles:
            identity_roles = roles
            direct_roles = set()
            if variable.kind == "name":
                direct_roles = {
                    role
                    for binding in owners
                    if binding.path.endswith(".name")
                    and binding.expression.strip() == "{" + variable.key + "}"
                    and (role := party_path(binding.path)) is not None
                }
                # A repeated legal identity uses its directly owned party's
                # locality, even when another role references the same identity.
                if len(direct_roles) == 1:
                    identity_roles = sorted(direct_roles)
            locations = {scenario.party_localities[p].model_dump_json() for p in identity_roles}
            shared_identity = variable.kind == "name" and len(direct_roles) > 1
            if len(locations) != 1 and not shared_identity:
                raise ValueError(
                    f"shared party region has conflicting sampled geography: {variable.key}"
                )
            geo = scenario.party_localities[identity_roles[0]]
            requirement = f"New party in {geo.name}, {geo.country} ({geo.country_code})."
            if shared_identity and len(locations) > 1:
                offices = sorted(
                    {
                        f"{scenario.party_localities[p].name}, "
                        f"{scenario.party_localities[p].country}"
                        for p in identity_roles
                    }
                )
                requirement = (
                    "One new fictional identity shared by these party roles, "
                    "with offices in " + "; ".join(offices) + "."
                )
            if variable.kind == "postal":
                requirement = (
                    f"One postal component for a party in {geo.name}, "
                    f"{geo.country} ({geo.country_code}). "
                    "Match the source component hierarchy and approximate line span. "
                    "Postal text only: exclude identity, tax/registration, contacts and captions. "
                    "POSTAL ASSEMBLY owns geography once for the complete address, "
                    "not once per component. Choose street/site names without locality/country "
                    "duplication."
                )
                if country_roles := postal_country_owners.get(variable.key):
                    countries = {scenario.party_localities[p].country for p in country_roles}
                    if len(countries) != 1:
                        raise ValueError("shared postal country owner has conflicting geography")
                    country = countries.pop()
                    country_bindings = [
                        binding
                        for binding in owners
                        if binding.path.endswith(".country")
                        and party_path(binding.path) is not None
                    ]
                    if country_bindings and all(
                        binding.expression.strip() == "{" + variable.key + "}"
                        for binding in country_bindings
                    ):
                        requirement = (
                            "Country name only, not a complete postal address. "
                            f"Output only {country}. Do not include a city/locality, street, "
                            "district, building, postcode, company, contacts or captions. "
                            "Address details belong in other requested postal components."
                        )
                    requirement += (
                        f" Certified country owner: {country} once, with the supplied spelling."
                    )
            else:
                requirement += (
                    " New identity only. Exclude postal, tax/registration and "
                    "contact/manager/agent statements."
                )
                if variable.key not in identity_kinds:
                    requirement += (
                        " Match the example's legal/trading or personal identity structure. "
                        "An uncaptioned proprietor stays uncaptioned."
                    )
                if identity_roles != roles:
                    requirement += (
                        f" Its complete identity belongs to {identity_roles[0]}; "
                        "reuse it unchanged in its other explicitly owned occurrences."
                    )
            role = ", ".join(roles) + " " + variable.kind
        elif (
            variable.kind == "name"
            and owners
            and all(
                re.fullmatch(
                    r"documentPatch\.goodsItemDetails\[\d+\]\.handlingInstructions\[\d+\]",
                    binding.path,
                )
                for binding in owners
            )
        ):
            role = "named identity within a handling instruction"
            requirement = (
                "Generate only the fictional identity component owned by this field, "
                "matching the example's style and approximate length. The surrounding "
                "handling instruction is rendered separately. Do not emit the instruction, "
                "a locality, an address or a field caption. This identity is not an "
                "extraction party; do not invent a relationship to a sampled party. "
                f"Reviewed identity scope: {variable.meaning}"
            )
        elif variable.kind == "product":
            requirement = goods_wording_requirement(source_word_count)
            if variable.key in product_hs:
                identity = identities[product_hs[variable.key]]
                requirement += (
                    f" This source passage is explicitly paired with sampled HS {identity.hs6}: "
                    f"{identity.phrase}. Describe this identity here, not another product "
                    "from the shipment. Other passages may share this identity. The host owns "
                    "the adjacent printed code; do not include that code in product wording."
                )
            if dangerous_goods:
                from document_ocr.synthesis.curated_dg_wording import regulatory_facts

                dg_facts = regulatory_facts(scenario)
                if len(dg_facts) > 1 and variable.dg_indices is None:
                    raise ValueError(
                        "multi-DG product wording requires an explicit declaration owner"
                    )
                if variable.dg_indices is not None:
                    if len(set(variable.dg_indices)) != len(variable.dg_indices) or any(
                        type(index) is not int or not 0 <= index < len(dg_facts)
                        for index in variable.dg_indices
                    ):
                        raise ValueError(
                            "product wording DG owner is outside the sampled declarations"
                        )
                    requirement += (
                        " This passage owns DG declaration indices "
                        + str(variable.dg_indices)
                        + " only: "
                        + yaml.safe_dump(
                            [dg_facts[index] for index in variable.dg_indices], sort_keys=False
                        )
                        + " Do not substitute or combine another declaration's product here."
                    )
                requirement += (
                    " Use the declared package counts from context when the example states "
                    "quantities at that same package level. Regulatory declarations and "
                    "shipment-total mass captions belong to their separate owned regions."
                )
            role = "goods description"
        else:
            raise ValueError(f"lexical region has no current owner: {variable.key}")
        if variable.kind == "postal" and roles:
            hints = set()
            for binding in owners:
                if not binding.path.endswith(".addressLine"):
                    continue
                owner_role = party_path(binding.path)
                location = scenario.party_localities[owner_role]
                hint = postal_field_geography_requirement(
                    blueprint.contract,
                    lexical_expression(blueprint, binding, scenario),
                    variable.key,
                    locality=location.name,
                    country=location.country,
                    country_code=location.country_code,
                    country_labelled=owner_role + ".country" in target_paths,
                    country_owner_keys={
                        key
                        for key, country_roles in postal_country_owners.items()
                        if owner_role in country_roles
                    },
                )
                if hint:
                    hints.add(hint)
            requirement += "".join(sorted(hints))
        fields.append(
            WordingField(
                variable.key,
                role,
                variable.occurrences[0].text,
                requirement,
                identity_kinds.get(variable.key),
            )
        )
    fields.extend(
        product_reference_fields(blueprint, description_fields=fields, host_products=host_products)
    )
    if not goods_only:
        fields.extend(field for field, _ in contact_wording_fields(blueprint, scenario).values())
    loading = scenario.route_locations.get("portOfLoading", scenario.origin)
    context = (
        f"Loading: {loading.name}, {loading.country}. "
        f"Discharge: {scenario.destination.name}, {scenario.destination.country}."
    )
    if via := scenario.route_locations.get("transshipmentPort"):
        context += f"\nPrinted transshipment location: {via.name}, {via.country}."
    generated_products = product_keys - host_products.keys()
    profile = scenario.provenance.get("registryLoadProfile")
    if generated_products:
        context += "\n" + commodity_brief(
            identities,
            physical_form=profile["form"]
            if profile
            else scenario.provenance.get("commodityPhysicalForm"),
        )
        context += "\nSampled commodity HS6 references: " + ", ".join(
            identity.hs6 for identity in identities
        )
        context += (
            "\nGenerate requested regions as one coherent commercial description: a "
            "concise commodity identity, a specification passage, or a product list, matching "
            "the source's descriptive depth. Represent every sampled identity at that level "
            "of detail. Classification references are contextual alternatives; required "
            "product facts and physical form govern the description. Exact HS-to-product "
            "classification is not the wording objective. "
            "Repeated uses share one value; output final commercial wording only. "
            "Schema instructions are context, never product text."
        )
        for binding in product_groups:
            context += (
                "\nSOURCE DESCRIPTION ASSEMBLY "
                "(presentation example; fixed text is replaced by host, not requested wording) "
                f"{binding.path}: {binding.expression}"
            )
    cargo = physical_plan.target["documentPatch"] if physical_plan else scenario.cargo
    physical = {
        "goods": [
            {
                "packageCategories": [
                    package["typeCategory"]
                    for package in item.get("numberAndTypeOfPackages", [])
                    if "typeCategory" in package
                ],
                **(
                    {
                        "packageTypeDescriptions": [
                            package["typeOfPackages"]
                            for package in item.get("numberAndTypeOfPackages", [])
                            if "typeOfPackages" in package
                        ]
                    }
                    if any(
                        "typeOfPackages" in package
                        for package in item.get("numberAndTypeOfPackages", [])
                    )
                    else {}
                ),
            }
            for item in cargo.get("goodsItemDetails", [])
        ],
        "equipmentCategories": [
            dict(zip(("sizeCategory", "typeCategory"), pair, strict=True))
            for pair in sorted(
                {
                    (item.get("sizeCategory"), item.get("typeCategory"))
                    for item in cargo.get("containerInformation", [])
                },
                key=lambda pair: tuple(value or "" for value in pair),
            )
        ],
    }
    if contents := contained_packing_context(blueprint, {"documentPatch": cargo}):
        physical["containedPackageWordings"] = sorted(
            {item["printed_contained_unit"] for item in contents}
        )
    context += (
        "\nTRANSPORT COMPATIBILITY (categories only; accounting is host-rendered)\n"
        + yaml.safe_dump(physical, sort_keys=False, allow_unicode=True)
    )
    if profile:
        context += (
            "\nPRESENTATION CONTEXT\nDeclared transport unit: "
            + profile["package_category"].removeprefix("PACKAGE_").replace("_", " ")
            + ". The host prints packing counts, package fills and shipment weights separately. "
            "Product wording contains commodity identity and specifications, without standalone "
            "shipment totals or a conflicting inner-package presentation."
        )
    if thermal := scenario.provenance.get("thermalCommodityContext"):
        # Product identities already own their cold-chain form. Numeric carriage
        # settings are host facts, not product prose to regenerate.
        context += "\nREQUIRED COLD-CHAIN PRODUCT FORM\n" + yaml.safe_dump(
            {"profile": thermal["profile"], "productForm": thermal["productForm"]},
            sort_keys=False,
            allow_unicode=True,
        )
        if generated_products:
            context += (
                "Describe the sampled commodity in its stated chilled/frozen/fresh form. "
                "The source description illustrates presentation, not the product to preserve. "
                "Where an observed produce extension supplies a description, retain that "
                "commodity's form. Temperature and ventilation are rendered separately."
            )
    if generated_products and any(
        goods.get("dangerousGoods") for goods in scenario.cargo.get("goodsItemDetails", [])
    ):
        context += dg_wording_context(scenario, cargo=cargo)
    postal_keys = {field.key for field in fields if " postal" in field.role}
    if not goods_only and postal_keys:
        context += "\n" + postal_assembly_context(
            blueprint, scenario, blueprint.target, postal_keys
        )
    groups = tuple(
        group
        for b in product_groups
        if (
            group := tuple(
                key
                for key in re.findall(r"\{([a-z][a-z0-9_]*)\}", b.expression)
                if key in product_keys and key not in host_products
            )
        )
    )
    goods = cargo.get("goodsItemDetails", [])
    gross = goods[0].get("grossWeight") if len(goods) == 1 else None
    if physical_plan:
        measure = physical_plan.receipt["measures"].get("grossWeight")
        gross = (
            {"value": measure["total"], "unit": measure["unit"]}
            if measure and measure["method"] != "source_zero_unasserted"
            else None
        )
    return WordingRequest(
        sample_id,
        context,
        tuple(fields),
        groups,
        mass_in_kilograms(gross["value"], gross["unit"]) if gross is not None else None,
    )


def host_variable_values(
    blueprint: SamplingBlueprint, target: dict, stream: DeterministicStream
) -> dict[str, str]:
    """Share host-generated identifiers across public targets and auxiliary print."""
    before, after = flat(blueprint.target), flat(target)
    identities = {
        str(old): str(after[path])
        for path, old in before.items()
        if path in after
        and old != after[path]
        and (
            path.endswith((*_DOCUMENT_IDENTIFIER_SUFFIXES, ".equipmentIdentifier"))
            or ".sealNumbers[" in path
        )
    }
    result = {}
    declared, _ = declared_identifier_values(blueprint, stream)
    for variable in blueprint.contract.variables:
        if variable.kind not in {"identifier", "container"}:
            continue
        if variable.key in declared:
            result[variable.key] = declared[variable.key]
            continue
        old = variable.value
        if old not in identities:
            if variable.kind == "container":
                identities[old] = generate_container_number(
                    owner_and_category=old[:4], stream=stream.derive(old), excluded={old}
                )
            else:
                identities[old] = generate_from_surface_pattern(
                    pattern=surface_pattern(old),
                    stream=stream.derive(old),
                    additional_excluded=old,
                )
        result[variable.key] = identities[old]
    return result


def assemble_lexical_target(
    blueprint: SamplingBlueprint,
    target: dict,
    wording: dict[str, str],
    scenario: ShipmentScenario,
    host_values: dict[str, str] | None = None,
    *,
    target_casing: TargetCasing = "uppercase",
    goods_only: bool = False,
) -> dict:
    result = deepcopy(target)
    values = {v.key: v.value for v in blueprint.contract.variables}
    values.update(host_values or {})
    values.update({k: " ".join(v.split()) for k, v in wording.items()})
    leaves = flat(result)
    for binding in blueprint.contract.targets:
        if not isinstance(leaves[binding.path], str) or not any(
            "{" + key + "}" in binding.expression for key in {*wording, *(host_values or {})}
        ):
            continue
        expression = lexical_expression(blueprint, binding, scenario)
        text = interpolate(expression, values)
        assign(result, binding.path, " ".join(text.split()))
    for key, (_, paths) in (
        {} if goods_only else contact_wording_fields(blueprint, scenario)
    ).items():
        for path in paths:
            assign(result, path, " ".join(wording[key].split()))
    result = apply_dependent_text(blueprint, result, phase="wording")
    if target_casing == "uppercase":
        return normalize_target_casing(result)[0]
    if target_casing != "preserve":
        raise ValueError(f"unknown target casing: {target_casing}")
    return result


def combine_surfaces(*groups: dict[str, str | list[str]]) -> dict[str, str | list[str]]:
    """Conflicting semantic owners are errors, not precedence-dependent edits."""
    result = {}
    for group in groups:
        for key, value in group.items():
            if key in result and result[key] != value:
                raise ValueError(f"conflicting render ownership: {key}")
            result[key] = value
    return result


def postal_wording_errors(blueprint, scenario, target, values) -> dict[str, list[str]]:
    """Check joint geography, field boundaries and certified country owners."""
    assembled = flat(assemble_lexical_target(blueprint, target, values, scenario))
    components = {variable.key: variable.value for variable in blueprint.contract.variables}
    components.update(values)
    address_bindings = {
        binding.path: binding
        for binding in blueprint.contract.targets
        if binding.path.endswith(".addressLine")
    }
    errors: dict[str, list[str]] = {}
    for role, location in scenario.party_localities.items():
        address = assembled.get(role + ".addressLine")
        if address is None:
            continue
        binding = address_bindings.get(role + ".addressLine")
        try:
            geography = address
            if binding is not None:
                expression = lexical_expression(blueprint, binding, scenario)
                validate_postal_component_identities(
                    blueprint.contract,
                    expression,
                    components,
                    locality=location.name,
                    country=location.country,
                )
                geography = interpolate(
                    postal_geography_expression(blueprint.contract, expression), components
                )
            validate_postal_geography(
                geography,
                locality=location.name,
                country=location.country,
                country_code=location.country_code,
                country_labelled=role + ".country" in assembled,
            )
        except ValueError as error:
            errors.setdefault(role, []).append(str(error))
        if (name := assembled.get(role + ".name")) is not None and (
            binding := address_bindings.get(role + ".addressLine")
        ) is not None:
            try:
                validate_postal_identity(
                    interpolate(lexical_expression(blueprint, binding, scenario), components),
                    name=name,
                    locality=location.name,
                    country=location.country,
                )
            except ValueError as error:
                errors.setdefault(role, []).append(str(error))
    for region in blueprint.regions:
        if region.kind != "postal" or region.curated_key not in values:
            continue
        for path in region.target_paths:
            if not path.endswith(".country") or (role := party_path(path)) is None:
                continue
            location = scenario.party_localities[role]
            try:
                validate_postal_country_owner(
                    values[region.curated_key],
                    str(assembled[path]),
                    location.country_code,
                    path,
                )
            except ValueError as error:
                message = f"Region {region.curated_key}: {error}"
                if message not in errors.setdefault(role, []):
                    errors[role].append(message)
    return errors


def _fixed_postal_country_components(blueprint, scenario, values, keys) -> set[str]:
    """Keep correct country-only owners fixed during an address correction."""
    expressions = {"{" + key + "}": key for key in keys}
    countries: dict[str, set[str]] = {}
    for binding in blueprint.contract.targets:
        if (
            not binding.path.endswith(".country")
            or binding.expression not in expressions
            or (role := party_path(binding.path)) is None
        ):
            continue
        key = expressions[binding.expression]
        countries.setdefault(key, set()).add(scenario.party_localities[role].country)
    return {
        key
        for key, expected in countries.items()
        if all(values[key] == country for country in expected)
    }


def postal_assembly_context(blueprint, scenario, target, keys, *, fixed_values=None) -> str:
    """Describe joint postal geography from existing ownership, not guessed city slots.

    The current labels omit a separate city field. A country owner therefore
    does not establish ownership of the locality: a source may print country
    alone. Leave locality placement joint across the certified assembly.
    """
    leaves, lines = flat(target), []
    name_bindings = {
        binding.path: binding.expression
        for binding in blueprint.contract.targets
        if binding.path.endswith(".name")
    }
    for binding in blueprint.contract.targets:
        if not binding.path.endswith(".addressLine"):
            continue
        if not keys.intersection(re.findall(r"\{([a-z][a-z0-9_]*)\}", binding.expression)):
            continue
        role = party_path(binding.path)
        location = scenario.party_localities[role]
        country_path = role + ".country"
        expression = lexical_expression(blueprint, binding, scenario)
        geography_expression = postal_geography_expression(blueprint.contract, expression)
        identity_keys = {
            variable.key
            for variable in blueprint.contract.variables
            if variable.kind == "name" and "{" + variable.key + "}" in expression
        }
        if fixed_values is not None:

            def fixed_component(match):
                return match[0] if match[1] in keys else " ".join(fixed_values[match[1]].split())

            expression = re.sub(r"\{([a-z][a-z0-9_]*)\}", fixed_component, expression)
            geography_expression = re.sub(
                r"\{([a-z][a-z0-9_]*)\}", fixed_component, geography_expression
            )
        literal = re.sub(r"\{[a-z][a-z0-9_]*\}", "", geography_expression)
        owners = sorted(
            {
                region.curated_key
                for region in blueprint.regions
                if region.kind == "postal"
                and region.curated_key
                and region.curated_key in keys
                and country_path in region.target_paths
            }
        )
        lines.extend(
            [
                f"POSTAL ASSEMBLY {role}: {expression}",
                f"LOCALITY: {location.name!r}, exactly once in the complete address.",
            ]
        )
        if name_expression := name_bindings.get(role + ".name"):
            name_context = (
                interpolate(name_expression, fixed_values)
                if fixed_values is not None
                else name_expression
            )
            lines.append(
                f"PARTY NAME (identity only, never part of the postal component): {name_context}"
            )
        for key in sorted(identity_keys):
            identity = fixed_values[key] if fixed_values is not None else "{" + key + "}"
            lines.append(
                f"SEPARATELY OWNED IDENTITY {{{key}}}: {identity}. "
                "Already supplied by its identity component; never copy into postal components. "
                "Country/locality words within this identity do not supply postal geography."
            )
        mutable = set(re.findall(r"\{([a-z][a-z0-9_]*)\}", expression)) & keys
        fixed_locality_count = postal_geography_counts(
            literal,
            locality=location.name,
            country=location.country,
            country_code=location.country_code,
        ).locality
        if fixed_locality_count > 1:
            raise ValueError("unchanged postal components already duplicate the sampled locality")
        if fixed_values is not None and fixed_locality_count == 1:
            lines.append(
                "LOCALITY already supplied by unchanged literals; omit from generated components."
            )
        elif fixed_values is not None and len(mutable) == 1:
            owner = next(iter(mutable))
            lines.append(
                "LOCALITY OWNER REGIONS: {" + owner + "}. "
                "Sole mutable component; unchanged text has no locality. "
                "Include it here once for every shared use."
            )
        if country_path not in leaves:
            lines.append("COUNTRY: omitted from this party's source; keep that omission.")
        elif owners:
            lines.append(
                f"COUNTRY: {location.country!r}, once. Preserve supplied spelling and accents. "
                "Use the name alone, without an added ISO code."
            )
            lines.append(
                "COUNTRY OWNER REGIONS: " + ", ".join("{" + owner + "}" for owner in owners) + "."
            )
        elif re.search(rf"(?<!\w){re.escape(location.country)}(?!\w)", literal, re.I) or re.search(
            rf"(?<!\w){re.escape(location.country_code)}[\s,;.)]*$", literal, re.I
        ):
            lines.append(
                f"COUNTRY: {location.country!r}; country is already supplied by a host-owned "
                "literal. Retain it and keep generated regions free of that country name/code."
            )
        else:
            lines.append(
                f"COUNTRY: {location.country!r}, once, with supplied spelling and accents. "
                "No certified owner/literal; place it jointly in this assembly."
            )
    assemblies = [
        set(re.findall(r"\{([a-z][a-z0-9_]*)\}", binding.expression))
        for binding in blueprint.contract.targets
        if binding.path.endswith(".addressLine")
    ]
    shared_note = (
        "A shared component is inserted into every assembly that lists its key. "
        "If it supplies the locality, the other components in those assemblies must omit "
        "that locality, including from street/site names. Read the concatenated components "
        "as one address before returning them; do not repeat a complete address in each key. "
        if any(
            len(a) > 1 and len(b) > 1 and a != b and a & b
            for i, a in enumerate(assemblies)
            for b in assemblies[i + 1 :]
        )
        else ""
    )
    return (
        "Generate these components jointly as one address per assembly. A component is not "
        "a separate complete address. Locality placement is joint, not required in every "
        "fragment. Braced keys are generated; host/unchanged literals already count. "
        "Owners below specify component keys. Output final component text only.\n"
        + shared_note
        + "\n".join(lines)
        if lines
        else ""
    )


def remaining_text_surfaces(blueprint: SamplingBlueprint, target: dict, supplied: dict) -> dict:
    """Render owned locality aliases and contact surfaces from their public facts.

    A historical location span sometimes spells an alias rather than the current
    normalized name. Its entire certified location region may change; no search
    for those words in unrelated source text is performed.
    """
    before, after = flat(blueprint.target), flat(target)
    grouped = {}
    for region in blueprint.regions:
        if region.curated_key or region.key in supplied or not region.target_paths:
            continue
        paths = region.target_paths
        if any(path not in after for path in paths):
            continue
        if all(before[path] == after[path] for path in paths):
            continue
        if region.kind == "location" or all(path.endswith(".country") for path in paths):
            values = list(
                dict.fromkeys(
                    str(after[path]) for path in sorted(paths, key=lambda p: p.endswith(".country"))
                )
            )
            text = ", ".join(values)
        elif all(".contactDetails." in path for path in paths):
            values = list(dict.fromkeys(str(after[path]) for path in paths))
            text = " / ".join(values)
        elif set(paths) == {
            "documentPatch.transport.vesselName",
            "documentPatch.transport.voyageNumber",
        }:
            text = (
                after["documentPatch.transport.vesselName"]
                + " / "
                + after["documentPatch.transport.voyageNumber"]
            )
        else:
            continue
        count = len(blueprint.historical_bindings[region.key]["occurrences"])
        grouped.setdefault(region.key, [None] * count)[region.occurrence] = wrap_owned_text(
            region.source, text
        )
    for key, values in grouped.items():
        if any(value is None for value in values):
            raise ValueError(f"partly overridden historical text key: {key}")
    return grouped


def _project_handling_labels(blueprint, text, target, proof, *, casing):
    target, receipt = project_nested_equipment_handling(
        blueprint, text, target, proof["edits"], casing=casing
    )
    validate_rendered_handling(blueprint, text, target, proof["edits"])
    if receipt is not None:
        proof = deepcopy(proof)
        proof["handlingProjection"] = receipt
        proof["coveredTargetPaths"] = sorted(
            set(proof["coveredTargetPaths"]) | {field["path"] for field in receipt["fields"]}
        )
        proof["changedTargetPaths"] = sorted(
            set(proof["changedTargetPaths"])
            | {field["path"] for field in receipt["fields"] if field["before"] != field["value"]}
        )
    return target, proof


def _handling_replay_target(blueprint, candidate, *, casing):
    """Restore derived parents only after independently verifying their receipt.

    The ordinary renderer requires unowned static parents to keep their source
    value. Their final value is derived from the owned child edits afterward.
    Recompute that derivation before resetting replay inputs, so a fabricated
    receipt cannot conceal unrelated handling changes. Complete render/proof
    equality is still checked by the caller after this temporary restoration.
    """
    if "handlingProjection" not in candidate["proof"]:
        return candidate["target"]
    recorded = candidate["proof"]["handlingProjection"]
    projected, receipt = project_nested_equipment_handling(
        blueprint,
        candidate["joinedRawText"],
        candidate["target"],
        candidate["proof"]["edits"],
        casing=casing,
    )
    if (
        receipt is None
        or recorded != receipt
        or projected != candidate["target"]
        or receipt["renderedSha256"] != candidate["joinedRawTextSha256"]
    ):
        raise ValueError(
            "handling projection receipt differs from independent source/edit authority"
        )
    return apply_replacements(
        candidate["target"], {field["path"]: field["before"] for field in receipt["fields"]}
    )


def _prepare_scenario_countries(blueprint, target, scenario, registry, policy, seed, sample_id):
    leaves = flat(target)
    context_codes = {
        registry.require(value, field=path)
        for path, value in leaves.items()
        if path.endswith(".country")
    }
    locations = [scenario.origin, scenario.destination, *scenario.party_localities.values()]
    locations.extend(scenario.route_locations.values())
    context_codes.update(location.country_code for location in locations)
    protected = {role: location.name for role, location in scenario.party_localities.items()}
    for path, value in leaves.items():
        if not path.endswith(".country"):
            continue
        role = path.removesuffix(".country")
        if role + ".name" in leaves and not role.startswith("documentPatch.parties."):
            protected[role] = leaves[role + ".name"]
        expected = scenario.replacements.get(path, value)
        if role in scenario.party_localities:
            expected = scenario.party_localities[role].country_code
        if registry.require(value, field=path) != registry.require(expected, field=path):
            raise ValueError(f"country target differs from sampled identity: {path}")
    return prepare_country_rendering(
        blueprint,
        target,
        registry=registry,
        policy=policy,
        context_country_codes=tuple(sorted(context_codes)),
        protected_localities=protected,
        stream=DeterministicStream(seed, "country-presentations-v1", sample_id),
    )


def _validate_repeated_party_wording(
    source_values: Mapping[str, object],
    generated_values: Mapping[str, object],
    roles: Sequence[str],
) -> None:
    """Compare repeated identities before independently replayed presentations.

    Inputs are cached flat target maps. Country-tail aliases can legitimately
    differ between printed occurrences; generated names and full addresses may
    not. No punctuation or geographic normalization belongs in this guard.
    """
    repeated = {}
    for role in roles:
        fields = (role + ".name", role + ".addressLine")
        signature = tuple(source_values.get(path) for path in fields)
        if all(signature):
            current = tuple(generated_values.get(path) for path in fields)
            if signature in repeated and repeated[signature] != current:
                raise ValueError(f"repeated source party diverged: {role}")
            repeated[signature] = current


def validate_sample(
    blueprint: SamplingBlueprint,
    scenario: ShipmentScenario,
    candidate: dict,
    task,
    *,
    casing_policy: CasingPolicy | None = None,
    phone_policy: PhoneRenderingPolicy | None = None,
    source_phone_country_codes: dict[str, str] | None = None,
    country_registry: CountryPresentations | None = None,
    country_policy: CountryPresentationConfig | None = None,
    package_presentations: PackagePresentations | None = None,
    package_lists=None,
) -> dict:
    """Replay supplied render inputs and check schema/accounting invariants.

    Campaign.replay_candidate separately enforces complete pinned source,
    scenario and wording authority; this component alone is not that gate.
    """
    casing_policy = casing_policy or CasingPolicy()
    country_codes = {
        role + ".country": geo.country_code
        for role, geo in scenario.party_localities.items()
        if role + ".country" in flat(candidate["target"])
    }
    if candidate["countryCodes"] != country_codes:
        raise ValueError("country-code authority differs from the sampled registry geography")
    render_target = _handling_replay_target(blueprint, candidate, casing=casing_policy.target)
    country_receipt = candidate["proof"].get("countryPresentations")
    if country_receipt is not None:
        if country_registry is None or country_policy is None:
            raise ValueError("country presentation replay requires its pinned registry and policy")
        render_target = deepcopy(render_target)
        leaves = flat(render_target)
        for path, value in country_receipt["targetValues"].items():
            if leaves.get(path) != value or path not in country_receipt["inputValues"]:
                raise ValueError("country projection target differs from its replay receipt")
            assign(render_target, path, country_receipt["inputValues"][path])
    elif country_registry is not None or country_policy is not None:
        raise ValueError("country-aware campaign candidate lacks its presentation receipt")
    phone_receipt = candidate["proof"].get("phonePresentations")
    if phone_receipt is not None:
        render_target = deepcopy(render_target)
        leaves = flat(render_target)
        for path, value in phone_receipt["targetValues"].items():
            if leaves.get(path) != value or path not in phone_receipt["inputValues"]:
                raise ValueError("phone projection target differs from its replay receipt")
            assign(render_target, path, phone_receipt["inputValues"][path])
    phone_rendering = prepare_phone_rendering(
        blueprint,
        render_target,
        source_country_codes=source_phone_country_codes or {},
        target_country_codes={
            role: geo.country_code for role, geo in scenario.party_localities.items()
        },
        policy=phone_policy,
        stream=DeterministicStream(
            candidate["seed"], "phone-presentations-v1", candidate["documentId"]
        ),
    )
    if phone_receipt != (phone_rendering.receipt() if phone_rendering.target_values else None):
        raise ValueError("phone projection differs from independently prepared source ownership")
    country_rendering = (
        _prepare_scenario_countries(
            blueprint,
            render_target,
            scenario,
            country_registry,
            country_policy,
            candidate["seed"],
            candidate["documentId"],
        )
        if country_registry is not None and country_policy is not None
        else None
    )
    text, target, proof = render_sampling_blueprint(
        blueprint,
        render_target,
        candidate["renderValues"],
        surface_values=candidate["surfaceValues"],
        certified_country_codes=country_codes,
        render_casing=casing_policy.select(candidate["seed"], candidate["documentId"]),
        target_casing=casing_policy.target,
        phone_rendering=phone_rendering,
        country_rendering=country_rendering,
        package_vocabulary=package_presentations.vocabulary if package_presentations else None,
        package_lists=package_lists,
    )
    target, proof = _project_handling_labels(
        blueprint, text, target, proof, casing=casing_policy.target
    )
    if package_presentations is not None and candidate.get("packagePresentations") is None:
        raise ValueError("configured package presentation requires its replay receipt")
    if candidate.get("packagePresentations") is not None:
        if package_presentations is None:
            raise ValueError("package presentation replay requires its pinned authority")
        baseline = deepcopy(candidate["surfaceValues"])
        for slot in candidate["packagePresentations"]["slots"]:
            baseline[slot["key"]][slot["occurrence"]] = slot["before"]
        checked, evidence = package_presentations.apply(
            blueprint,
            package_lists.view(blueprint, render_target) if package_lists else render_target,
            baseline,
            seed=candidate["seed"],
            variant=candidate["variant"],
        )
        if checked != candidate["surfaceValues"] or evidence != candidate["packagePresentations"]:
            raise ValueError("package presentation differs from exact selection replay")
        proof["packagePresentations"] = (
            package_lists.alias_receipt(evidence) if package_lists else evidence
        )
    if (candidate["joinedRawText"], candidate["target"], candidate["proof"]) != (
        text,
        target,
        proof,
    ):
        raise ValueError("candidate differs from independent source/edit replay")
    if candidate["joinedRawTextSha256"] != digest(text.encode()):
        raise ValueError("candidate OCR hash differs")
    if task.canonicalize(target) != target:
        raise ValueError("candidate is not canonical under the current reduced training contract")
    if casing_policy.target == "uppercase" and normalize_target_casing(target)[1]:
        raise ValueError("candidate target differs from configured uppercase policy")
    patch = target["documentPatch"]
    source = blueprint.target["documentPatch"]
    validate_instruction_inheritance(blueprint.target, target)
    if bool(order_consignment_candidates(blueprint.source)) != bool(
        order_consignment_candidates(text)
    ):
        raise ValueError("rendering changed the source order-consignment instruction")
    route_replacements = {
        path: country_registry.normalized(value)
        if country_registry is not None and path.endswith(".country")
        else value
        for path, value in scenario.replacements.items()
    }
    validate_route_values(source, patch, route_replacements)
    if source.get("route") and patch.get("route") == source["route"]:
        raise ValueError("source-copy route is not a sampled scenario")
    goods = patch["goodsItemDetails"]
    if len(goods) != 1:
        raise ValueError("pilot source policy requires one accounting goods group")
    if "hsCodes" in goods[0] and (
        [hs_digits(code) for code in goods[0]["hsCodes"]]
        != [hs_digits(code) for code in scenario.cargo["goodsItemDetails"][0]["hsCodes"]]
    ):
        raise ValueError("rendered goods classifications differ from sampled identities")
    commodity_wording_changed = (
        goods[0]["description"] != source["goodsItemDetails"][0]["description"]
    )
    if (
        not commodity_wording_changed
        and source["goodsItemDetails"][0].get("hsCodes")
        and not scenario.provenance["sameHS6AsSource"]
    ):
        raise ValueError("unchanged commodity wording conflicts with changed sampled identity")
    containers = patch.get("containerInformation", [])
    identifiers = {c["equipmentIdentifier"] for c in containers}
    allocations = goods[0].get("splitGoodsPlacement", [])
    if any(row["equipmentIdentifier"] not in identifiers for row in allocations):
        raise ValueError("placement points to a nonexistent sampled container")
    old_allocations = source["goodsItemDetails"][0].get("splitGoodsPlacement", [])
    if ["packageQuantity" in row for row in allocations] != [
        "packageQuantity" in row for row in old_allocations
    ]:
        raise ValueError("sampled placement quantity presence differs from printed source topology")
    source_load_receipt = scenario.provenance.get("sourceLoadAccounting")
    if source_load_receipt is not None:
        source_load = SourceLoadAccounting.model_validate(source_load_receipt["certificate"])
        source_load.validate_values(blueprint.source, blueprint.target)
        source_load.validate_physical_rows(
            blueprint.target, target, scenario.provenance["physicalRows"], source_load_receipt
        )
    elif allocations and all("packageQuantity" in row for row in allocations):
        total = sum(p["packageQuantity"] for p in goods[0]["numberAndTypeOfPackages"])
        if sum(row["packageQuantity"] for row in allocations) != total:
            raise ValueError("sampled allocation quantities do not sum to their package total")
    source_values, generated_values, target_values = (
        flat(blueprint.target),
        flat(render_target),
        flat(target),
    )
    _validate_repeated_party_wording(
        source_values, generated_values, tuple(scenario.party_localities)
    )
    for role, location in scenario.party_localities.items():
        new = {
            p.removeprefix(role + "."): v
            for p, v in target_values.items()
            if p.startswith(role + ".")
        }
        expected_country = (
            country_registry.preferred_name(location.country_code)
            if country_registry is not None
            else location.country.upper()
        )
        if "country" in new and new["country"].upper() != expected_country:
            raise ValueError(f"party country differs from sampled geography: {role}")
        if "addressLine" in new and re.search(r"(?<!\d)0{5,6}(?!\d)", new["addressLine"]):
            raise ValueError(f"generated placeholder postcode: {role}")
        if "addressLine" in new:
            try:
                binding = next(
                    (b for b in blueprint.contract.targets if b.path == role + ".addressLine"),
                    None,
                )
                geography = generated_values[role + ".addressLine"]
                if binding is not None:
                    expression = lexical_expression(blueprint, binding, scenario)
                    components = {
                        variable.key: variable.value for variable in blueprint.contract.variables
                    }
                    components.update(candidate["renderValues"])
                    validate_postal_component_identities(
                        blueprint.contract,
                        expression,
                        components,
                        locality=location.name,
                        country=location.country,
                    )
                    geography = interpolate(
                        postal_geography_expression(blueprint.contract, expression),
                        components,
                    )
                validate_postal_geography(
                    geography,
                    locality=location.name,
                    country=location.country,
                    country_code=location.country_code,
                    country_labelled="country" in new,
                )
                if "name" in new and binding is not None:
                    validate_postal_identity(
                        interpolate(
                            lexical_expression(blueprint, binding, scenario),
                            components,
                        ),
                        name=new["name"],
                        locality=location.name,
                        country=location.country,
                    )
            except ValueError as error:
                raise ValueError(f"{role}: {error}") from error
    return {
        "exactReplay": True,
        "currentSchema": True,
        "sampledIdentity": True,
        "placementTopology": True,
        "repeatedParties": True,
        "changedFields": len(proof["changedTargetPaths"]),
        "commodityWordingChanged": commodity_wording_changed,
    }


class Campaign:
    sampling_mode = "observed"

    def __init__(self, root: Path, config: dict):
        if config.get("sampling_mode", "observed") != self.sampling_mode:
            raise ValueError("campaign implementation differs from configured sampling_mode")
        self.root, self.config = root, config
        self.casing = CasingPolicy.model_validate(config.get("casing", {}))
        self.phone_policy = PhoneRenderingPolicy.model_validate(config.get("phones", {}))
        self.country_policy = CountryPresentationConfig.model_validate_json(
            json.dumps(config.get("country_presentations", {}))
        )
        country_manifest = config.get("country_registry_manifest", DEFAULT_REGISTRY_MANIFEST)
        country_pin = config.get("country_registry_sha256")
        if country_pin is None and country_manifest != DEFAULT_REGISTRY_MANIFEST:
            raise ValueError("a nondefault country registry requires its explicit manifest hash")
        self.country_registry = CountryPresentations.load(
            root,
            manifest_path=country_manifest,
            expected_sha256=country_pin or DEFAULT_MANIFEST_SHA256,
        )
        base = {key: config[key] for key in CuratedSynthesisConfig.model_fields}
        self.calls = Runner(root, base)
        self.output = self.calls.output
        data = root / config["dataset"]
        self.rows = {
            r["documentId"]: r
            for r in map(json.loads, (data / "train.jsonl").read_text().splitlines())
        }
        self.variant_counts = source_variant_counts(config, self.rows)
        self.source_ids = list(self.variant_counts)
        validation = list(map(json.loads, (data / "validation.jsonl").read_text().splitlines()))
        self.catalog = ScenarioCatalog.load(
            root,
            ScenarioSamplingConfig.model_validate_json(json.dumps(config["sampling"])),
            list(self.rows.values()),
            frozenset(r["documentId"] for r in validation),
            country_presentations=self.country_registry,
            fit_observed=self.sampling_mode == "observed",
        )
        self.capabilities = {
            sid: SourceCapabilities.model_validate(v) for sid, v in config["capabilities"].items()
        }
        if (
            set(config["source_ids"]) != set(self.capabilities)
            or not set(self.capabilities) <= self.rows.keys()
        ):
            raise ValueError(
                "source capability coverage differs from selected current training sources"
            )
        validation_ocr = {digest(r["joinedRawText"].encode()) for r in validation}
        if any(
            digest(self.rows[sid]["joinedRawText"].encode()) in validation_ocr
            for sid in self.capabilities
        ):
            raise ValueError("pilot source shares validation OCR")
        self.vessels = tuple(
            sorted(
                {
                    name
                    for row in self.rows.values()
                    if (
                        name := row["target"]["documentPatch"]
                        .get("transport", {})
                        .get("vesselName")
                    )
                    and vessel_name_fit_exclusion_reason(name) is None
                }
            )
        )
        if len(self.vessels) < 2:
            raise ValueError("current training set has insufficient valid vessel-name support")
        self.physical_support = PhysicalSupport.fit(list(self.rows.values()))
        self.auxiliary = load_auxiliary_contract(root / config["auxiliary"])
        self.alias_policy = (
            AliasSamplingPolicy.model_validate(config["aliases"]) if "aliases" in config else None
        )
        self.equipment_alias_registry = (
            EquipmentAliasRegistry.from_data(
                json.loads(_pin(root, self.alias_policy.equipment_registry).read_text())
            )
            if self.alias_policy is not None and self.alias_policy.equipment_registry is not None
            else None
        )
        if self.alias_policy is not None:
            constraints = json.loads((root / config["task_constraints"]).read_text())
            pin = self.alias_policy.package_registry
            if pin.sha256 != constraints["packageRegistrySha256"]:
                raise ValueError("alias package registry differs from task vocabulary authority")
            packages = load_package_registry(
                _pin(root, pin), expected_sha256=pin.sha256, expected_entries=pin.records
            )
            validate_package_alias_registry(
                set(constraints["packageCategoryTokens"]),
                {entry.categoryToken: entry.applicationCode for entry in packages.payload.entries},
            )
            if self.catalog.load_profiles is not None and any(
                p.package_category not in PACKAGE_ALIASES
                for p in self.catalog.load_profiles.profiles
            ):
                raise ValueError("load-profile package category has no reviewed task alias")
        self._blueprints: dict[str, SamplingBlueprint] = {}
        self._source_phone_country_codes: dict[str, dict[str, str]] = {}
        self.package_presentations = None
        if self.alias_policy is not None and self.alias_policy.presentations is not None:
            from document_ocr.synthesis.curated_reflow_policy import FontMetrics

            font = config["positions"]["reflow"]
            self.package_presentations = PackagePresentations(
                root,
                self.alias_policy.presentations,
                FontMetrics(root / font["font_path"], font["font_sha256"]),
            )
        self._blueprint_file_pins: dict[Path, str] = {
            path: digest(path.read_bytes())
            for path in (
                data / "train.jsonl",
                data / "validation.jsonl",
                root / config["auxiliary"],
            )
        }
        policy = self.catalog.config.equipment_inventory
        self.equipment_inventories = {}
        self.equipment_compatibility = {}
        if policy is not None:
            if not set(policy.source_ids) <= set(self.source_ids):
                raise ValueError("equipment inventory scope exceeds selected campaign sources")
            for sid in policy.source_ids:
                cap = self.capabilities[sid]
                if cap.family != "ambient" or cap.physical_profile != "registry_form":
                    raise ValueError("equipment inventory scope requires ambient registry forms")
                blueprint = self.blueprint(sid)
                self.equipment_inventories[sid] = compile_equipment_inventory(blueprint)
                domain = printed_tare_equipment_domain(blueprint, self.physical_support)
                if domain is not None:
                    supported = sorted(
                        domain.intersection(cap.allowed_equipment_pairs)
                        if cap.allowed_equipment_pairs
                        else domain
                    )
                    if not supported:
                        raise ValueError("inventory equipment has no supported printed-tare domain")
                    self.capabilities[sid] = self.capabilities[sid].model_copy(
                        update={"allowed_equipment_pairs": tuple(supported)}
                    )
                    self.equipment_compatibility[sid] = {
                        "basis": "source_owned_tares_and_train_observed_changed_pairs",
                        "eligiblePairs": supported,
                    }
            self.catalog.bind_equipment_inventory(self.equipment_inventories)
            if self.sampling_mode == "observed":
                for sid in policy.source_ids:
                    self.catalog.validate_equipment_inventory_support(sid, self.capabilities[sid])

    def physical_render(self, blueprint, scenario, target):
        """Compile physical facts, then independently realize their owned aliases."""
        package_lists = self.package_list_rendering(blueprint, scenario, target)
        if package_lists is not None:
            original_rows = deepcopy(
                target["documentPatch"]["goodsItemDetails"][0]["numberAndTypeOfPackages"]
            )
            target = package_lists.view(blueprint, target)
        inventory = self.equipment_inventories.get(scenario.source_id)
        plan = prepare_physical_render(
            blueprint,
            scenario,
            target,
            support=self.physical_support,
            equipment_inventory=inventory,
        )
        if "aliases" not in self.config:
            if package_lists is not None:
                plan.target["documentPatch"]["goodsItemDetails"][0]["numberAndTypeOfPackages"] = (
                    original_rows
                )
            return plan
        stream = DeterministicStream(
            self.config["seed"], "curated-aliases-v1", f"{scenario.source_id}:{scenario.variant}"
        )
        surfaces, receipt = plan.surface_values, deepcopy(plan.receipt)
        if scenario.source_id in self.equipment_compatibility:
            receipt["equipmentCompatibility"] = self.equipment_compatibility[scenario.source_id]
        private_source_equipment = scenario.provenance.get(
            "sourceLoadAccounting"
        ) is not None and any(
            not {"sizeCategory", "typeCategory"} <= c.keys()
            for c in plan.target["documentPatch"].get("containerInformation", [])
        )
        if private_source_equipment:
            # Unknown per-ID equipment ownership is not an alias sampling route.
            # Its reviewed private uniform pair fixes capacity only; preserve the
            # source-only equipment surfaces rather than generating new labels.
            receipt["equipmentAlias"] = {
                "mode": "reviewed_private_source_pair_preserved",
                "pair": scenario.provenance["sourceLoadAccounting"]["certificate"][
                    "equipment_pair"
                ],
                "publicEquipmentFieldsAdded": False,
            }
        if self.equipment_alias_registry is not None and not private_source_equipment:
            containers = plan.target["documentPatch"].get("containerInformation", [])
            pairs = {(c.get("sizeCategory"), c.get("typeCategory")) for c in containers}
            if any(None in pair for pair in pairs) or (inventory is None and len(pairs) != 1):
                raise ValueError("registry alias sampling requires one complete equipment pair")
            if inventory is not None:
                aliases = {
                    (size, kind): self.equipment_alias_registry.select(
                        size, kind, stream.derive(f"equipment:{size}|{kind}")
                    )
                    for size, kind in sorted(pairs)
                }
                projected, owners = project_equipment_inventory(
                    inventory,
                    blueprint.target["documentPatch"]["containerInformation"],
                    containers,
                    format_equipment=lambda row, _source: aliases[
                        row["sizeCategory"], row["typeCategory"]
                    ],
                    number_words=_number_to_words,
                )
                surfaces = {**surfaces, **projected}
                receipt["equipmentInventoryAliases"] = {
                    "aliases": [
                        {"sizeCategory": size, "typeCategory": kind, "surface": value}
                        for (size, kind), value in sorted(aliases.items())
                    ],
                    "owners": owners,
                    "registrySha256": self.alias_policy.equipment_registry.sha256,
                }
            else:
                size, kind = pairs.pop()
                alias = self.equipment_alias_registry.select(size, kind, stream.derive("equipment"))
                surfaces, owners = apply_equipment_aliases(blueprint, plan.target, surfaces, alias)
                receipt["equipmentAlias"] = {
                    "surface": alias,
                    "owners": owners,
                    "registrySha256": self.alias_policy.equipment_registry.sha256,
                }
        alias_plan = replace(plan, surface_values=surfaces)
        count_context = compile_package_count_context(blueprint, alias_plan)
        surfaces = project_package_aliases_with_context(
            blueprint,
            alias_plan,
            count_context,
            mode=self.alias_policy.package_mode,
            rng=random.Random(
                f"{self.config['seed']}:{scenario.source_id}:{scenario.variant}:package-aliases"
            ),
        )
        receipt["packageAliasMode"] = self.alias_policy.package_mode
        receipt["packageCountContext"] = [fact.receipt() for fact in count_context]
        if package_lists is not None:
            plan.target["documentPatch"]["goodsItemDetails"][0]["numberAndTypeOfPackages"] = (
                original_rows
            )
        return replace(plan, surface_values=surfaces, receipt=receipt)

    def package_list_rendering(self, blueprint, scenario, target):
        """Compile only explicitly planned, pinned disjoint package declarations."""
        if "declaredPackages" not in scenario.provenance:
            return None
        from document_ocr.synthesis.declared_package_rendering import prepare_lists
        from document_ocr.synthesis.declared_packages import DeclaredPackages

        if self.package_presentations is None:
            raise ValueError("declared packages require certified package presentations")
        contract = scenario.provenance["declaredPackageContract"]
        original = getattr(self, "_projection_originals", {}).get(
            (blueprint.document_id, scenario.variant)
        )
        if original is not None:
            from document_ocr.synthesis.declared_package_rendering import project_geography_contract

            contract = project_geography_contract(original[0], blueprint, contract)
        return prepare_lists(
            blueprint,
            target,
            DeclaredPackages.from_receipt(scenario.provenance["declaredPackages"]),
            contract,
            self.package_presentations,
            seed=self.config["seed"],
            variant=scenario.variant,
            private_packing=scenario.provenance["freshPrivatePacking"],
        )

    def blueprint(self, sid: str) -> SamplingBlueprint:
        if sid in self._blueprints:
            return self._blueprints[sid]
        contract_path = self.root / self.config["source_contracts"] / sid / "contract.json"
        historical_path = self.root / self.config["historical_catalog"] / sid / "template.json"
        ownership_path = self.root / self.config["ownership"]
        for path in (contract_path, historical_path, ownership_path):
            observed = digest(path.read_bytes())
            if path in self._blueprint_file_pins and self._blueprint_file_pins[path] != observed:
                raise ValueError("campaign source files changed after snapshot certification")
            self._blueprint_file_pins[path] = observed
        envelope = json.loads(contract_path.read_text())
        row = self.rows[sid]
        if envelope["sourceSha256"] != digest(row["joinedRawText"].encode()) or envelope[
            "targetSha256"
        ] != digest(row["target"]):
            raise ValueError("source contract identity mismatch")
        historical = json.loads(historical_path.read_text())
        blueprint = load_owned_blueprint(
            row,
            historical,
            SourceContract.model_validate(envelope["contract"]),
            ownership_path,
        )
        blueprint = bind_postal_country_alias_owners(blueprint, self.country_registry)
        blueprint = augment_auxiliary_blueprint(blueprint, self.auxiliary)
        validate_phone_source_completeness(blueprint)
        policy = self.catalog.config.equipment_inventory
        if policy is not None and sid in policy.source_ids:
            blueprint = rebase_equipment_inventory_headers(blueprint)
        validate_lexical_owners(blueprint)
        certified_identity_kinds(blueprint)
        for actor in related_actor_contexts(blueprint).values():
            if "location" in actor:
                location = ScenarioLocation.model_validate(actor["location"])
                registry = (
                    self.catalog.localities
                    if location.registry == "geonames"
                    else self.catalog.ports
                )
                if location not in registry.get(location.country_code, ()):
                    raise ValueError("related actor location differs from its pinned registry")
        validate_description_regions(blueprint.description_blocks, blueprint.regions)
        from document_ocr.synthesis.curated_dg_wording import validate_product_ownership

        validate_product_ownership(blueprint)
        from document_ocr.synthesis.curated_hs_lists import blocks as hs_list_blocks

        hs_list_blocks(blueprint)
        if (
            self.sampling_mode == "observed"
            and sum(
                len(goods.get("dangerousGoods", []))
                for goods in blueprint.target["documentPatch"].get("goodsItemDetails", [])
            )
            > 1
        ):
            raise ValueError("multi-DG templates require independent synthesis")
        cap = self.capabilities[sid]
        if self.sampling_mode == "observed" and cap.source_load_accounting is not None:
            cap.source_load_accounting.validate_source(row)
            pdf_path = _pin(self.root, cap.source_load_accounting.source_pdf)
            self._blueprint_file_pins[pdf_path] = cap.source_load_accounting.source_pdf.sha256
        for group in cap.party_locality_groups:
            group.validate_source(row, self.catalog.countries)
            group.validate_blueprint(blueprint)
        if "equipment_mix" in blueprint.ownership_data:
            mix = PrintedEquipmentMix.model_validate(blueprint.ownership_data["equipment_mix"])
            if cap.equipment_mix is not None and cap.equipment_mix != mix:
                raise ValueError("campaign equipment mix conflicts with source ownership")
            # The fixed printed mix is an immutable template requirement, not
            # a campaign distribution knob. Every campaign inherits it.
            cap = cap.model_copy(update={"equipment_mix": mix})
            self.capabilities[sid] = cap
        if self.sampling_mode == "observed":
            validate_source_physical_requirements(blueprint, cap)
        if cap.equipment_mix is not None:
            cap.equipment_mix.validate_source(
                blueprint.source, blueprint.target["documentPatch"].get("containerInformation", [])
            )
        if self.sampling_mode == "observed":
            validate_contained_quantity_sampling(
                blueprint, multiple=cap.quantity_multiple, fixed=cap.fixed_package_quantity
            )
        self._blueprints[sid] = blueprint
        return blueprint

    def validate_source_readiness(self) -> None:
        """Check every selected source before any concurrent paid work starts."""
        for sid in self.source_ids:
            blueprint = self.blueprint(sid)
            validate_private_person_coverage(blueprint)
            validate_identifier_privacy(blueprint)
        # Immutable snapshots eliminate repeated YAML compilation. Stage
        # boundaries still hash every dependency, including metadata-preserving
        # edits, so caching cannot silently approve changed source contracts.
        for path, expected in self._blueprint_file_pins.items():
            if sha256_file(path) != expected:
                raise ValueError("campaign source files changed after snapshot certification")
        if self.sampling_mode == "observed":
            for sid in self.equipment_inventories:
                self.catalog.validate_equipment_inventory_support(sid, self.capabilities[sid])

    def plan(self, sid: str, variant: int) -> tuple[SamplingBlueprint, ShipmentScenario, str, dict]:
        blueprint = self.blueprint(sid)
        sample_id = "syn_full_v7_" + digest([sid, self.config["seed"], variant])[:24]
        target = None

        def validate_candidate(candidate: ShipmentScenario) -> None:
            nonlocal target
            target = public_identity_updates(
                apply_replacements(blueprint.target, candidate.replacements),
                candidate,
                DeterministicStream(self.config["seed"], "full-current-v7", sample_id),
            )
            target = apply_dependent_text(blueprint, target, phase="scenario")
            # The exact source grid belongs to candidate admission, not to a
            # late failure after selecting a shipment (or after a paid call).
            # Contract errors propagate; only typed draw incompatibilities retry.
            self.physical_render(blueprint, candidate, target)
            prepare_phone_rendering(
                blueprint,
                target,
                source_country_codes=self.source_phone_country_codes(blueprint),
                target_country_codes={
                    role: geo.country_code for role, geo in candidate.party_localities.items()
                },
                policy=self.phone_policy,
                stream=DeterministicStream(
                    self.config["seed"], "phone-presentations-v1", sample_id
                ),
            )

        scenario = self.catalog.sample(
            self.rows[sid],
            seed=self.config["seed"],
            variant=variant,
            capabilities=self.capabilities[sid],
            validate_candidate=validate_candidate,
        )
        if target is None:
            raise ValueError("scenario acceptance did not validate its target")
        if old_vessel := target["documentPatch"].get("transport", {}).get("vesselName"):
            candidates = tuple(v for v in self.vessels if v != old_vessel)
            stream = DeterministicStream(self.config["seed"], "full-current-v7", sample_id)
            target["documentPatch"]["transport"]["vesselName"] = sample_vessel_name(
                candidates,
                stream,
                digit_suffix_probability=self.catalog.config.vessel_digit_suffix_probability,
            )
        return blueprint, scenario, sample_id, target

    def source_phone_country_codes(self, blueprint: SamplingBlueprint) -> dict[str, str]:
        """Provide recognized source-country metadata, never source city guesses.

        Country fields use the same pinned identity vocabulary as extraction
        and rendering. Missing source country stays absent; an unsupported
        explicit country is an error, not silently missing phone metadata.
        """
        if blueprint.document_id not in self._source_phone_country_codes:
            leaves = flat(blueprint.target)
            result = {}
            for path, country in leaves.items():
                if path.startswith("documentPatch.parties.") and path.endswith(".country"):
                    result[path.removesuffix(".country")] = self.country_registry.require(
                        country, field=path
                    )
            for side, location in (("origin", "portOfLoading"), ("destination", "portOfDischarge")):
                path = f"documentPatch.route.{location}.country"
                if path in leaves:
                    result[side] = self.country_registry.require(leaves[path], field=path)
            self._source_phone_country_codes[blueprint.document_id] = result
        return self._source_phone_country_codes[blueprint.document_id]

    def plans(self, sid: str) -> list[tuple]:
        return [self.plan(sid, variant) for variant in range(1, self.variant_counts[sid] + 1)]

    def preflight(self, plans: list[tuple]) -> None:
        """Reject broken deterministic source/physical contracts before paid wording."""
        for blueprint, scenario, sample_id, target in plans:
            validate_lexical_owners(blueprint)
            validate_identifier_privacy(blueprint)
            physical = self.physical_render(blueprint, scenario, target)
            before, after = flat(blueprint.target), flat(physical.target)
            changed = {path for path in after if before.get(path) != after[path]}
            owned = {path for region in blueprint.regions for path in region.target_paths}
            package_lists = self.package_list_rendering(blueprint, scenario, physical.target)
            if package_lists is not None:
                owned.update(
                    path for region, _ in package_lists.regions for path in region.target_paths
                )
            if missing := changed - owned:
                raise ValueError(
                    f"sampled target fields lack source render ownership: {sorted(missing)}"
                )
            surfaces = combine_surfaces(
                physical.surface_values,
                ownership_surfaces(
                    blueprint,
                    physical.target,
                    scenario,
                    lexical_values={
                        **{v.key: v.value for v in blueprint.contract.variables},
                        **product_reference_baselines(blueprint),
                    },
                ),
            )
            auxiliary_surfaces(
                blueprint,
                scenario,
                physical.target,
                DeterministicStream(self.config["seed"], "full-current-v7", sample_id),
                existing=surfaces,
                vessels=self.vessels,
                source_country_codes=self.source_phone_country_codes(blueprint),
            )

    def wording_request(
        self, blueprint: SamplingBlueprint, scenario: ShipmentScenario, sample_id: str, target: dict
    ) -> WordingRequest:
        """Keep numeric loads private to validation; give wording categorical context."""
        physical = self.physical_render(blueprint, scenario, target)
        return wording_request(blueprint, scenario, sample_id, physical_plan=physical)

    def _validated_wording(self, receipt: dict, request: WordingRequest) -> dict[str, str]:
        # Ordinary wording has no scoped call to verify. Keep that existing
        # path independent of the provider; extensions require its exact pin.
        provider = self.calls.config["provider"] if "scopedExtension" in receipt else None
        return validate_wording_receipt(receipt, request, output=self.output, provider=provider)

    def _current_wording(self, receipt: dict, request: WordingRequest) -> dict[str, str]:
        """Keep ordinary contact/postal checks cheap; certify scoped lineage."""
        if "scopedExtension" in receipt:
            return self._validated_wording(receipt, request)
        if receipt["requestSha256"] != wording_request_hash(request):
            raise ValueError("wording requires current generation inputs")
        return receipt["values"]

    def validate_generated_wording(
        self, requests: list[WordingRequest], values: dict[str, dict[str, str]]
    ) -> None:
        """Validate accepted fragments before saving or spending on their contacts.

        Independent presentation checks extend this gate, so their failures use
        the same recorded bounded correction as ordinary lexical failures.
        """
        validate_wording(
            WordingBatch.model_validate(
                {
                    "shipments": [
                        {
                            "sample_id": request.sample_id,
                            "values": [
                                {"key": key, "text": text}
                                for key, text in values[request.sample_id].items()
                            ],
                        }
                        for request in requests
                    ]
                }
            ),
            requests,
        )
        failures = []
        for index, request in enumerate(requests):
            diagnostics = self._generated_wording_diagnostics(request, values[request.sample_id])
            if diagnostics:
                failures.append(
                    {
                        "shipmentKey": f"s{index}",
                        "sampleId": request.sample_id,
                        **diagnostics,
                    }
                )
        if failures:
            raise ValueError(
                "wording validation failed by shipment: "
                + json.dumps(failures, sort_keys=True, ensure_ascii=False)
            )

    def _generated_wording_diagnostics(
        self, request: WordingRequest, values: dict[str, str]
    ) -> dict[str, Any]:
        """Return task-specific semantic failures for one structurally valid shipment."""
        return {}

    def _unpack_generated_wording(
        self, output: BaseModel, requests: list[WordingRequest]
    ) -> dict[str, dict[str, str]]:
        """Validate every shipment before issuing the single bounded repair.

        The complete provider-native schema is revalidated before the per-shipment
        loop. Consequently, a caught ``ValueError`` can only come from lexical
        semantics, while missing/extra shipment keys, missing fields and wrong
        datatypes remain immediate structural failures. Per-shipment validation
        exposes every independently bad variant to one repair prompt instead of
        hiding later failures behind the first variant in request order. A
        Task-specific checks also inspect a structurally valid, nonempty value
        that failed base lexical semantics, so one repair sees independent
        defects in both the same shipment and its siblings.
        """
        payload = output.model_dump()
        expected_shipments = {f"s{index}" for index in range(len(requests))}
        if set(payload) != expected_shipments:
            raise ValueError("wording output shipment schema differs")
        for index, request in enumerate(requests):
            shipment_key = f"s{index}"
            shipment = payload[shipment_key]
            if not isinstance(shipment, Mapping):
                raise TypeError(f"{shipment_key}: wording shipment must be an object")
            if set(shipment) != {field.key for field in request.fields}:
                raise ValueError(f"{shipment_key}: wording field schema differs")
        batch = WordingBatch.model_validate(
            {
                "shipments": [
                    {
                        "sample_id": request.sample_id,
                        "values": [
                            {"key": key, "text": text} for key, text in payload[f"s{index}"].items()
                        ],
                    }
                    for index, request in enumerate(requests)
                ]
            }
        )
        accepted: dict[str, dict[str, str]] = {}
        failures: list[dict[str, Any]] = []
        for index, request in enumerate(requests):
            shipment_key = f"s{index}"
            # Both schema conversions above prove exact shipment and field
            # coverage. Do not catch them: structural failures must retain
            # their original exception rather than become repair diagnostics.
            single = WordingBatch.model_construct(shipments=[batch.shipments[index]])
            diagnostic_values = {
                value.key: normalize_wording_text(value.text)
                for value in single.shipments[0].values
            }
            failure: dict[str, Any] = {
                "shipmentKey": shipment_key,
                "sampleId": request.sample_id,
            }
            try:
                shipment = validate_wording(single, [request])
            except ValueError as error:
                failure["baseWording"] = [str(error)]
                values = diagnostic_values
            else:
                values = shipment[request.sample_id]
            # Empty-after-normalization text already has an exact base failure;
            # task validators require complete string owners. Every other
            # provider-native string remains safe to inspect, including a value
            # rejected for script, caption, source-copy or content semantics.
            diagnostics = (
                self._generated_wording_diagnostics(request, values) if all(values.values()) else {}
            )
            if diagnostics:
                failure.update(diagnostics)
            if len(failure) > 2:
                failures.append(failure)
            else:
                accepted[request.sample_id] = values
        validator = getattr(self.validate_generated_wording, "__func__", None)
        if not failures and validator is not Campaign.validate_generated_wording:
            try:
                self.validate_generated_wording(requests, accepted)
            except ValueError as error:
                failures.append(
                    {
                        "shipmentKeys": [f"s{index}" for index in range(len(requests))],
                        "sampleIds": [request.sample_id for request in requests],
                        "extendedSemantic": [str(error)],
                    }
                )
        if failures:
            raise ValueError(
                "wording validation failed by shipment: "
                + json.dumps(failures, sort_keys=True, ensure_ascii=False)
            )
        return accepted

    async def generate(self, sid: str) -> dict:
        plans = self.plans(sid)
        self.preflight(plans)
        requests = [
            self.wording_request(bp, scenario, sample_id, target)
            for bp, scenario, sample_id, target in plans
        ]
        wording, pending = {}, []
        repair_error = None
        for request in requests:
            path = self.output / "wording" / f"{request.sample_id}.json"
            if path.exists():
                cached = json.loads(path.read_text())
                if "scopedExtension" in cached:
                    # Scoped provenance is a certification boundary. A
                    # corrupt/stale chain must fail, not trigger paid full
                    # regeneration that erases accepted manual wording.
                    self._validated_wording(cached, request)
                    # Render-time host projections are not new native output.
                    # Keep the exact accepted values and scoped receipt chain.
                    wording[request.sample_id] = dict(cached["values"])
                    continue
                if cached["requestSha256"] == wording_request_hash(request):
                    batch = WordingBatch.model_validate(
                        {
                            "shipments": [
                                {
                                    "sample_id": request.sample_id,
                                    "values": [
                                        {"key": k, "text": v} for k, v in cached["values"].items()
                                    ],
                                }
                            ]
                        }
                    )
                    try:
                        accepted = validate_wording(batch, [request])
                        self.validate_generated_wording([request], accepted)
                    except ValueError:
                        # A new policy can invalidate earlier cached wording.
                        # Send it through the same recorded, bounded repair as
                        # a fresh invalid response; never silently reuse it.
                        pending.append(request)
                    else:
                        wording.update(accepted)
                    continue
            pending.append(request)
        batch_size = self.config["variants_per_source"]
        for start in range(0, len(pending), batch_size):
            batch_requests = pending[start : start + batch_size]
            output = await self.calls.call(
                "exact-wording",
                sid,
                wording_output_type(batch_requests),
                WORDING_PROMPT,
                native_wording_prompt(batch_requests),
            )
            try:
                accepted = self._unpack_generated_wording(output, batch_requests)
            except ValueError as error:
                # One bounded, recorded correction; never publish invalid wording
                # or silently retry forever. Both billed outputs remain cached.
                repair_error = str(error)
                repaired = await self.calls.call(
                    "wording-validation-repair",
                    sid,
                    wording_output_type(batch_requests),
                    WORDING_PROMPT,
                    native_wording_prompt(batch_requests)
                    + "\nVALIDATION FAILURE\n"
                    + repair_error
                    + "\nPREVIOUS PROPOSAL\n"
                    + yaml.safe_dump(output.model_dump(), sort_keys=False, allow_unicode=True)
                    + "\nCorrect the failing wording. Keep other accepted fields unchanged. "
                    "For postal occurrence errors, country/locality words inside invented "
                    "street, site or district names count too: rename those fictional "
                    "subaddress components, not the supplied locality or country. "
                    "A locality appearing only in the separate COMPANY NAME does NOT "
                    "satisfy its address requirement: include it once in the postal field. "
                    "Return the complete requested fields. Shipment accounting and transport "
                    "facts belong to host-rendered regions, not the product description.",
                )
                accepted = self._unpack_generated_wording(repaired, batch_requests)
            wording.update(accepted)
        # Reused and new fragments share the same per-shipment correctness
        # checks. Repeated product wording is reported separately as diversity.
        self.validate_generated_wording(requests, wording)
        for blueprint, scenario, sample_id, target in plans:
            path = self.output / "wording" / f"{sample_id}.json"
            request_hash = wording_request_hash(
                next(r for r in requests if r.sample_id == sample_id)
            )
            prior = json.loads(path.read_text()) if path.exists() else {}
            if prior.get("requestSha256") == request_hash and prior["values"] == wording[sample_id]:
                # The accepted call/repair already supplies this exact lexical
                # request. A new authority's fit hash is current plan context,
                # not new generation history. Preserve all prior bytes and
                # manual/scoped provenance instead of rewriting bookkeeping.
                continue
            retained = prior if prior.get("requestSha256") == request_hash else {}
            save(
                path,
                {
                    **retained,
                    "sourceDocumentId": sid,
                    "documentId": sample_id,
                    "requestSha256": request_hash,
                    "scenario": scenario.model_dump(mode="json"),
                    "targetBeforeWording": target,
                    "values": wording[sample_id],
                    "blueprint": blueprint.inventory(),
                    **({"wordingValidationRepair": repair_error} if repair_error else {}),
                },
            )
        contacts = await self.generate_contacts(sid)
        return {
            "sourceDocumentId": sid,
            "generated": len(plans),
            "contacts": contacts,
            "wordingValidationRepair": repair_error,
            "repeatedGoodsDescriptions": repeated_goods_descriptions(requests, wording),
        }

    def contact_requests(self, sid: str) -> list:
        parties = []
        for bp, scenario, sample_id, target in self.plans(sid):
            receipt = json.loads((self.output / "wording" / f"{sample_id}.json").read_text())
            values = self._current_wording(
                receipt,
                self.wording_request(bp, scenario, sample_id, target),
            )
            wording = combine_surfaces(values, host_product_wording(bp, scenario))
            target = assemble_lexical_target(bp, target, wording, scenario)
            spec = private_contact_contract(bp)
            parties.extend(
                contact_parties(
                    bp.target,
                    target,
                    sample_id,
                    personal_paths=frozenset(spec.get("email_paths", [])),
                    replace_domain_paths=frozenset(spec.get("replace_domain_paths", [])),
                )
            )
            parties.extend(source_contact_parties(bp, sample_id, wording))
        return parties

    async def generate_contacts(self, sid: str) -> dict:
        parties = self.contact_requests(sid)
        if not parties:
            return {"companies": 0}
        path = self.output / "contacts" / f"{sid}.json"
        cached = json.loads(path.read_text()) if path.exists() else None
        if cached is not None and cached["requestSha256"] == contact_request_hash(parties):
            output = contact_output_type(parties).model_validate(cached["output"])
        else:
            ids = list(dict.fromkeys(p.sample_id for p in parties))
            native = {}
            batch_size = self.config["variants_per_source"]
            for start in range(0, len(ids), batch_size):
                selected_ids = set(ids[start : start + batch_size])
                indices = [i for i, p in enumerate(parties) if p.sample_id in selected_ids]
                batch = [parties[i] for i in indices]
                answer = await self.calls.call(
                    "company-contacts",
                    sid,
                    contact_output_type(batch),
                    CONTACT_PROMPT,
                    contact_prompt(batch),
                )
                try:
                    unpack_contacts(answer, batch)
                except ValueError as error:
                    answer = await self.calls.call(
                        "contacts-validation-repair",
                        sid,
                        contact_output_type(batch),
                        CONTACT_PROMPT,
                        contact_prompt(batch)
                        + "\nVALIDATION FAILURE\n"
                        + str(error)
                        + "\nPREVIOUS PROPOSAL\n"
                        + yaml.safe_dump(answer.model_dump(), allow_unicode=True)
                        + "\nCorrect the failing contact values; "
                        "return the complete requested fields.",
                    )
                    unpack_contacts(answer, batch)
                values = answer.model_dump(mode="json")
                native.update({f"p{i}": values[f"p{j}"] for j, i in enumerate(indices)})
            output = contact_output_type(parties).model_validate(native)
        values = unpack_contacts(output, parties)
        batch_receipt = {
            "requestSha256": contact_request_hash(parties),
            "output": output.model_dump(mode="json"),
            "values": values,
        }
        save(self.output / "contacts" / f"{sid}.json", batch_receipt)
        # Calls are batched by source; render/replay consumes only this shipment.
        # This avoids resampling every sibling to validate one document's contacts.
        for sample_id in values:
            indices = [i for i, party in enumerate(parties) if party.sample_id == sample_id]
            selected = [parties[i] for i in indices]
            native = {f"p{j}": batch_receipt["output"][f"p{i}"] for j, i in enumerate(indices)}
            save(
                self.output / "contacts" / "samples" / f"{sample_id}.json",
                {
                    "requestSha256": contact_request_hash(selected),
                    "output": native,
                    "values": values[sample_id],
                    "batchReceiptSha256": digest(batch_receipt),
                },
            )
        return {"companies": len(parties), "fields": sum(len(v) for v in values.values())}

    async def generate_contacts_all(self) -> dict:
        self.validate_source_readiness()
        results = await asyncio.gather(
            *(self.generate_contacts(sid) for sid in self.source_ids),
            return_exceptions=True,
        )
        report = {"sources": [], "errors": [], "costUsd": str(self.calls.spent)}
        for sid, result in zip(self.source_ids, results, strict=True):
            if isinstance(result, BaseException):
                report["errors"].append({"sourceDocumentId": sid, "error": str(result)})
            else:
                report["sources"].append({"sourceDocumentId": sid, **result})
        save(self.output / "contacts-summary.json", report)
        return report

    async def generate_all(self) -> dict:
        started = time.perf_counter()
        self.validate_source_readiness()
        results = await asyncio.gather(
            *(self.generate(sid) for sid in self.source_ids), return_exceptions=True
        )
        report = {
            "sources": [],
            "errors": [],
            "seconds": time.perf_counter() - started,
            "costUsd": str(self.calls.spent),
        }
        for sid, result in zip(self.source_ids, results, strict=True):
            if isinstance(result, BaseException):
                report["errors"].append(
                    {"sourceDocumentId": sid, "error": f"{type(result).__name__}: {result}"}
                )
            else:
                report["sources"].append(result)
        save(self.output / "generation-summary.json", report)
        return report

    async def correct_postal(self, sid: str) -> dict:
        """Reword only failed party postal regions; preserve every other value.

        This is an explicit bounded correction pass, not an automatic retry loop.
        The same locality contract must pass afterward; rejected proposals remain
        inspectable in the call ledger and cannot authorize publication.
        """
        requests, changes = [], {}
        for blueprint, scenario, sample_id, target in self.plans(sid):
            path = self.output / "wording" / f"{sample_id}.json"
            receipt = json.loads(path.read_text())
            original = self.wording_request(blueprint, scenario, sample_id, target)
            validated = self._current_wording(receipt, original)
            values = combine_surfaces(validated, host_product_wording(blueprint, scenario))
            assembled = flat(assemble_lexical_target(blueprint, target, values, scenario))
            failed, keys = [], set()
            for role, errors in postal_wording_errors(blueprint, scenario, target, values).items():
                address_path = role + ".addressLine"
                failed.append(
                    f"{role}: {'; '.join(errors)}. "
                    f"Previous complete address: {assembled[address_path]}"
                )
                for binding in blueprint.contract.targets:
                    if binding.path == address_path:
                        keys.update(
                            v.key
                            for v in blueprint.contract.variables
                            if v.kind == "postal" and "{" + v.key + "}" in binding.expression
                        )
            if not failed:
                continue
            keys.difference_update(
                _fixed_postal_country_components(blueprint, scenario, values, keys)
            )
            if not keys:
                raise ValueError("postal correction has no owned mutable regions")
            fields = tuple(
                WordingField(
                    f.key,
                    f.role,
                    f.example,
                    f.requirement
                    + " Fresh synthetic postal component under the supplied POSTAL ASSEMBLY rules. "
                    "Generate components jointly, not as separate complete addresses. "
                    "Choose new street/site wording without the sampled locality or "
                    "country inside street, building, district or region names. "
                    "Preserve approximate hierarchy and line span. Place required geography "
                    "in its specified region; one mention suffices when locality and country "
                    "coincide.",
                    f.identity_kind,
                )
                for f in original.fields
                if f.key in keys
            )
            request = WordingRequest(
                sample_id,
                postal_assembly_context(blueprint, scenario, target, keys, fixed_values=values)
                + "\nPOSTAL CORRECTION\n"
                + "\n".join(failed)
                + "\nRewrite these fictional postal regions jointly. The old values show "
                "approximate hierarchy and line span, not facts to preserve. New street "
                "names and numbers are allowed. Supplied locality/country and host-owned "
                "literal components stay fixed. Return only the requested regions.",
                fields,
            )
            requests.append(request)
            changes[sample_id] = (path, receipt, failed, blueprint, scenario, target, original)
        if not requests:
            return {"sourceDocumentId": sid, "corrected": 0}
        proposed = {}
        batch_size = self.config["variants_per_source"]
        for start in range(0, len(requests), batch_size):
            batch = requests[start : start + batch_size]
            output = await self.calls.call(
                "postal-correction",
                sid,
                wording_output_type(batch),
                POSTAL_CORRECTION_PROMPT,
                native_wording_prompt(batch),
            )
            proposed.update(unpack_wording(output, batch))
        remaining = []
        staged = []
        for request in requests:
            path, receipt, failed, blueprint, scenario, target, original = changes[
                request.sample_id
            ]
            before = deepcopy(receipt["values"])
            receipt["values"].update(proposed[request.sample_id])
            post_errors = [
                f"{role}: {error}"
                for role, errors in postal_wording_errors(
                    blueprint,
                    scenario,
                    target,
                    combine_surfaces(receipt["values"], host_product_wording(blueprint, scenario)),
                ).items()
                for error in errors
            ]
            if not post_errors:
                try:
                    self.validate_generated_wording(
                        [original], {request.sample_id: receipt["values"]}
                    )
                except ValueError as error:
                    post_errors.append(f"wording validation: {error}")
            remaining.extend(f"{request.sample_id}: {error}" for error in post_errors)
            receipt.setdefault("corrections", []).append(
                {
                    "requestSha256": digest(
                        {
                            "system": POSTAL_CORRECTION_PROMPT,
                            "request": native_wording_prompt([request]),
                            "schema": wording_output_type([request]).model_json_schema(),
                        }
                    ),
                    "issues": failed,
                    "before": {key: before[key] for key in proposed[request.sample_id]},
                    "after": proposed[request.sample_id],
                    "postCheckErrors": post_errors,
                }
            )
            staged.append((path, receipt))
        if remaining:
            raise ValueError("postal correction still requires review: " + "; ".join(remaining))
        for path, receipt in staged:
            save(path, receipt)
        return {"sourceDocumentId": sid, "corrected": len(requests)}

    async def correct_postal_all(self) -> dict:
        self.validate_source_readiness()
        results = await asyncio.gather(
            *(self.correct_postal(sid) for sid in self.source_ids),
            return_exceptions=True,
        )
        report = {"sources": [], "errors": [], "costUsd": str(self.calls.spent)}
        for sid, result in zip(self.source_ids, results, strict=True):
            if isinstance(result, BaseException):
                report["errors"].append({"sourceDocumentId": sid, "error": str(result)})
            else:
                report["sources"].append(result)
        save(self.output / "postal-correction-summary.json", report)
        return report

    def render(self, sid: str, variant: int, *, persist: bool = True) -> dict:
        blueprint, scenario, sample_id, target = self.plan(sid, variant)
        receipt = json.loads((self.output / "wording" / f"{sample_id}.json").read_text())
        physical = self.physical_render(blueprint, scenario, target)
        request = wording_request(blueprint, scenario, sample_id, physical_plan=physical)
        wording = self._validated_wording(receipt, request)
        wording = combine_surfaces(wording, host_product_wording(blueprint, scenario))
        stream = DeterministicStream(self.config["seed"], "full-current-v7", sample_id)
        host_values = combine_surfaces(
            host_variable_values(blueprint, physical.target, stream),
            physical.variable_values,
        )
        target = assemble_lexical_target(
            blueprint,
            physical.target,
            wording,
            scenario,
            host_values,
            target_casing=self.casing.target,
        )
        spec = private_contact_contract(blueprint)
        parties = contact_parties(
            blueprint.target,
            target,
            sample_id,
            personal_paths=frozenset(spec.get("email_paths", [])),
            replace_domain_paths=frozenset(spec.get("replace_domain_paths", [])),
        )
        parties.extend(source_contact_parties(blueprint, sample_id, wording))
        contact_values_by_binding = {}
        contact_receipt = None
        if parties:
            contact_receipt = json.loads(
                (self.output / "contacts" / "samples" / f"{sample_id}.json").read_text()
            )
            batch_receipt = json.loads((self.output / "contacts" / f"{sid}.json").read_text())
            if (
                contact_receipt["batchReceiptSha256"] != digest(batch_receipt)
                or contact_receipt["values"] != batch_receipt["values"][sample_id]
            ):
                raise ValueError("sample contacts differ from their generated batch receipt")
            if contact_receipt["requestSha256"] != contact_request_hash(parties):
                raise ValueError("company contact receipt is stale")
            checked = unpack_contacts(
                contact_output_type(parties).model_validate(contact_receipt["output"]), parties
            )[sample_id]
            if checked != contact_receipt["values"]:
                raise ValueError("company contacts differ from checked model output")
            target = apply_contacts(target, checked, parties)
            contact_values_by_binding = contact_surfaces(checked)
        package_lists = self.package_list_rendering(blueprint, scenario, target)
        rendering_target = package_lists.view(blueprint, target) if package_lists else target
        surfaces = combine_surfaces(
            physical.surface_values,
            ownership_surfaces(blueprint, rendering_target, scenario, lexical_values=wording),
            contact_values_by_binding,
        )
        surfaces, auxiliary_receipt = auxiliary_surfaces(
            blueprint,
            scenario,
            rendering_target,
            stream,
            existing=surfaces,
            vessels=self.vessels,
            source_country_codes=self.source_phone_country_codes(blueprint),
        )
        surfaces = combine_surfaces(
            surfaces, remaining_text_surfaces(blueprint, rendering_target, surfaces)
        )
        package_receipt = None
        if self.package_presentations is not None:
            surfaces, package_receipt = self.package_presentations.apply(
                blueprint,
                rendering_target,
                surfaces,
                seed=self.config["seed"],
                variant=variant,
            )
        keys = {v.key for v in blueprint.contract.variables}
        values = combine_surfaces(
            host_values, {key: value for key, value in wording.items() if key in keys}
        )
        country_codes = {
            role + ".country": geo.country_code
            for role, geo in scenario.party_localities.items()
            if role + ".country" in flat(target)
        }
        phone_rendering = prepare_phone_rendering(
            blueprint,
            target,
            source_country_codes=self.source_phone_country_codes(blueprint),
            target_country_codes={
                role: geo.country_code for role, geo in scenario.party_localities.items()
            },
            policy=self.phone_policy,
            stream=DeterministicStream(self.config["seed"], "phone-presentations-v1", sample_id),
        )
        country_rendering = _prepare_scenario_countries(
            blueprint,
            target,
            scenario,
            self.country_registry,
            self.country_policy,
            self.config["seed"],
            sample_id,
        )
        text, target, proof = render_sampling_blueprint(
            blueprint,
            target,
            values,
            surface_values=surfaces,
            certified_country_codes=country_codes,
            render_casing=self.casing.select(self.config["seed"], sample_id),
            target_casing=self.casing.target,
            phone_rendering=phone_rendering,
            country_rendering=country_rendering,
            package_vocabulary=(
                self.package_presentations.vocabulary if self.package_presentations else None
            ),
            package_lists=package_lists,
        )
        target, proof = _project_handling_labels(
            blueprint, text, target, proof, casing=self.casing.target
        )
        if package_receipt is not None:
            proof["packagePresentations"] = (
                package_lists.alias_receipt(package_receipt) if package_lists else package_receipt
            )
        candidate = {
            "documentId": sample_id,
            "sourceDocumentId": sid,
            "seed": self.config["seed"],
            "variant": variant,
            "joinedRawText": text,
            "joinedRawTextSha256": digest(text.encode()),
            "target": target,
            "scenario": scenario.model_dump(mode="json"),
            "renderValues": values,
            "surfaceValues": surfaces,
            "countryCodes": country_codes,
            "proof": proof,
            "physical": physical.receipt,
            "auxiliary": auxiliary_receipt,
            "identifierPolicies": declared_identifier_values(blueprint, stream)[1],
            "wordingReceiptSha256": digest(receipt),
            "blueprint": blueprint.inventory(),
            **({"packagePresentations": package_receipt} if package_receipt is not None else {}),
        }
        candidate["validation"] = validate_sample(
            blueprint,
            scenario,
            candidate,
            self.calls.task,
            casing_policy=self.casing,
            phone_policy=self.phone_policy,
            source_phone_country_codes=self.source_phone_country_codes(blueprint),
            country_registry=self.country_registry,
            country_policy=self.country_policy,
            package_presentations=self.package_presentations,
            package_lists=package_lists,
        )
        if contact_receipt is not None:
            candidate["contactReceiptSha256"] = digest(contact_receipt)
        if persist:
            save(self.output / "candidates" / f"{sample_id}.json", candidate)
        return candidate

    def replay_candidate(self, candidate: dict) -> None:
        expected = self.render(candidate["sourceDocumentId"], candidate["variant"], persist=False)
        if expected != candidate:
            raise ValueError("candidate differs from source/scenario/wording authority replay")

    def review_private_packing_context(
        self, blueprint: SamplingBlueprint, candidate: dict[str, Any]
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """Describe the authority that rendered private packing for this candidate."""
        return contained_packing_context(blueprint, candidate["target"])

    def review_requests(
        self, sid: str, candidates: Sequence[dict[str, Any]]
    ) -> tuple[RenderedReviewRequest, ...]:
        """Compose exact current requests without calls, replay or artifact writes.

        The caller supplies final candidates in variant order after validating
        their source/scenario authority. Execution and offline audit use this
        same assembly, including sampled product form and cold-chain context.
        """
        if sid not in self.variant_counts or len(candidates) != self.variant_counts[sid]:
            raise ValueError("review requests require the exact configured source candidate count")
        for variant, candidate in enumerate(candidates, 1):
            expected_id = "syn_full_v7_" + digest([sid, self.config["seed"], variant])[:24]
            if (
                candidate.get("sourceDocumentId") != sid
                or candidate.get("variant") != variant
                or candidate.get("documentId") != expected_id
            ):
                raise ValueError("review requests require exact source identities in variant order")
        blueprint = self.blueprint(sid)
        blocks = []
        batch_size = self.config["variants_per_source"]
        for index, candidate in enumerate(candidates):
            facts = candidate["scenario"]
            preferred_names = {}
            for location in facts["party_localities"].values():
                code = location["country_code"]
                preferred = self.country_registry.preferred_name(code)
                if preferred != location["country"]:
                    preferred_names[code] = preferred
            blocks.append(
                "SHIPMENT "
                + f"s{index % batch_size}"
                + "\nPARTY LOCALITIES\n"
                + "\n".join(
                    f"{role}: {location['name']}, {location['country']} "
                    f"({location['country_code']})"
                    for role, location in facts["party_localities"].items()
                )
                + "\n"
                + (
                    "PINNED PREFERRED ENGLISH COUNTRY FIELD NAMES "
                    "(postal presentations may differ)\n"
                    + yaml.safe_dump(preferred_names, sort_keys=True, allow_unicode=True)
                    if preferred_names
                    else ""
                )
                + commodity_brief(
                    [GoodsIdentity.model_validate(g) for g in facts["goods_identities"]],
                    physical_form=(
                        facts["provenance"]["registryLoadProfile"]["form"]
                        if "registryLoadProfile" in facts["provenance"]
                        else facts["provenance"].get("commodityPhysicalForm")
                    ),
                )
                + (
                    "\nSAMPLED COLD-CHAIN IDENTITY, PRODUCT FORM AND SETTINGS\n"
                    + yaml.safe_dump(
                        facts["provenance"]["thermalCommodityContext"],
                        sort_keys=False,
                        allow_unicode=True,
                    )
                    if "thermalCommodityContext" in facts["provenance"]
                    else ""
                )
                + "\nTARGET VALUES\n"
                + yaml.safe_dump(candidate["target"], sort_keys=False, allow_unicode=True)
                + identity_review_context(blueprint, candidate["renderValues"])
                + "\nHOST-CERTIFIED PRIVATE PACKING (not extra public target rows)\n"
                + yaml.safe_dump(
                    self.review_private_packing_context(blueprint, candidate),
                    sort_keys=False,
                    allow_unicode=True,
                )
                + "\nCOMPLETE RENDERED TEXT\n"
                + candidate["joinedRawText"]
            )
        requests = []
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start : start + batch_size]
            requests.append(
                RenderedReviewRequest(
                    sample_ids=tuple(c["documentId"] for c in batch),
                    output_type=review_output_type(len(batch)),
                    system=rendered_review_prompt(self.casing.target),
                    prompt="\n\n---\n\n".join(blocks[start : start + batch_size]),
                )
            )
        return tuple(requests)

    async def review(self, sid: str) -> dict:
        candidates = []
        for variant in range(1, self.variant_counts[sid] + 1):
            sample_id = "syn_full_v7_" + digest([sid, self.config["seed"], variant])[:24]
            candidate = json.loads((self.output / "candidates" / f"{sample_id}.json").read_text())
            self.replay_candidate(candidate)
            candidates.append(candidate)
        reviews = []
        review_evidence = []
        requests = self.review_requests(sid, candidates)
        for request in requests:
            answer = await self.calls.call(
                "rendered-review",
                sid,
                request.output_type,
                request.system,
                request.prompt,
            )
            pins, native_output = review_runner_evidence(
                self.root,
                self.output,
                self.calls.config["provider"],
                sid,
                request,
            )
            if answer.model_dump(mode="json") != native_output:
                raise ValueError("rendered-review output differs from canonical Runner receipt")
            review_evidence.append(
                {
                    "sampleIds": list(request.sample_ids),
                    "sha256": review_request_hash(request),
                    "callReceipts": pins,
                }
            )
            reviews.append(unpack_review(answer, list(request.sample_ids)))
        output = RenderedReview(
            reviewed_ids=[sid for r in reviews for sid in r.reviewed_ids],
            findings=[finding for r in reviews for finding in r.findings],
        )
        identities = {c["documentId"] for c in candidates}
        if len(output.reviewed_ids) != len(identities) or set(output.reviewed_ids) != identities:
            raise ValueError("rendered review did not cover every candidate exactly once")
        if any(f.sample_id not in identities for f in output.findings):
            raise ValueError("rendered review cites an unrequested candidate")
        receipt = {
            "sourceDocumentId": sid,
            "reviewContractSha256": review_contract_hash(len(candidates), self.casing.target),
            "reviewRequests": review_evidence,
            "candidateHashes": {c["documentId"]: digest(c) for c in candidates},
            "review": output.model_dump(mode="json"),
        }
        path = self.output / "reviews" / f"{sid}.json"
        if path.exists():
            previous = read_regular_file_bytes(path)
            if json.loads(previous) != receipt:
                archive = self.output / "reviews" / "archive" / f"{sid}-{digest(previous)}.json"
                atomic_publish_bytes(archive, previous)
        save(path, receipt)
        return {"sourceDocumentId": sid, "findings": len(output.findings)}

    async def review_all(self) -> dict:
        self.validate_source_readiness()
        results = await asyncio.gather(
            *(self.review(sid) for sid in self.source_ids), return_exceptions=True
        )
        report = {"sources": [], "errors": [], "costUsd": str(self.calls.spent)}
        for sid, result in zip(self.source_ids, results, strict=True):
            if isinstance(result, BaseException):
                report["errors"].append(
                    {"sourceDocumentId": sid, "error": f"{type(result).__name__}: {result}"}
                )
            else:
                report["sources"].append(result)
        save(self.output / "review-summary.json", report)
        return report

    def render_all(self) -> dict:
        started = time.perf_counter()
        self.validate_source_readiness()
        report = {"accepted": [], "errors": []}
        for sid in self.source_ids:
            for variant in range(1, self.variant_counts[sid] + 1):
                try:
                    candidate = self.render(sid, variant)
                except Exception as error:
                    report["errors"].append(
                        {
                            "sourceDocumentId": sid,
                            "variant": variant,
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
                else:
                    report["accepted"].append(candidate["documentId"])
        report["seconds"] = time.perf_counter() - started
        save(self.output / "render-summary.json", report)
        return report


def create_campaign(root: Path, config: dict) -> Campaign:
    """Select the declared sampling implementation without a donor fallback."""
    mode = config.get("sampling_mode", "observed")
    if mode == "independent":
        if "independent" not in config:
            raise ValueError("independent sampling requires its explicit pinned inputs")
        from document_ocr.synthesis.independent_campaign import IndependentCampaign

        return IndependentCampaign(root, config)
    if mode != "observed":
        raise ValueError(f"unknown sampling_mode: {mode!r}")
    if "independent" in config:
        raise ValueError("independent inputs require sampling_mode: independent")
    return Campaign(root, config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "inventory-independent",
            "prepare-independent",
            "prepare-unit-profiles",
            "generate",
            "contacts",
            "correct-postal",
            "render",
            "review",
            "validate",
            "publish",
            "positions",
        ),
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--retry-rate-limited",
        action="store_true",
        help="Retry cached HTTP 429 rejections, preserving each attempt receipt.",
    )
    parser.add_argument(
        "--retry-invalid-output",
        action="store_true",
        help="Allow one new call for a cached invalid native output, retaining billed failures.",
    )
    parser.add_argument(
        "--retry-failed-receipt-sha256",
        action="append",
        default=[],
        help="Authorize one new attempt for this exact failed receipt, preserving its bytes.",
    )
    args = parser.parse_args()
    if any(
        re.fullmatch(r"[0-9a-f]{64}", value) is None for value in args.retry_failed_receipt_sha256
    ):
        parser.error("failed receipt retry requires exact SHA-256 values")
    root = args.project_root.resolve()
    config = yaml.safe_load((root / args.config).read_text())
    if args.stage == "inventory-independent":
        from document_ocr.atomic import atomic_publish_json
        from document_ocr.synthesis.independent_preparation import inventory_sources

        report = inventory_sources(root, config)
        path = root / config["output"] / "inventory" / f"{time.time_ns()}.json"
        atomic_publish_json(path, report)
        print(
            json.dumps(
                {
                    "inventoryPath": str(path.relative_to(root)),
                    **{
                        key: report[key]
                        for key in ("selectedSources", "plannedSlots", "readySources", "counts")
                    },
                    "nativeCalls": 0,
                    "cargoDraws": 0,
                },
                indent=2,
            )
        )
        if report["readySources"] != report["selectedSources"]:
            raise SystemExit(1)
        return
    if args.stage == "prepare-independent":
        from document_ocr.synthesis.independent_preparation import prepare_campaign

        policy = dict(config.get("independent_preparation", {}))
        # CLI switches enable retries without disabling a configured retry or
        # passing the same keyword twice to the preparation entry point.
        if args.retry_rate_limited:
            policy["retry_rate_limited"] = True
        if args.retry_invalid_output:
            policy["retry_invalid_output"] = True
        if args.retry_failed_receipt_sha256:
            policy["retry_failed_receipt_sha256s"] = args.retry_failed_receipt_sha256
        report = asyncio.run(
            prepare_campaign(
                root,
                config,
                **policy,
            )
        )
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in (
                        "summaryPath",
                        "preparedConfig",
                        "plannedSlots",
                        "readySources",
                        "readySlots",
                        "counts",
                        "spentBeforeUsd",
                        "spentAfterUsd",
                    )
                },
                indent=2,
            )
        )
        if report["readySlots"] != report["plannedSlots"]:
            raise SystemExit(1)
        return
    if args.stage == "prepare-unit-profiles":
        from document_ocr.synthesis.independent_preparation import _output_directory
        from document_ocr.synthesis.independent_unit_preparation import prepare_unit_profiles

        output = _output_directory(root, config)
        output.mkdir(parents=True, exist_ok=True)
        with (output / "native-stage.lock").open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            report = asyncio.run(
                prepare_unit_profiles(
                    root,
                    config,
                    retry_rate_limited=args.retry_rate_limited,
                    retry_invalid_output=args.retry_invalid_output,
                    retry_failed_receipt_sha256s=args.retry_failed_receipt_sha256,
                )
            )
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in ("preparedConfig", "readySources", "readySlots", "plannedSlots")
                },
                indent=2,
            )
        )
        if report["readySlots"] != report["plannedSlots"]:
            raise SystemExit(1)
        return
    campaign = create_campaign(root, config)
    campaign.calls.retry_rate_limited = args.retry_rate_limited
    campaign.calls.retry_invalid_output = args.retry_invalid_output
    campaign.calls.retry_failed_receipt_sha256s = frozenset(args.retry_failed_receipt_sha256)
    with (campaign.output / ".campaign.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "generate":
            report = asyncio.run(campaign.generate_all())
        elif args.stage == "contacts":
            report = asyncio.run(campaign.generate_contacts_all())
        elif args.stage == "review":
            report = asyncio.run(campaign.review_all())
        elif args.stage == "correct-postal":
            report = asyncio.run(campaign.correct_postal_all())
        elif args.stage == "positions":
            from document_ocr.synthesis.curated_positions import position_campaign

            report = position_campaign(campaign)
        elif args.stage in {"validate", "publish"}:
            report = publish_campaign(campaign, publish=args.stage == "publish")
        else:
            report = campaign.render_all()
    print(json.dumps(report, indent=2))
    if report.get("errors"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
