"""Document-task-specific target validation behind a small shared contract."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from document_ocr.hashing import canonical_json_bytes, sha256_bytes
from document_ocr.label_schemas.bill_of_lading import BillOfLadingLabel
from document_ocr.label_schemas.bill_of_lading_r32 import BillOfLadingR32DirectTarget
from document_ocr.label_schemas.bill_of_lading_r33 import (
    BillOfLadingR33DirectTarget,
    order_r33_prompt_schema,
    order_r33_target,
)
from document_ocr.label_schemas.bill_of_lading_r34 import (
    BillOfLadingR34DirectTarget,
    order_r34_prompt_schema,
    order_r34_target,
)
from document_ocr.label_schemas.bill_of_lading_r35 import (
    BillOfLadingR35DirectTarget,
    order_r35_prompt_schema,
    order_r35_target,
)
from document_ocr.label_schemas.bill_of_lading_v3 import (
    BillOfLadingRelationExplicitLabel,
    CategoryToken,
)
from document_ocr.label_schemas.bill_of_lading_v4 import BillOfLadingRelationExplicitV4Label
from document_ocr.label_schemas.bill_of_lading_v5 import BillOfLadingRelationExplicitV5Label
from document_ocr.label_schemas.bill_of_lading_v6 import BillOfLadingMPCIAlignedV6Label
from document_ocr.label_schemas.bill_of_lading_v7 import (
    BillOfLadingExtractionV7DirectTarget,
    BillOfLadingExtractionV7Label,
)
from document_ocr.training.config import TrainingConfig, resolve_config_path

Canonicalizer = Callable[[dict[str, Any]], dict[str, Any]]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
_V7_DIRECT_TASK = "bill_of_lading_extraction_v7_reduced_direct"
_R32_DIRECT_TASK = "bill_of_lading_extraction_r32_reduced_direct"
_R33_DIRECT_TASK = "bill_of_lading_extraction_r33_reduced_direct"
_R34_DIRECT_TASK = "bill_of_lading_extraction_r34_reduced_direct"
_R35_DIRECT_TASK = "bill_of_lading_extraction_r35_reduced_direct"
_V7_REDUCED_TASKS = {
    "bill_of_lading_extraction_v7_reduced",
    _V7_DIRECT_TASK,
    _R32_DIRECT_TASK,
    _R33_DIRECT_TASK,
    _R34_DIRECT_TASK,
}
_V7_TASKS = {"bill_of_lading_extraction_v7", *_V7_REDUCED_TASKS}
_MPCI_ALIGNED_TASKS = {"bill_of_lading_mpci_aligned_v6", *_V7_TASKS, _R35_DIRECT_TASK}
_V7_REDUCED_FIELDS = {
    "BillOfLadingDocumentPatchV7": "forwardingAndExportReferences",
    "ExtractionPartiesV7": "carrier",
    "TransportV7": "vesselFlagCountry",
    "GoodsItemDetailsV7": "marksAndNumbers",
}


class RelationExplicitTaskConstraints(BaseModel):
    """Frozen category vocabulary required by the relation-explicit task."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    schemaVersion: Literal[1]
    task: Literal[
        "bill_of_lading_relation_explicit_v3",
        "bill_of_lading_relation_explicit_v4",
        "bill_of_lading_relation_explicit_v5",
        "bill_of_lading_mpci_aligned_v6",
        "bill_of_lading_extraction_v7",
        "bill_of_lading_extraction_v7_reduced",
        "bill_of_lading_extraction_v7_reduced_direct",
        "bill_of_lading_extraction_r32_reduced_direct",
        "bill_of_lading_extraction_r33_reduced_direct",
        "bill_of_lading_extraction_r34_reduced_direct",
    ]
    basePromptSchemaSha256: Sha256
    targetSchemaSha256: Sha256
    packageRegistrySha256: Sha256
    containerRegistrySha256: Sha256
    packageCategoryTokens: tuple[CategoryToken, ...]
    containerCategoryTokens: tuple[CategoryToken, ...]

    @model_validator(mode="after")
    def vocabularies_are_unique_and_sorted(self) -> RelationExplicitTaskConstraints:
        for name in ("packageCategoryTokens", "containerCategoryTokens"):
            values = getattr(self, name)
            if values != tuple(sorted(set(values))):
                raise ValueError(f"{name} must be unique and sorted")
        return self


@dataclass(frozen=True, slots=True)
class TrainingTask:
    """A named schema boundary for one decoder-target family."""

    name: str
    canonicalizer: Canonicalizer
    target_model: type[BaseModel]
    constraints: RelationExplicitTaskConstraints | None = None
    document_field: str | None = "documentPatch"

    def document_model(self) -> type[BaseModel]:
        """Return the model that owns facts in this explicit decoder contract."""

        if self.document_field is None:
            return self.target_model
        model = self.target_model.model_fields[self.document_field].annotation
        if not isinstance(model, type) or not issubclass(model, BaseModel):
            raise TypeError("training document-facts annotation must be a model class")
        return model

    def document_facts(self, value: dict[str, Any]) -> dict[str, Any]:
        """Read facts in the declared shape; never infer or unwrap another contract."""

        if self.document_field is None:
            return value
        facts = value.get(self.document_field)
        if not isinstance(facts, dict):
            raise ValueError(f"decoder target must contain a {self.document_field} object")
        return facts

    def target_schema(self) -> dict[str, Any]:
        """Return the task's target contract, distinct from full annotation scope."""

        schema = self.target_model.model_json_schema(mode="serialization")
        if self.name in _V7_REDUCED_TASKS:
            for definition, field in _V7_REDUCED_FIELDS.items():
                node = (
                    schema
                    if self.document_field is None and definition == "BillOfLadingDocumentPatchV7"
                    else schema["$defs"][definition]
                )
                del node["properties"][field]
                if field in node.get("required", []):
                    node["required"].remove(field)
        return schema

    def _base_prompt_schema(self) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            _sparse_prompt_schema(
                self.target_schema(),
                preserve_instruction_nulls=self.name in _V7_TASKS
                or self.name == _R35_DIRECT_TASK,
            ),
        )

    def base_prompt_schema_sha256(self) -> str:
        return sha256_bytes(canonical_json_bytes(self._base_prompt_schema()))

    def prompt_schema_json(self) -> str:
        """Return a compact, sparse JSON Schema derived from the target model."""

        schema = self._base_prompt_schema()
        if self.constraints is not None:
            definitions = schema.get("$defs")
            if not isinstance(definitions, dict):
                raise ValueError("relation-explicit prompt schema has no $defs map")
            container_definition = (
                "ContainerInformationV7"
                if self.name in _V7_TASKS
                else "ContainerInformationV6"
                if self.name == "bill_of_lading_mpci_aligned_v6"
                else "RelationExplicitContainerV5"
                if self.name == "bill_of_lading_relation_explicit_v5"
                else "RelationExplicitContainer"
            )
            constrained_fields = (
                (
                    container_definition,
                    self.constraints.containerCategoryTokens,
                ),
                (
                    "PackagesV7"
                    if self.name in _V7_TASKS
                    else "NumberAndTypeOfPackagesV6"
                    if self.name == "bill_of_lading_mpci_aligned_v6"
                    else "CargoPackageFact",
                    self.constraints.packageCategoryTokens,
                ),
            )
            for definition_name, tokens in constrained_fields:
                definition = definitions.get(definition_name)
                properties = definition.get("properties") if isinstance(definition, dict) else None
                if not isinstance(properties, dict) or "typeCategory" not in properties:
                    raise ValueError(
                        f"relation-explicit prompt schema lacks {definition_name}.typeCategory"
                    )
                if tokens:
                    properties["typeCategory"] = {
                        "enum": list(tokens),
                        "type": "string",
                    }
                else:
                    del properties["typeCategory"]
        if self.name == _R33_DIRECT_TASK:
            ordered = order_r33_prompt_schema(schema)
        elif self.name == _R34_DIRECT_TASK:
            ordered = order_r34_prompt_schema(schema)
        elif self.name == _R35_DIRECT_TASK:
            ordered = order_r35_prompt_schema(schema)
        else:
            ordered = _sorted_json_value(schema)
            if self.name == "bill_of_lading_relation_explicit_v5":
                properties = ordered["$defs"]["RelationExplicitDocumentPatchV5"]["properties"]
                properties["cargoAllocationGroups"] = properties.pop("cargoAllocationGroups")
            if self.name == "bill_of_lading_mpci_aligned_v6":
                properties = ordered["$defs"]["GoodsItemDetailsV6"]["properties"]
                if "splitGoodsPlacement" in properties:
                    properties["splitGoodsPlacement"] = properties.pop("splitGoodsPlacement")
            if self.name in _V7_TASKS:
                properties = ordered["$defs"]["GoodsItemDetailsV7"]["properties"]
                if "splitGoodsPlacement" in properties:
                    properties["splitGoodsPlacement"] = properties.pop("splitGoodsPlacement")
        return json.dumps(
            ordered,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=False,
            separators=(",", ":"),
        )

    def serialize_target(self, value: dict[str, Any], *, pretty: bool = False) -> str:
        """Serialize one canonical target using this task's exact decoder field order."""

        return canonical_json(value, pretty=pretty, task=self.name)

    def canonicalize(self, value: dict[str, Any]) -> dict[str, Any]:
        canonical = self.canonicalizer(value)
        if self.constraints is None:
            return canonical
        patch = self.document_facts(canonical)
        package_tokens = set(self.constraints.packageCategoryTokens)
        container_tokens = set(self.constraints.containerCategoryTokens)
        container_field = (
            "containerInformation" if self.name in _MPCI_ALIGNED_TASKS else "containers"
        )
        for container in patch.get(container_field, []):
            token = container.get("typeCategory")
            if token is not None and token not in container_tokens:
                raise ValueError(
                    f"container typeCategory is outside the frozen vocabulary: {token}"
                )
        packages = (
            (
                package
                for goods in patch.get("goodsItemDetails", [])
                for package in goods.get("numberAndTypeOfPackages", [])
            )
            if self.name in _MPCI_ALIGNED_TASKS
            else patch.get("cargoPackages", [])
        )
        for package in packages:
            token = package.get("typeCategory")
            if token is not None and token not in package_tokens:
                raise ValueError(f"package typeCategory is outside the frozen vocabulary: {token}")
        return canonical

    def bind_constraints(self, constraints: RelationExplicitTaskConstraints) -> TrainingTask:
        if self.name != constraints.task:
            raise ValueError("task-constraints artifact names a different training task")
        if self.base_prompt_schema_sha256() != constraints.basePromptSchemaSha256:
            raise ValueError("task-constraints base prompt schema SHA-256 differs from code")
        target_schema_sha256 = sha256_bytes(canonical_json_bytes(self.target_schema()))
        if target_schema_sha256 != constraints.targetSchemaSha256:
            raise ValueError("task-constraints target schema SHA-256 differs from code")
        return TrainingTask(
            self.name, self.canonicalizer, self.target_model, constraints, self.document_field
        )


_PROMPT_SCHEMA_NOISE = frozenset({"default", "description", "title"})
_PROMPT_SCHEMA_NAMED_MAPS = frozenset(
    {"$defs", "definitions", "dependentSchemas", "patternProperties", "properties"}
)


def _sparse_prompt_schema(
    value: Any,
    *,
    retain_null: bool = False,
    preserve_instruction_nulls: bool = False,
    notify_definition: bool = False,
) -> Any:
    """Remove presentation noise and null branches from a sparse target schema."""

    if isinstance(value, list):
        return [
            _sparse_prompt_schema(item, preserve_instruction_nulls=preserve_instruction_nulls)
            for item in value
        ]
    if not isinstance(value, dict):
        return value

    compact: dict[str, Any] = {}
    for key, item in value.items():
        if key in _PROMPT_SCHEMA_NOISE:
            continue
        if key in _PROMPT_SCHEMA_NAMED_MAPS and isinstance(item, dict):
            # Keys inside schema maps are model field/definition names, not JSON Schema
            # annotations. A real field named `description` must therefore survive.
            compact[key] = {
                name: _sparse_prompt_schema(
                    child_schema,
                    retain_null=preserve_instruction_nulls
                    and (
                        (notify_definition and name == "sameAs")
                        or (key == "properties" and name == "negotiability")
                    ),
                    preserve_instruction_nulls=preserve_instruction_nulls,
                    notify_definition=key == "$defs"
                    and name in {"NotifyPartyV7", "NotifyPartyR35"},
                )
                for name, child_schema in item.items()
            }
        else:
            compact[key] = _sparse_prompt_schema(
                item, preserve_instruction_nulls=preserve_instruction_nulls
            )
    alternatives = compact.get("anyOf")
    if retain_null or not isinstance(alternatives, list):
        return compact

    non_null = [item for item in alternatives if item != {"type": "null"}]
    if len(non_null) == len(alternatives):
        return compact
    if not non_null:
        raise ValueError("target prompt schema contains a null-only field")
    if len(non_null) > 1:
        compact["anyOf"] = non_null
        return compact

    wrapper = {key: item for key, item in compact.items() if key != "anyOf"}
    overlap = set(wrapper) & set(non_null[0])
    if overlap:
        raise ValueError(
            "nullable target schema cannot be compacted without overwriting keys: "
            + ", ".join(sorted(overlap))
        )
    return {**wrapper, **non_null[0]}


def _sorted_json_value(value: Any) -> Any:
    """Preserve canonical ordering while allowing an explicit decoder field order."""

    if isinstance(value, dict):
        return {key: _sorted_json_value(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted_json_value(item) for item in value]
    return value


def canonical_json(
    value: dict[str, Any],
    *,
    pretty: bool = False,
    task: str | None = None,
) -> str:
    """Serialize a target with stable field order and selectable decoder whitespace."""

    if task == _R33_DIRECT_TASK:
        ordered = order_r33_target(value)
    elif task == _R34_DIRECT_TASK:
        ordered = order_r34_target(value)
    elif task == _R35_DIRECT_TASK:
        ordered = order_r35_target(value)
    else:
        ordered = _sorted_json_value(value)
        if value.get("schemaVersion") == "5.0.0-experimental":
            patch = ordered.get("documentPatch")
            if isinstance(patch, dict) and "cargoAllocationGroups" in patch:
                patch["cargoAllocationGroups"] = patch.pop("cargoAllocationGroups")
        if value.get("schemaVersion") in {"6.0.0-experimental", "7.0.0"}:
            patch = ordered.get("documentPatch")
            if isinstance(patch, dict):
                for goods in patch.get("goodsItemDetails", []):
                    if isinstance(goods, dict) and "splitGoodsPlacement" in goods:
                        goods["splitGoodsPlacement"] = goods.pop("splitGoodsPlacement")
        if isinstance(ordered.get("goodsItemDetails"), list) and "documentPatch" not in ordered:
            for goods in ordered["goodsItemDetails"]:
                if isinstance(goods, dict) and "splitGoodsPlacement" in goods:
                    goods["splitGoodsPlacement"] = goods.pop("splitGoodsPlacement")
    return json.dumps(
        ordered,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=False,
        separators=(",", ": " if pretty else ":"),
        indent=2 if pretty else None,
    )


def _canonicalize_bill_of_lading(value: dict[str, Any]) -> dict[str, Any]:
    # Strict JSON validation is intentional: JSON date strings and arrays are valid wire values,
    # whereas Pydantic's strict Python-object path correctly refuses to coerce them.
    encoded = canonical_json(value)
    label = BillOfLadingLabel.model_validate_json(encoded, strict=True)
    canonical = label.canonical_target()
    if canonical != value:
        raise ValueError("target differs from the task schema's canonical sparse representation")
    return canonical


def _canonicalize_bill_of_lading_relation_explicit_v3(
    value: dict[str, Any],
) -> dict[str, Any]:
    encoded = canonical_json(value)
    label = BillOfLadingRelationExplicitLabel.model_validate_json(encoded, strict=True)
    canonical = label.canonical_target()
    if canonical != value:
        raise ValueError("target differs from the task schema's canonical sparse representation")
    return canonical


def _canonicalize_bill_of_lading_relation_explicit_v4(
    value: dict[str, Any],
) -> dict[str, Any]:
    encoded = canonical_json(value)
    label = BillOfLadingRelationExplicitV4Label.model_validate_json(encoded, strict=True)
    canonical = label.canonical_target()
    if canonical != value:
        raise ValueError("target differs from the task schema's canonical sparse representation")
    return canonical


def _canonicalize_bill_of_lading_relation_explicit_v5(
    value: dict[str, Any],
) -> dict[str, Any]:
    encoded = canonical_json(value)
    label = BillOfLadingRelationExplicitV5Label.model_validate_json(encoded, strict=True)
    canonical = label.canonical_target()
    if canonical != value:
        raise ValueError("target differs from the task schema's canonical sparse representation")
    return canonical


def _canonicalize_bill_of_lading_mpci_aligned_v6(value: dict[str, Any]) -> dict[str, Any]:
    encoded = canonical_json(value)
    label = BillOfLadingMPCIAlignedV6Label.model_validate_json(encoded, strict=True)
    canonical = label.canonical_target()
    if canonical != value:
        raise ValueError("target differs from the task schema's canonical sparse representation")
    return canonical


def _canonicalize_bill_of_lading_extraction_v7(value: dict[str, Any]) -> dict[str, Any]:
    label = BillOfLadingExtractionV7Label.model_validate_json(canonical_json(value), strict=True)
    canonical = label.canonical_target()
    if canonical != value:
        raise ValueError("target differs from the task schema's canonical sparse representation")
    return canonical


def _canonicalize_bill_of_lading_extraction_v7_reduced(value: dict[str, Any]) -> dict[str, Any]:
    canonical = _canonicalize_bill_of_lading_extraction_v7(value)
    _validate_reduced_v7_fields(canonical["documentPatch"])
    return canonical


def _validate_reduced_v7_fields(patch: dict[str, Any]) -> None:
    scopes = [
        ("BillOfLadingDocumentPatchV7", patch),
        ("ExtractionPartiesV7", patch.get("parties", {})),
        ("TransportV7", patch.get("transport", {})),
        *(("GoodsItemDetailsV7", goods) for goods in patch.get("goodsItemDetails", [])),
    ]
    for definition, owner in scopes:
        field = _V7_REDUCED_FIELDS[definition]
        if field in owner:
            raise ValueError(f"field is outside reduced V7 training scope: {definition}.{field}")


def _canonicalize_bill_of_lading_extraction_v7_reduced_direct(
    value: dict[str, Any],
    model: type[BillOfLadingExtractionV7DirectTarget] = BillOfLadingExtractionV7DirectTarget,
) -> dict[str, Any]:
    label = model.model_validate_json(canonical_json(value), strict=True)
    _validate_reduced_v7_fields(value)
    canonical = label.canonical_target()
    if canonical != value:
        raise ValueError("target differs from the task schema's canonical sparse representation")
    _validate_reduced_v7_fields(canonical)
    return canonical


def _canonicalize_bill_of_lading_extraction_r35_direct(
    value: dict[str, Any],
) -> dict[str, Any]:
    label = BillOfLadingR35DirectTarget.model_validate_json(
        canonical_json(value), strict=True
    )
    canonical = label.canonical_target()
    if canonical != value:
        raise ValueError("target differs from the task schema's canonical sparse representation")
    return canonical


_TASKS = {
    "bill_of_lading_semantic_v2": TrainingTask(
        name="bill_of_lading_semantic_v2",
        canonicalizer=_canonicalize_bill_of_lading,
        target_model=BillOfLadingLabel,
    ),
    "bill_of_lading_relation_explicit_v3": TrainingTask(
        name="bill_of_lading_relation_explicit_v3",
        canonicalizer=_canonicalize_bill_of_lading_relation_explicit_v3,
        target_model=BillOfLadingRelationExplicitLabel,
    ),
    "bill_of_lading_relation_explicit_v4": TrainingTask(
        name="bill_of_lading_relation_explicit_v4",
        canonicalizer=_canonicalize_bill_of_lading_relation_explicit_v4,
        target_model=BillOfLadingRelationExplicitV4Label,
    ),
    "bill_of_lading_relation_explicit_v5": TrainingTask(
        name="bill_of_lading_relation_explicit_v5",
        canonicalizer=_canonicalize_bill_of_lading_relation_explicit_v5,
        target_model=BillOfLadingRelationExplicitV5Label,
    ),
    "bill_of_lading_mpci_aligned_v6": TrainingTask(
        name="bill_of_lading_mpci_aligned_v6",
        canonicalizer=_canonicalize_bill_of_lading_mpci_aligned_v6,
        target_model=BillOfLadingMPCIAlignedV6Label,
    ),
    "bill_of_lading_extraction_v7": TrainingTask(
        name="bill_of_lading_extraction_v7",
        canonicalizer=_canonicalize_bill_of_lading_extraction_v7,
        target_model=BillOfLadingExtractionV7Label,
    ),
    "bill_of_lading_extraction_v7_reduced": TrainingTask(
        name="bill_of_lading_extraction_v7_reduced",
        canonicalizer=_canonicalize_bill_of_lading_extraction_v7_reduced,
        target_model=BillOfLadingExtractionV7Label,
    ),
    _V7_DIRECT_TASK: TrainingTask(
        name=_V7_DIRECT_TASK,
        canonicalizer=_canonicalize_bill_of_lading_extraction_v7_reduced_direct,
        target_model=BillOfLadingExtractionV7DirectTarget,
        document_field=None,
    ),
    _R32_DIRECT_TASK: TrainingTask(
        name=_R32_DIRECT_TASK,
        canonicalizer=lambda value: _canonicalize_bill_of_lading_extraction_v7_reduced_direct(
            value, BillOfLadingR32DirectTarget
        ),
        target_model=BillOfLadingR32DirectTarget,
        document_field=None,
    ),
    _R33_DIRECT_TASK: TrainingTask(
        name=_R33_DIRECT_TASK,
        canonicalizer=lambda value: _canonicalize_bill_of_lading_extraction_v7_reduced_direct(
            value, BillOfLadingR33DirectTarget
        ),
        target_model=BillOfLadingR33DirectTarget,
        document_field=None,
    ),
    _R34_DIRECT_TASK: TrainingTask(
        name=_R34_DIRECT_TASK,
        canonicalizer=lambda value: _canonicalize_bill_of_lading_extraction_v7_reduced_direct(
            value, BillOfLadingR34DirectTarget
        ),
        target_model=BillOfLadingR34DirectTarget,
        document_field=None,
    ),
    _R35_DIRECT_TASK: TrainingTask(
        name=_R35_DIRECT_TASK,
        canonicalizer=_canonicalize_bill_of_lading_extraction_r35_direct,
        target_model=BillOfLadingR35DirectTarget,
        document_field=None,
    ),
}


def get_training_task(name: str) -> TrainingTask:
    """Resolve an explicitly registered document task."""

    try:
        return _TASKS[name]
    except KeyError as error:
        raise ValueError(f"unsupported training task: {name!r}") from error


def load_training_task(project_root: Path, config: TrainingConfig) -> TrainingTask:
    """Load a registered task and bind its hash-pinned constraints, when required."""

    task = get_training_task(config.task)
    configured = config.task_constraints
    if configured is None:
        return task
    unresolved = resolve_config_path(project_root, configured.path)
    if unresolved.is_symlink():
        raise ValueError(f"task-constraints path must not be a symbolic link: {unresolved}")
    try:
        path = unresolved.resolve(strict=True)
    except FileNotFoundError as error:
        raise ValueError(f"task-constraints file does not exist: {unresolved}") from error
    if not path.is_file():
        raise ValueError(f"task-constraints path is not a regular file: {path}")
    payload = path.read_bytes()
    if sha256_bytes(payload) != configured.sha256:
        raise ValueError(f"task-constraints SHA-256 mismatch: {path}")
    try:
        constraints = RelationExplicitTaskConstraints.model_validate_json(payload, strict=True)
    except ValueError as error:
        raise ValueError(f"task-constraints artifact failed validation: {path}") from error
    canonical_payload = canonical_json_bytes(constraints.model_dump(mode="json")) + b"\n"
    if payload != canonical_payload:
        raise ValueError("task-constraints artifact must use canonical JSON plus one newline")
    return task.bind_constraints(constraints)
