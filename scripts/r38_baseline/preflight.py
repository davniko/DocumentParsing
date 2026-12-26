"""Lossless training-input gate for the R38 donor comparison.

Run once on the final concatenated training file to catch collisions between
arms. This gate checks transport and identity. The builder owns source
eligibility, ancestry, evidence, admission and mixture decisions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import unicodedata
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from document_ocr.spatial_inputs.paddle import pages_from_record, serialize
from document_ocr.spatial_inputs.page_budget import clip_paddle_pages_to_token_budget
from document_ocr.training.config import TrainingConfig, parse_training_config
from document_ocr.training.data import _tokenize_batch
from document_ocr.training.metric_matching import unordered_key
from document_ocr.training.metrics import structured_metrics
from document_ocr.training.prompting import load_prompt
from document_ocr.training.spatial_alignment import prompt_document_affixes
from document_ocr.training.tasks import load_training_task

_CONFIG = Path("configs/training/experiments/flow_v8_phase5_prescale_gate_1488_fg0_local.yaml")
# Pin the Phase 5 comparison and the effective fast-tokenizer graph. Its
# serialized checkpoint and Hub files have different outer formatting.
_BACKEND_SHA256 = "ba9f7b15f7996fac4f40cfd8b2121112b59c5a309df762838850b78c4cc59525"
_PINS = {
    _CONFIG: "f45d4888b8db3897e5543cc5621ac9bda3a2482d60bb6e49a97bc5978579dc5e",
    Path(
        "prompts/training/input_only.txt"
    ): "7e3331aba3005a1a06f1eaf2eb660322dbaa1bcfe0bfe3cfca3962ef1e6a6453",
}


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json(obj: Any) -> str:
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True
    )


def _file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _tokenizer(config: TrainingConfig) -> Any:
    from document_ocr.training.runtime import load_tokenizer

    if not config.model.local_files_only:
        raise ValueError("preflight requires the local training tokenizer")
    tokenizer = load_tokenizer(config)
    if not tokenizer.is_fast or _digest(tokenizer.backend_tokenizer.to_str()) != _BACKEND_SHA256:
        raise ValueError("comparison tokenizer changed")
    return tokenizer


def _encoder_digest(batch: dict[str, Any]) -> str:
    """Fingerprint exactly the unpadded encoder features at collator precision."""
    h = hashlib.sha256()
    for key in (
        "input_ids",
        "attention_mask",
        "spatial_features",
        "spatial_pages",
        "spatial_roles",
    ):
        x = np.asarray(batch[key][0], dtype="<f4" if key == "spatial_features" else "<i8")
        h.update(_json([key, x.shape]).encode())
        h.update(x.tobytes())
    return h.hexdigest()


class _Held(ValueError):
    """A specific data problem, distinct from a broken tool or configuration."""


def _check_pages(row: dict[str, Any]) -> None:
    pages = row.get("pages")
    if not isinstance(pages, list) or not pages:
        raise _Held("missing_pages")
    for page in pages:
        if not isinstance(page, dict) or not isinstance(page.get("regions"), list):
            raise _Held("invalid_page")
        if any(type(page.get(key)) not in (int, float) for key in ("width", "height")):
            raise _Held("invalid_page_size")
        for region in page["regions"]:
            if not isinstance(region, dict) or not isinstance(region.get("box"), list):
                raise _Held("invalid_region")
            if any(type(x) not in (int, float) for x in region["box"]):
                raise _Held("invalid_box")


def _identity(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value or value.strip() != value or "\x00" in value:
        raise _Held(f"invalid_{key}")
    return value


class Preflight:
    """One sequential run. Earlier eligible records own their duplicate keys."""

    def __init__(self, *, project_root: Path) -> None:
        root = project_root.resolve(strict=True)
        config_bytes = (root / _CONFIG).read_bytes()
        if hashlib.sha256(config_bytes).hexdigest() != _PINS[_CONFIG]:
            raise ValueError("matched comparison config changed")
        self.config = parse_training_config(config_bytes)
        self.task = load_training_task(root, self.config)
        self.prompt = load_prompt(root, self.config.prompt, self.task)
        if self.prompt.template_sha256 != _PINS[Path(self.config.prompt.path)]:
            raise ValueError("matched comparison prompt changed")
        self.prefix, self.suffix = prompt_document_affixes(
            rendered_template=self.prompt.text, placeholder=self.prompt.placeholder
        )
        self.tokenizer = _tokenizer(self.config)
        self._seen: dict[tuple[str, str], int] = {}
        self._count = 0
        self._passed = 0
        self._warnings: Counter[str] = Counter()
        self._failures: Counter[str] = Counter()
        self._facts: Counter[str] = Counter()

    def _inspect(self, row: dict[str, Any], receipt: dict[str, Any]) -> None:
        for key in ("documentId", "sourceDocumentId"):
            receipt[key] = _identity(row, key)
        _check_pages(row)
        try:
            pages = pages_from_record(row)
            raw = serialize(pages, geometry="none")
        except (TypeError, KeyError, ValueError, OverflowError) as err:
            raise _Held("invalid_paddle") from err
        if raw != row.get("joinedRawText"):
            raise _Held("raw_text_mismatch")
        raw_hash = _digest(raw)
        if raw_hash != row.get("joinedRawTextSha256"):
            raise _Held("raw_hash_mismatch")
        receipt.update(
            joinedRawTextSha256=raw_hash,
            pages=len(pages),
            regions=sum(len(p.regions) for p in pages),
        )
        if not any(r.text.strip() for p in pages for r in p.regions):
            raise _Held("empty_ocr")
        if "\x00" in raw:
            raise _Held("invalid_ocr")
        target = row.get("target")
        if not isinstance(target, dict) or not target:
            raise _Held("missing_target")
        try:
            canonical = self.task.canonicalize(target)
        except (ValueError, TypeError, OverflowError) as err:
            raise _Held("invalid_r35_target") from err
        if _json(target) != _json(canonical):
            raise _Held("noncanonical_target")
        label = self.task.serialize_target(canonical)
        receipt["targetSha256"] = _digest(label)

        pre = self.config.dataset.preprocessing
        bounded = clip_paddle_pages_to_token_budget(
            pages,
            tokenizer=self.tokenizer,
            max_page_tokens=pre.max_page_tokens,
            add_special_tokens=pre.source_add_special_tokens,
        )
        receipt["pageCuts"] = [asdict(c) for c in bounded.cuts]
        if bounded.cuts:
            # original_length in the trainer is already downstream of page clipping.
            raise _Held("page_cut")
        source = self.prompt.render(raw)
        source_ids = self.tokenizer.backend_tokenizer.encode_batch_fast(
            [source], add_special_tokens=pre.source_add_special_tokens
        )[0].ids
        receipt["sourceTokens"] = len(source_ids)
        if len(source_ids) > pre.max_source_length:
            raise _Held("source_overflow")
        if (
            self.tokenizer.decode(
                source_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            != source
        ):
            raise _Held("source_token_loss")
        try:
            batch = _tokenize_batch(
                {
                    "document_id": [row["documentId"]],
                    "input_text": [source],
                    "target_text": [label],
                    "pages_json": [_json(row["pages"])],
                },
                tokenizer=self.tokenizer,
                config=self.config,
                prompt_prefix=self.prefix,
                prompt_suffix=self.suffix,
            )
        except ValueError as err:
            if "contains reserved control token IDs" in str(err):
                raise _Held("reserved_target_token") from err
            raise
        if batch["source_truncated"][0] or batch["input_ids"][0] != source_ids:
            raise _Held("source_token_loss")
        receipt["encoderSha256"] = _encoder_digest(batch)
        labels = batch["labels"][0]
        receipt["targetTokens"] = len(labels)
        if len(labels) > pre.max_target_length:
            raise _Held("target_overflow")
        # Decoder start consumes one position under the matched max_length setting.
        if len(labels) + 1 > self.config.evaluation.generation_max_length:
            receipt["warnings"].append("generation_budget")
        decoded = self.tokenizer.decode(
            labels, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if (
            labels[-1] != self.tokenizer.eos_token_id
            or labels.count(self.tokenizer.eos_token_id) != 1
            or decoded != label
        ):
            raise _Held("target_token_loss")
        metrics, (assessment,) = structured_metrics(
            [decoded], [label], self.task, case_sensitive=self.config.evaluation.case_sensitive
        )
        if not assessment.canonical_exact_match or not assessment.schema_valid:
            raise _Held("scoring_roundtrip")
        receipt["scorerFacts"] = {
            "field": len(assessment.reference_field_values),
            "category": len(assessment.reference_category_values),
            "cargo": len(assessment.reference_cargo_relation_facts),
        }
        receipt["selfComposite"] = metrics["extraction_composite_f1"]
        # The production score treats empty fact families as zero, even on a
        # perfect target. Exact canonical recovery is the transport criterion.
        keys = {
            "documentId": row["documentId"],
            "raw": raw_hash,
            "encoder": receipt["encoderSha256"],
            "target": _digest(_json(unordered_key(canonical))),
        }
        if "billOfLadingNumber" in canonical:
            number = unicodedata.normalize("NFKC", canonical["billOfLadingNumber"]).casefold()
            norm = "".join(c for c in number if c.isalnum())
            if not norm:
                raise _Held("invalid_bill_number")
            keys["bill"] = _digest(norm)
        prior = {k: self._seen[k, v] for k, v in keys.items() if (k, v) in self._seen}
        if prior:
            receipt["duplicatesOf"] = prior
            receipt["reasons"].extend(f"duplicate_{key}" for key in prior)
        else:
            self._seen.update(dict.fromkeys(keys.items(), self._count + 1))

    def check(self, row: dict[str, Any]) -> dict[str, Any]:
        """Return a private one-based review receipt. A hold never reserves a key."""
        receipt: dict[str, Any] = dict(reasons=[], warnings=[], pageCuts=[])
        try:
            if not isinstance(row, dict):
                raise _Held("invalid_record")
            self._inspect(row, receipt)
        except _Held as err:
            receipt["reasons"].append(str(err))
        except UnicodeError:
            receipt["reasons"].append("invalid_unicode")
        return self._record(receipt)

    def _record(self, receipt: dict[str, Any]) -> dict[str, Any]:
        self._count += 1
        receipt["index"] = self._count
        receipt["eligible"] = not receipt["reasons"]
        if receipt["eligible"]:
            self._passed += 1
            self._facts.update(receipt["scorerFacts"])
        self._warnings.update(receipt["warnings"])
        self._failures.update(receipt["reasons"])
        return receipt

    def summary(self) -> dict[str, Any]:
        return {
            "records": self._count,
            "eligible": self._passed,
            "held": self._count - self._passed,
            "reasons": dict(self._failures),
            "warnings": dict(self._warnings),
            "eligibleScorerFacts": dict(self._facts),
            "tokenizerBackendSha256": _BACKEND_SHA256,
            "schemaSha256": self.prompt.output_schema_sha256,
            "comparisonPins": {str(k): v for k, v in _PINS.items()},
        }


def _training_yaml(config: TrainingConfig, source: Path, digest: str, records: int) -> str:
    """Bind the final bytes, keeping the validation panels and recipe fixed."""
    data = config.model_dump(mode="json")
    splits = data["dataset"]["splits"]
    (train,) = splits["train"]
    if records != train["records"]:
        raise ValueError("the matched comparison requires exactly 1488 rows")
    train.update(path=str(source), sha256=digest)
    name = f"r38-donor-refresh-{records}-{digest[:12]}"
    data["run"]["run_id"] = name
    data["peft"]["adapter_name"] = name.replace("-", "_")
    # The primary comparison is fixed at six epochs. Reloading the best
    # validation checkpoint would silently change the final Ext weights.
    data["checkpoint"].update(
        load_best_model_at_end=False, metric_for_best_model=None, greater_is_better=None
    )
    data["logging"]["mlflow"]["tags"].update(
        dataset=name,
        provenance="r34v2-donor-refresh-r35",
        sampling_strategy="bucketed-shuffled-uniform-rows",
        primary_step="186",
    )
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    parsed = parse_training_config(text)
    if parsed.model_dump(mode="json") != data:
        raise RuntimeError("comparison config did not round-trip")
    return text


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(obj) != len(items):
        raise _Held("duplicate_json_key")
    return obj


def _reject_constant(_value: str) -> None:
    raise _Held("nonfinite_json")


def _parse(line: bytes) -> dict[str, Any]:
    try:
        row = json.loads(
            line.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_reject_constant
        )
        # Reject unpaired surrogates and JSON exponents overflowing to infinity,
        # including in metadata that the model never sees.
        _json(row).encode("utf-8")
    except _Held:
        raise
    except (ValueError, RecursionError) as err:
        raise _Held("invalid_json") from err
    return row


def _write(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())


def audit_file(
    *, project_root: Path, source: Path, output: Path, training_config: bool = False
) -> dict[str, Any]:
    """Stream one immutable JSONL. No automatic exclusions or rewritten rows."""
    if source.is_symlink() or not source.is_file():
        raise ValueError("training input must be a regular file")
    source = source.resolve(strict=True)
    checker = Preflight(project_root=project_root)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    h = hashlib.sha256()
    with (
        source.open("rb") as rows,
        (output / "receipts.jsonl").open("x", encoding="utf-8", newline="\n") as receipts,
    ):
        for line in rows:
            h.update(line)
            try:
                row = _parse(line)
            except _Held as err:
                receipt = checker._record({"reasons": [str(err)], "warnings": [], "pageCuts": []})
            else:
                receipt = checker.check(row)
            receipts.write(_json(receipt) + "\n")
        receipts.flush()
        os.fsync(receipts.fileno())
    digest = h.hexdigest()
    if source.is_symlink() or digest != _file_digest(source):
        raise ValueError("input changed during preflight")
    summary = checker.summary()
    summary.update(sourceSha256=digest, receiptsSha256=_file_digest(output / "receipts.jsonl"))
    ready = summary["records"] > 0 and summary["held"] == 0
    summary["allEligible"] = ready
    if training_config:
        expected = checker.config.dataset.splits.train[0].records
        if not ready or summary["records"] != expected:
            summary["configurationBlocked"] = True
        else:
            text = _training_yaml(checker.config, source, digest, summary["records"])
            _write(output / "training.yaml", text)
            summary["trainingConfigSha256"] = _digest(text)
    _write(output / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="combined training JSONL")
    parser.add_argument("--output", type=Path, required=True, help="new private report directory")
    parser.add_argument(
        "--training-config", action="store_true", help="require a complete matched arm"
    )
    args = parser.parse_args()
    summary = audit_file(
        project_root=Path(__file__).resolve().parents[2],
        source=args.input,
        output=args.output,
        training_config=args.training_config,
    )
    print(_json(summary))
    return int(not summary["allEligible"] or summary.get("configurationBlocked", False))


if __name__ == "__main__":
    raise SystemExit(main())
