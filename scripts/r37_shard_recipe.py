"""Resolve generation and OCR once for all donor-free production shards."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import run_pillar1_validation_batch as batch

from document_ocr.hashing import canonical_json_sha256, sha256_file
from document_ocr.synthesis.direct_layout.r35_llm_linguistics import PROMPT_VERSION

# Same seed schedule as run_phase_generate. Check the actual manifest on each build.
SEED_STRIDE = 100_000
DOC_STRIDE = 17


def _fingerprint(paths: list[Path]) -> str:
    # Parallel file reads amortize the per-file latency on mounted corpora.
    ordered = sorted(paths)
    if not ordered:
        raise ValueError("Empty dependency inventory")
    with ThreadPoolExecutor(max_workers=4) as pool:
        return canonical_json_sha256(
            dict(zip(map(str, ordered), pool.map(sha256_file, ordered), strict=True))
        )


def _pool(path: Path) -> tuple[str, int]:
    templates = sorted(path.glob("*.html.j2"))
    if not templates:
        raise ValueError(f"No templates in {path}")
    metadata = [p.with_name(p.name.removesuffix(".html.j2") + ".meta.json") for p in templates]
    return _fingerprint(templates + metadata), len(templates)


def _environment(python: str) -> str:
    # Query the child interpreter, which can differ from the orchestrator.
    probe = (
        "import sys,importlib.metadata as m,json;"
        "print(json.dumps([sys.version,sys.executable,"
        "sorted((d.name,d.version) for d in m.distributions())]))"
    )
    return canonical_json_sha256(json.loads(subprocess.check_output([python, "-c", probe])))


def _dependencies(args: argparse.Namespace) -> dict[str, Any]:
    from document_ocr.synthesis.direct_layout import open_vocab_entities as vocab
    from document_ocr.synthesis.direct_layout import r35_scenario_sampler as sampler
    from document_ocr.synthesis.direct_layout.html_realizer import DEFAULT_PHRASE_BANK_PATH

    settings = batch._build_paddle_settings(
        "gpu:0" if args.device == "gpu" else args.device, args.cpu_threads
    )
    weights = [
        Path(settings.models_directory) / model.repository / model.revision / name
        for model in (settings.detection, settings.recognition)
        for name in ("inference.json", "inference.pdiparams", "inference.yml")
    ]
    assets = [
        batch.S1_CKPT,
        batch.S2_CKPT,
        batch.PRIOR_PATH,
        DEFAULT_PHRASE_BANK_PATH,
        sampler.DEFAULT_PORT_REGISTRY_PATH,
        sampler.DEFAULT_DG_REGISTRY_PATH,
        vocab.DEFAULT_HS6_PHRASES_PATH,
        vocab.DEFAULT_GEONAMES_PATH,
        vocab.DEFAULT_VESSEL_REGISTRY_PATH,
    ]
    # Include transitive schema, rendering, alignment and Paddle code, even on a dirty checkout.
    src = batch.REPO_ROOT / "src" / "document_ocr"
    code = [
        Path(batch.__file__),
        Path(__file__),
        Path(__file__).with_name("build_r35_donor_free_dataset.py"),
        Path(__file__).with_name("r37_acceptance.py"),
    ]
    fonts = subprocess.check_output(["fc-list", "--format", "%{file}\\n"], text=True)
    # Independent child processes and asset reads can overlap on a mounted checkout.
    with ThreadPoolExecutor(max_workers=4) as pool:
        browser = pool.submit(subprocess.check_output, ["chromium-browser", "--version"], text=True)
        generator = pool.submit(_environment, args.train_python)
        ocr = pool.submit(_environment, args.ocr_python)
        models = pool.submit(_fingerprint, weights)
        return {
            "assets": {p.name: sha256_file(p) for p in assets},
            "source_sha256": _fingerprint(code + list(src.rglob("*.py"))),
            "paddle": settings.model_dump(mode="json"),
            "paddle_sha256": models.result(),
            "chromium": browser.result().strip(),
            "font_files_sha256": _fingerprint([Path(p) for p in set(fonts.splitlines())]),
            "generation_environment_sha256": generator.result(),
            "ocr_environment_sha256": ocr.result(),
        }


@dataclass(frozen=True)
class ShardRecipe:
    pipeline_version: str
    train_python: str
    ocr_python: str
    device: str
    n_workers: int
    cpu_threads: int
    preview_limit: int
    cleanup_binaries: bool
    jinja_pool_dir: str
    jinja_template_count: int
    jinja_sha256: str
    large_carrier_pool_dir: str | None
    large_carrier_ratio: float
    large_carrier_brand_swap_prob: float
    large_carrier_sha256: str | None
    linguistics: dict[str, Any] | None
    dependencies: dict[str, Any]

    @classmethod
    def resolve(cls, args: argparse.Namespace) -> ShardRecipe:
        if (
            not 0 <= args.large_carrier_ratio <= 1
            or not 0 <= args.large_carrier_brand_swap_prob <= 1
        ):
            raise ValueError("Large carrier ratio and brand swap probability must be in [0,1]")
        if (
            min(args.n_workers, args.cpu_threads, args.llm_concurrency) < 1
            or args.preview_limit < 0
        ):
            raise ValueError(
                "Workers, threads and concurrency must be positive, preview limit nonnegative"
            )
        if not args.pipeline_version.strip():
            raise ValueError("Missing pipeline version")
        boutique = args.jinja_pool_dir
        if boutique is None:
            from document_ocr.synthesis.direct_layout.engines.jinja_template_engine import (
                DEFAULT_TEMPLATE_POOL_DIR,
            )

            boutique = DEFAULT_TEMPLATE_POOL_DIR
        boutique = boutique.resolve()
        boutique_sha, count = _pool(boutique)
        large = None
        large_sha = None
        if args.large_carrier_ratio:
            large = args.large_carrier_pool_dir
            if large is None:
                from document_ocr.synthesis.direct_layout.engines.large_carrier_profiles import (
                    DEFAULT_LARGE_CARRIER_POOL_DIR,
                )

                large = DEFAULT_LARGE_CARRIER_POOL_DIR
            large = large.resolve()
            large_sha, _ = _pool(large)
        linguistic = None
        if args.llm_linguistics:
            linguistic = dict(
                model=args.llm_model,
                reasoning_effort=args.llm_reasoning,
                prompt_version=PROMPT_VERSION,
                concurrency=args.llm_concurrency,
            )
        return cls(
            pipeline_version=args.pipeline_version,
            train_python=args.train_python,
            ocr_python=args.ocr_python,
            device="gpu:0" if args.device == "gpu" else args.device,
            n_workers=args.n_workers,
            cpu_threads=args.cpu_threads,
            preview_limit=args.preview_limit,
            cleanup_binaries=args.cleanup_shard_binaries,
            jinja_pool_dir=str(boutique),
            jinja_template_count=count,
            jinja_sha256=boutique_sha,
            large_carrier_pool_dir=str(large) if large else None,
            large_carrier_ratio=args.large_carrier_ratio,
            large_carrier_brand_swap_prob=args.large_carrier_brand_swap_prob,
            large_carrier_sha256=large_sha,
            linguistics=linguistic,
            dependencies=_dependencies(args),
        )

    def commands(self, directory: Path, seed: int, count: int) -> tuple[list[str], list[str]]:
        runner = str(Path(batch.__file__).resolve())
        output = ["--out-dir", str(directory)]
        generate = [
            self.train_python,
            runner,
            "--phase",
            "generate",
            *output,
            "--n-docs",
            str(count),
            "--base-seed",
            str(seed),
            "--jinja-pool-dir",
            self.jinja_pool_dir,
            "--large-carrier-ratio",
            str(self.large_carrier_ratio),
            "--large-carrier-brand-swap-prob",
            str(self.large_carrier_brand_swap_prob),
        ]
        if self.large_carrier_pool_dir:
            generate.extend(["--large-carrier-pool-dir", self.large_carrier_pool_dir])
        if self.linguistics:
            generate.extend(
                [
                    "--llm-linguistics",
                    "--llm-model",
                    self.linguistics["model"],
                    "--llm-reasoning",
                    self.linguistics["reasoning_effort"],
                    "--llm-concurrency",
                    str(self.linguistics["concurrency"]),
                ]
            )
        ocr = [
            self.ocr_python,
            runner,
            "--phase",
            "ocr",
            *output,
            "--device",
            self.device,
            "--n-workers",
            str(self.n_workers),
            "--cpu-threads",
            str(self.cpu_threads),
            "--preview-limit",
            str(self.preview_limit),
        ]
        return generate, ocr

    def verify_generation(self, manifest: dict[str, Any], count: int, seed: int) -> None:
        for key, expected in {
            "n_docs": count,
            "base_seed": seed,
            "large_carrier_ratio": self.large_carrier_ratio,
            "large_carrier_brand_swap_prob": self.large_carrier_brand_swap_prob,
        }.items():
            if manifest[key] != expected:
                raise ValueError(f"Shard manifest mismatch for {key}")
        llm = manifest["llm_linguistics"]
        if self.linguistics:
            if (
                not llm
                or llm["n_docs"] != count
                or any(
                    llm[k] != self.linguistics[k]
                    for k in ("model", "reasoning_effort", "prompt_version")
                )
            ):
                raise ValueError("Shard manifest linguistic settings mismatch")
        elif llm is not None:
            raise ValueError("Unexpected linguistic stage")
        docs = manifest["documents"]
        if len(docs) != count or len({d["documentId"] for d in docs}) != count:
            raise ValueError("Missing or repeated generated documents")
        pages = 0
        ratio = self.large_carrier_ratio
        for i, doc in enumerate(docs):
            is_large = math.floor((i + 1) * ratio) > math.floor(i * ratio)
            kind = "large_carrier" if is_large else "boutique"
            if doc["seed"] != seed + i * DOC_STRIDE or doc["render_meta"]["pool_kind"] != kind:
                raise ValueError(f"Seed or template cohort mismatch at document {i}")
            if doc["html_meta"]["total_pages"] < 1:
                raise ValueError(f"Missing generated pages at document {i}")
            pages += doc["html_meta"]["total_pages"]
        if pages != manifest["total_pages"]:
            raise ValueError("Generation page count mismatch")
