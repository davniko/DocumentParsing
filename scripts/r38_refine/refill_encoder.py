"""Isolated CPU worker on the training interpreter, receiving observations on stdin.

One face at a time as a one-page input. This measures aligned encoder inputs,
not a contextual forward pass or the budget and attention of an entire bill.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from scripts.r38_supervision.store import check, code, encode, sha

CONFIG = Path("configs/training/experiments/r37_v3plus_tier3_624_fg0_local.yaml")


def _observe(item, config, tokenizer):
    from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion
    from document_ocr.training.spatial_alignment import (
        SpatialTokenRole,
        align_paddle_pages_to_tokens,
        build_paddle_character_layout,
        validate_aligned_spatial_tokens,
    )

    params = config.dataset.preprocessing
    regions = tuple(
        PaddleRegion(t["native_idx"], t["text"], tuple(t["box_raw"])) for t in item["lines"]
    )
    pages = (PaddlePage(0, item["w"], item["h"], regions),)
    aligned = align_paddle_pages_to_tokens(
        pages,
        tokenizer=tokenizer,
        config=config.model.spatial_embeddings,
        max_length=params.max_source_length,
        max_page_tokens=params.max_page_tokens,
        add_special_tokens=params.source_add_special_tokens,
    )
    validate_aligned_spatial_tokens(aligned)
    check(not aligned.page_clipped and not aligned.truncated, "Face clipped or truncated")
    text, spans = build_paddle_character_layout(pages, max_pages=None)
    offsets = tokenizer(
        text, return_offsets_mapping=True, add_special_tokens=params.source_add_special_tokens
    )
    check(list(offsets["input_ids"]) == aligned.input_ids, "Offsets detached from model input")
    result = dict(
        total=len(aligned.input_ids), input_sha256=sha(encode(asdict(aligned))), target=None
    )
    if item["hit"] is None:
        return result
    (span,) = (s for s in spans if s.kind == "region" and s.region_index == item["hit"])
    a, b = span.char_start, span.char_end
    ids = [j for j, (u, v) in enumerate(offsets["offset_mapping"]) if v > a and u < b]
    check(
        ids
        and all(
            SpatialTokenRole.REGION_START
            <= aligned.spatial_roles[i]
            <= SpatialTokenRole.REGION_SINGLE
            and aligned.spatial_pages[i] == 1
            and aligned.attention_mask[i]
            for i in ids
        ),
        "Occurrence not attended",
    )
    centers = [aligned.spatial_features[j][4:6] for j in ids]
    check(
        all(span.x1 <= x <= span.x2 and span.y1 <= y <= span.y2 for x, y in centers),
        "Token outside observed occurrence",
    )
    tokens = [aligned.input_ids[j] for j in ids]
    check(
        tokenizer.decode(tokens, clean_up_tokenization_spaces=False)
        == text[a:b]
        == item["lines"][item["hit"]]["text"],
        "Occurrence changed in tokenizer",
    )
    result["target"] = dict(
        offset=ids[0],
        tokens=len(tokens),
        token_sha256=sha(encode(tokens)),
        centers_normalized=centers,
    )
    return result


def run(items):
    from document_ocr.spatial_inputs import paddle, page_budget
    from document_ocr.training import load_training_config, runtime, spatial_alignment
    from document_ocr.training.runtime import load_tokenizer

    config = load_training_config(CONFIG)
    template = Path(config.prompt.path)
    check(
        config.model.local_files_only
        and not config.model.trust_remote_code
        and config.prompt.schema_placeholder is None
        and template.read_text().strip() == config.prompt.placeholder,
        "Unexpected input config",
    )
    tokenizer = load_tokenizer(config)
    return dict(
        code=code(runtime, spatial_alignment, paddle, page_budget),
        config_sha256=sha(CONFIG.read_bytes()),
        template_sha256=sha(template.read_bytes()),
        tokenizer_revision=config.model.tokenizer_revision,
        items=[_observe(item, config, tokenizer) for item in items],
    )


if __name__ == "__main__":
    sys.stdout.buffer.write(encode(run(json.load(sys.stdin))))
