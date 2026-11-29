import json
from dataclasses import asdict
from pathlib import Path

import pytest
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers, processors

from document_ocr.hashing import canonical_json_bytes, sha256_bytes, sha256_file
from document_ocr.spatial_inputs.paddle import pages_from_record, serialize, serialize_pages
from document_ocr.spatial_inputs.page_budget import PageBudget
from document_ocr.spatial_inputs.prepare_page_view import prepare
from document_ocr.training.config import TrainingConfig, load_training_config


def tokenizer():
    t = Tokenizer(models.WordLevel({"?": 0, "<bos>": 1}, unk_token="?"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.add_tokens([AddedToken("\n", normalized=False), AddedToken("\n\n", normalized=False)])
    t.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", 1)]
    )
    return t


def record(sets):
    frames = [
        {
            "index": p,
            "width": 200,
            "height": 400,
            "regions": [
                {"index": i, "text": s, "box": [10, 20, 15, 40]} for i, s in enumerate(lines)
            ],
        }
        for p, lines in enumerate(sets)
    ]
    row = {"documentId": "sample", "target": {"x": "print"}, "pages": frames, "other": "retain"}
    row["positionedText"] = serialize(pages_from_record(row))
    return row


def test_every_possible_budget_matches_exhaustive_complete_positioned_prefixes():
    t = tokenizer()
    # Includes an apparent header inside OCR, embedded separator, Unicode, and blank recognition.
    r = record([["--- PAGE 2 ---", "á漢 || 1,2", " ", "", "last", "end"], [], ["retained"]])
    pages = serialize_pages(pages_from_record(r))
    h, *rows = pages[0].split("\n")
    candidates = [h + "\n" + "\n".join(rows[:i]) for i in range(len(rows) + 1)]
    for cap in range(len(t.encode(candidates[0])), len(t.encode(pages[0])) + 2):
        (view,) = PageBudget(t, cap).apply([pages])
        expected_pages = []
        for page in pages:
            head, body = page.split("\n", 1)
            lines = body.split("\n") if body else []
            prefixes = [head + "\n" + "\n".join(lines[:i]) for i in range(len(lines) + 1)]
            expected_pages.append(next(s for s in reversed(prefixes) if len(t.encode(s)) <= cap))
        assert view.text == "\n\n".join(expected_pages)
        assert view.tokens == len(t.encode(view.text))
        assert view.original_tokens == len(t.encode(r["positionedText"]))
        if cap < len(t.encode(pages[0])):
            cut = view.cuts[0]
            assert cut.page == 1
            assert cut.kept_tokens == len(t.encode(expected_pages[0]))
            assert cut.removed_regions + cut.first_removed_region == len(rows)
    # Raw text including header fits, but adding real suffixes must change the decision.
    raw_page = serialize_pages(pages_from_record(r), geometry="none")[0]
    assert PageBudget(t, len(t.encode(raw_page))).apply([pages])[0].cuts[0].removed_regions > 0


def test_oversized_first_row_header_only_later_sixth_page_survives():
    t = tokenizer()
    pages = serialize_pages(pages_from_record(record([["big " * 90], [], [], [], [], ["X"]])))
    (view,) = PageBudget(t, len(t.encode(pages[-1]))).apply([pages])
    assert view.text == "\n\n".join(["--- PAGE 1 ---\n", *pages[1:]])
    assert view.cuts[0].first_removed_region == 0
    assert view.cuts[0].removed_positioned_text_sha256 == sha256_bytes(
        pages[0].split("\n", 1)[1].encode()
    )
    with pytest.raises(ValueError, match="header"):
        PageBudget(t, 1).apply([pages])


def test_disabled_implicit_truncation_and_tokenizer_contract():
    t = tokenizer()
    t.enable_truncation(4)
    with pytest.raises(ValueError, match="untruncated"):
        PageBudget(t)
    t.no_truncation()
    t.add_tokens([AddedToken("pre\npost", normalized=False)])
    with pytest.raises(ValueError, match="literal Paddle"):
        PageBudget(t)


def test_serving_parity_vector_with_pinned_t5gemma_tokenizer():
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(
        "google/t5gemma-2-270m-270m",
        "tokenizer.json",
        revision="7c38f16641f455ef0685b18431faf1b17722d5a1",
    )
    if not isinstance(cached, str):
        pytest.skip("pinned tokenizer not installed; no network access in unit tests")
    t = Tokenizer.from_file(cached)
    row = record([["CONDITIONS OF CARRIAGE"] * 900, [], ["Container ABCU1234567: 17 packages"]])
    pages = serialize_pages(pages_from_record(row))
    assert [len(t.encode(page)) for page in pages] == [12606, 7, 29]
    (view,) = PageBudget(t).apply([pages])
    assert (view.original_tokens, view.tokens) == (12641, 6173)
    (cut,) = view.cuts
    assert (cut.first_removed_region, cut.removed_regions, cut.kept_tokens) == (438, 462, 6138)
    assert sha256_bytes(view.text.encode()) == (
        "e26d7e27dcefc1ee6bbfbdf557c410ebba952800316016e129e4b6c40096ff2c"
    )


ROOT = Path(__file__).resolve().parents[1]


def prepared_config(tmp, row):
    base = load_training_config(ROOT / "configs/training/deployment/r31_runpod_offline.yaml")
    data = base.model_dump()
    path = tmp / "train.jsonl"
    path.write_bytes(canonical_json_bytes(row) + b"\n")
    val = tmp / "validation.jsonl"
    val.write_bytes(canonical_json_bytes({**record([["held out"]]), "documentId": "val"}) + b"\n")
    data["dataset"]["splits"] = {
        "train": [{"path": str(path), "sha256": sha256_file(path), "records": 1}],
        "validation": [{"path": str(val), "sha256": sha256_file(val), "records": 1}],
        "test": [],
    }
    return TrainingConfig.model_validate(data), path


def test_plan_review_build_and_stale_approval(tmp_path):
    row = record([["print", "cargo " * 75], [], ["LAST"]])
    cfg, src = prepared_config(tmp_path, row)
    budget = PageBudget(tokenizer(), 16)
    plan = tmp_path / "report.json"
    digest = prepare(cfg, ROOT, budget, plan)
    assert sha256_file(plan) == digest
    cuts = json.loads(plan.read_bytes())["shards"][0]["affected"][0]["cuts"]
    (truth,) = budget.apply([serialize_pages(pages_from_record(row))])
    assert cuts == [asdict(c) for c in truth.cuts]
    dest = tmp_path / "view"
    assert prepare(cfg, ROOT, budget, dest, approved_plan_sha256=digest) == digest
    published = json.loads((dest / src.name).read_bytes())
    assert published.pop("positionedText16") == truth.text
    assert published.pop("positionedText16Sha256") == sha256_bytes(truth.text.encode())
    assert published == row == json.loads(src.read_bytes())
    manifest = json.loads((dest / "dataset-view.json").read_bytes())
    assert manifest["splits"]["train"][0]["sha256"] == sha256_file(dest / src.name)
    assert manifest["fields"]["input_sha256"] == "positionedText16Sha256"
    with pytest.raises(FileExistsError):
        prepare(cfg, ROOT, budget, dest, approved_plan_sha256=digest)
    cfg, _ = prepared_config(tmp_path, {**row, "target": {"x": "changed"}})
    with pytest.raises(ValueError, match="approved"):
        prepare(cfg, ROOT, budget, tmp_path / "stale", approved_plan_sha256=digest)
    assert not (tmp_path / "stale").exists() and not list(tmp_path.glob(".paddle-view-*"))


def test_rejects_stale_centroids_pins_and_global_overflow(tmp_path):
    row = record([["A"], ["B"], ["C"]])
    budget = PageBudget(tokenizer(), 20)
    cfg, src = prepared_config(tmp_path, row)
    out = tmp_path / "plan.json"
    data = cfg.model_dump()
    data["dataset"]["preprocessing"]["max_source_length"] = 20
    with pytest.raises(ValueError, match="exceeds document limit"):
        prepare(TrainingConfig.model_validate(data), ROOT, budget, out)
    src.write_bytes(b" " + src.read_bytes())
    with pytest.raises(ValueError, match="differs from pin"):
        prepare(cfg, ROOT, budget, out)
    cfg, _ = prepared_config(tmp_path, {**row, "positionedText": "wrong"})
    with pytest.raises(ValueError, match="differs from native"):
        prepare(cfg, ROOT, budget, out)
    assert not out.exists()


def test_two_clipped_pages_can_resolve_document_overflow_without_hiding_later_evidence(tmp_path):
    row = record([["print", "many " * 100], ["other", "word " * 100], ["END"]])
    cfg, _ = prepared_config(tmp_path, row)
    t = tokenizer()
    frames = serialize_pages(pages_from_record(row))
    expected = "\n\n".join("\n".join(s.split("\n")[:2]) for s in frames)
    limit = len(t.encode(frames[-1]))
    doc_limit = len(t.encode(expected))
    assert len(t.encode(row["positionedText"])) > doc_limit
    data = cfg.model_dump()
    data["dataset"]["preprocessing"]["max_source_length"] = doc_limit
    out = tmp_path / "review.json"
    prepare(TrainingConfig.model_validate(data), ROOT, PageBudget(t, limit), out)
    (affected,) = json.loads(out.read_bytes())["shards"][0]["affected"]
    assert affected["view_sha256"] == sha256_bytes(expected.encode())
    assert affected["tokens"] == doc_limit
    assert [(c["page"], c["first_removed_region"]) for c in affected["cuts"]] == [(1, 1), (2, 1)]
