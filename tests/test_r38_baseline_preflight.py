"""Private-data-free coverage for the matched donor preflight."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from document_ocr.spatial_inputs.paddle import pages_from_record, serialize
from document_ocr.training.config import load_training_config
from scripts.r38_baseline import preflight as gate

ROOT = Path(__file__).resolve().parents[1]


def digest(txt: str) -> str:
    return hashlib.sha256(txt.encode()).hexdigest()


@pytest.fixture(scope="module")
def byte_tokenizer():
    """Offline deterministic UTF-8 bytes with production fast-tokenizer interfaces."""
    from transformers import PreTrainedTokenizerFast

    specials = ["<pad>", "<eos>", "<bos>"]
    vocab = {
        ch: i for i, ch in enumerate([*specials, *sorted(pre_tokenizers.ByteLevel.alphabet())])
    }
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token=specials[0], eos_token=specials[1], bos_token=specials[2]
    )


@pytest.fixture
def checker(monkeypatch, byte_tokenizer):
    monkeypatch.setattr(gate, "_tokenizer", lambda root: byte_tokenizer)
    return gate.Preflight(project_root=ROOT)


def row(identifier: str = "123", *, note: str = "Fictional test"):
    data = {
        "documentId": f"test-{identifier}",
        "sourceDocumentId": "source1",
        "pages": [
            {
                "index": 0,
                "width": 100,
                "height": 100,
                "regions": [
                    {"index": 0, "box": [1, 1, 80, 40], "text": f"Bill {identifier}"},
                    {"index": 1, "box": [2, 50, 82, 60], "text": note},
                ],
            }
        ],
        "target": {"billOfLadingNumber": identifier, "negotiability": None},
    }
    resync(data)
    return data


def resync(data):
    data["joinedRawText"] = serialize(pages_from_record(data), geometry="none")
    data["joinedRawTextSha256"] = digest(data["joinedRawText"])


def test_scoring_families_and_repeated_source(checker):
    first = checker.check(row(note="café"))
    assert first["eligible"]
    assert first["selfComposite"] == pytest.approx(1 / 3)
    assert first["scorerFacts"]["category"] == first["scorerFacts"]["cargo"] == 0
    assert first["targetTokens"] == len(checker.task.serialize_target(row()["target"]).encode()) + 1
    assert first["sourceTokens"] == len(row(note="café")["joinedRawText"].encode())
    data = row("2")
    data["target"]["documentType"] = "BILL_OF_LADING"
    assert checker.check(data)["scorerFacts"]["category"] == 1
    assert checker.summary()["eligible"] == 2


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("sourceDocumentId", " ", "invalid_sourceDocumentId"),
        ("documentId", None, "invalid_documentId"),
        ("joinedRawTextSha256", "0" * 64, "raw_hash_mismatch"),
        ("joinedRawText", "stale", "raw_text_mismatch"),
        ("target", {}, "missing_target"),
        ("target", {"billOfLadingNumber": "123"}, "invalid_r35_target"),
        (
            "target",
            {"negotiability": None, "billOfLadingNumber": "123", "bookingNumber": None},
            "invalid_r35_target",
        ),
        ("target", {"negotiability": None, "documentType": "WAYBILL"}, "invalid_r35_target"),
        ("pages", [], "missing_pages"),
    ],
)
def test_bad_row_does_not_consume_identity(checker, field, value, code):
    assert checker.check({**row(), field: value})["reasons"] == [code]
    assert checker.check(row())["eligible"]


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("index", 1, "invalid_paddle"),
        ("box", [True, 1, 20, 20], "invalid_box"),
        ("box", [12, 12, 12, 22], "invalid_paddle"),
        ("box", [12, 12, 101, 22], "invalid_paddle"),
        ("text", "embedded\nline", "invalid_paddle"),
    ],
)
def test_corrupt_geometry(checker, field, value, code):
    r = row()
    r["pages"][0]["regions"][0][field] = value
    assert checker.check(r)["reasons"] == [code]


def test_cross_group_and_payload_collisions(checker):
    assert checker.check(row())["eligible"]
    r = row("different")
    r["sourceDocumentId"] = "other"
    r["target"]["billOfLadingNumber"] = "\uff112-3"
    assert checker.check(r)["duplicatesOf"] == {"bill": 1}
    r = row()
    r["documentId"] = "copy"
    d = checker.check(r)
    assert d["duplicatesOf"] == {"bill": 1, "raw": 1, "encoder": 1, "target": 1}
    r["pages"][0]["regions"][0]["box"][0] += 1
    assert set(checker.check(r)["duplicatesOf"]) == {"bill", "raw", "target"}
    r = row("different")
    r["documentId"] = row()["documentId"]
    assert checker.check(r)["duplicatesOf"] == {"documentId": 1}
    assert checker.check(row("different"))["eligible"]


def test_page_cut_separate_from_document_overflow(checker):
    pre = checker.config.dataset.preprocessing
    r = row(note="a" * pre.max_page_tokens)
    receipt = checker.check(r)
    assert receipt["reasons"] == ["page_cut"]
    (c,) = receipt["pageCuts"]
    assert c["page"] == 1 and c["first_removed_region"] == 1
    assert c["removed_raw_text_sha256"] == digest("a" * pre.max_page_tokens)
    assert c["tokens"] > pre.max_page_tokens >= c["kept_tokens"]
    r = row(note="a" * 5000)
    r["pages"] = [dict(r["pages"][0], index=i) for i in range(4)]
    resync(r)
    assert checker.check(r)["reasons"] == ["source_overflow"]


def test_target_limits_are_inclusive_with_eos(checker):
    limit = checker.config.dataset.preprocessing.max_target_length
    data = row()
    size = len(checker.task.serialize_target(data["target"])) + 1
    data["target"]["billOfLadingNumber"] += "X" * (limit - size)
    over = dict(data["target"])
    over["billOfLadingNumber"] += "X"
    assert checker.check(dict(data, target=over))["reasons"] == ["target_overflow"]
    r = checker.check(data)
    assert r["eligible"] and r["warnings"] == ["generation_budget"] and r["targetTokens"] == limit


def test_bad_json_rejected_and_bound_reports(checker, tmp_path):
    inp = tmp_path / "input.jsonl"
    inp.write_bytes(
        b'{"a":{"x":1,"x":2}}\n{"x":NaN}\n\xff\n[]\n' + json.dumps(row()).encode() + b"\n"
    )
    out = tmp_path / "private"
    report = gate.audit_file(project_root=ROOT, source=inp, output=out, training_config=True)
    assert report["records"] == 5 and report["eligible"] == 1
    assert report["reasons"] == dict(
        duplicate_json_key=1, nonfinite_json=1, invalid_json=1, invalid_record=1
    )
    assert report["configurationBlocked"] and not (out / "training.yaml").exists()
    assert report["sourceSha256"] == hashlib.sha256(inp.read_bytes()).hexdigest()
    assert (
        report["receiptsSha256"]
        == hashlib.sha256((out / "receipts.jsonl").read_bytes()).hexdigest()
    )
    assert json.loads((out / "summary.json").read_text()) == report
    with pytest.raises(FileExistsError):
        gate.audit_file(project_root=ROOT, source=inp, output=out)


def test_complete_configuration(checker, tmp_path):
    inp = tmp_path / "training.jsonl"
    out = tmp_path / "reports"
    inp.write_text("".join(json.dumps(row(str(i))) + "\n" for i in range(1488)))
    report = gate.audit_file(project_root=ROOT, source=inp, output=out, training_config=True)
    assert report["allEligible"] and report["records"] == 1488
    cfg = load_training_config(out / "training.yaml")
    base = checker.config
    assert cfg.model == base.model and cfg.evaluation == base.evaluation
    assert cfg.dataset.preprocessing == base.dataset.preprocessing
    assert cfg.dataset.splits.validation == base.dataset.splits.validation
    assert cfg.dataset.splits.test == base.dataset.splits.test
    assert cfg.optimization == base.optimization
    assert cfg.checkpoint == base.checkpoint.model_copy(
        update={
            "load_best_model_at_end": False,
            "metric_for_best_model": None,
            "greater_is_better": None,
        }
    )
    assert cfg.checkpoint.steps == cfg.evaluation.steps == 62
    assert cfg.run.run_id != base.run.run_id
    assert cfg.peft.adapter_name != base.peft.adapter_name
    (source,) = cfg.dataset.splits.train
    assert source.sha256 == report["sourceSha256"] and source.records == 1488
    assert Path(source.path) == inp
    assert report["trainingConfigSha256"] == digest((out / "training.yaml").read_text())


def test_reserved_tokens_block_loss_in_each_direction(checker):
    assert checker.check(row(note="literal <eos> in OCR"))["reasons"] == ["source_token_loss"]
    clean = row()
    clean["target"]["billOfLadingNumber"] = "X<eos>"
    assert checker.check(clean)["reasons"] == ["reserved_target_token"]


def test_training_only_if_complete(checker, tmp_path):
    source = tmp_path / "short.jsonl"
    source.write_text(json.dumps(row()) + "\n")
    out = tmp_path / "out"
    short = gate.audit_file(project_root=ROOT, source=source, output=out, training_config=True)
    assert short["allEligible"] and short["configurationBlocked"]
    assert not (out / "training.yaml").exists()
    source.write_text("")
    empty = gate.audit_file(project_root=ROOT, source=source, output=tmp_path / "empty")
    assert not empty["allEligible"]
