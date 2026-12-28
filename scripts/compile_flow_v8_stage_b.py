"""Recompile the R38 evidence without replacing any frozen dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from document_ocr.synthesis.flow_v8.compiler import (
    compile_r38_flow_v8_dataset,
    load_compiled_v8_split,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New or empty directory")
    args = parser.parse_args()
    rows, manifest = compile_r38_flow_v8_dataset(
        output_dir=args.output_dir, use_guarded_cascade=True, verify_roundtrip_all=True
    )
    for split in ("train", "val"):
        expected = [r for r in rows if r.assigned_split == split]
        loaded = load_compiled_v8_split(args.output_dir, split)
        if len(loaded) != len(expected) or any(
            before.to_dict() != after.to_dict()
            for before, after in zip(expected, loaded, strict=True)
        ):
            raise ValueError(f"{split} split did not survive the serialized evidence round trip")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
