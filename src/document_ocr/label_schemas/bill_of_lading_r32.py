"""R32 decoder view; printed OCR and historical V7 labels retain their spelling."""

import re
from copy import deepcopy
from typing import Annotated

from pydantic import Field, StringConstraints

from document_ocr.label_schemas.bill_of_lading_v7 import (
    BillOfLadingExtractionV7DirectTarget,
)
from document_ocr.label_schemas.bill_of_lading_v7 import (
    GoodsItemDetailsV7 as HistoricalGoods,
)

_HS_PATTERN = r"^[0-9]{6,18}$"
_PRINTED = re.compile(r"[0-9]+(?:[ .,:-]+[0-9]+)*", re.ASCII)
_STRIP_SEPARATORS = str.maketrans("", "", " .,:-")


def decoder_hs(printed: str) -> str:
    """Project one already-owned HS entry, never parse or join a free-text list."""
    if not _PRINTED.fullmatch(printed):
        raise ValueError(f"unexpected HS presentation: {printed!r}")
    digits = printed.translate(_STRIP_SEPARATORS)
    if not re.fullmatch(_HS_PATTERN, digits):
        raise ValueError(f"HS digit count outside the R32 contract: {printed!r}")
    return digits


def project_printed_target(historical: dict) -> dict:
    """Project an owned V7 decoder target without mutating the source or literal text."""
    ret = deepcopy(historical)
    for item in ret.get("goodsItemDetails", []):
        if "hsCodes" in item:
            item["hsCodes"] = list(dict.fromkeys(decoder_hs(code) for code in item["hsCodes"]))
    return ret


class GoodsItemDetailsV7(HistoricalGoods):
    """R32 goods with the same nested-definition key as V7."""

    hsCodes: tuple[Annotated[str, StringConstraints(pattern=_HS_PATTERN)], ...] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Distinct source-supported HS/customs codes in first occurrence order. Emit "
            "6 to 18 ASCII digits per code, retaining leading zeros. Remove printed "
            "spaces, dots, colons, commas and hyphens within an identified code only. "
            "Never join different codes, pad, truncate, or infer a code from the goods."
        ),
    )


class BillOfLadingR32DirectTarget(BillOfLadingExtractionV7DirectTarget):
    """R32 direct decoder target with digits-only HS entries."""

    goodsItemDetails: tuple[GoodsItemDetailsV7, ...] | None = Field(
        default=None,
        min_length=1,
        description=BillOfLadingExtractionV7DirectTarget.model_fields[
            "goodsItemDetails"
        ].description,
    )
