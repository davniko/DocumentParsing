"""Steer a reviewed party slot during wording, before contacts and rendering."""

import re
from dataclasses import replace
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from document_ocr.synthesis.curated_wording import WordingRequest


class BoundaryContrast(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    key: str = Field(min_length=1)
    side: Literal["name_end", "address_start"]
    word: str = Field(pattern=r"^[A-Z]+$", min_length=2)

    def steer(self, request: WordingRequest) -> WordingRequest:
        fields = [f for f in request.fields if f.key == self.key]
        role = " name" if self.side == "name_end" else " postal"
        if len(fields) != 1 or not fields[0].role.endswith(role):
            raise ValueError("contrast has no matching reviewed party wording owner")
        field = fields[0]
        if field.identity_kind == "individual" or field.role == "contact name":
            raise ValueError("a trading name cannot replace a personal identity")
        instruction = (
            f"End the fictional trading name with the complete word {self.word}."
            if self.side == "name_end"
            else f"Start the street, building or site portion with the complete word {self.word}."
        )
        updated = replace(
            field,
            requirement=field.requirement
            + " "
            + instruction
            + " Use the local address and source casing style. The word must "
            "belong naturally to this field. Do not add a caption or move "
            "any postal or company information to another field.",
        )
        return replace(
            request, fields=tuple(updated if f.key == self.key else f for f in request.fields)
        )

    def observed(self, text: str) -> bool:
        words = re.findall(r"[^\W_]+", text.casefold())
        return bool(words) and words[-1 if self.side == "name_end" else 0] == self.word.casefold()
