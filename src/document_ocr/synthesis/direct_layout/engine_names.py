"""Layout engine vocabulary shared by the compiler and lightweight OCR worker."""

from typing import Literal

StructuralEngineName = Literal[
    "flow_boxed_liner",
    "flowing_html_table",
    "preprinted_form_overlay",
    "open_boutique_bulk",
    "jinja_pool",
]

BUILTIN_STRUCTURAL_ENGINE_NAMES: tuple[StructuralEngineName, ...] = (
    "flow_boxed_liner",
    "flowing_html_table",
    "preprinted_form_overlay",
    "open_boutique_bulk",
)

STRUCTURAL_ENGINE_NAMES: tuple[StructuralEngineName, ...] = (
    *BUILTIN_STRUCTURAL_ENGINE_NAMES,
    "jinja_pool",
)
