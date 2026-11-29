import pytest
from pydantic import ValidationError

from document_ocr.synthesis.curated_wording import WordingField, WordingRequest
from document_ocr.synthesis.party_boundary_contrast import BoundaryContrast


def test_contrast_changes_only_one_reviewed_wording_field():
    fields = (
        WordingField("n", "consignee name", "Example", "Keep local style.", "organization"),
        WordingField("a", "consignee postal", "Site", "Preserve city."),
    )
    request = WordingRequest("sample", "unchanged", fields)
    p = BoundaryContrast(key="a", side="address_start", word="EXPORT")
    steered = p.steer(request)
    assert steered.context == request.context and steered.fields[0] == fields[0]
    assert steered.fields[1].requirement.startswith(fields[1].requirement)
    assert fields[1].requirement == "Preserve city."
    assert p.observed("(Export Processing Zone), Lot 7")
    assert not p.observed("7 Export Processing Zone")
    assert not p.observed("EXPORTGADE 14")
    n = BoundaryContrast(key="n", side="name_end", word="HOUSE")
    assert n.observed("Northern Trade House.") and not n.observed("House Shipping Ltd")
    assert "trading name" in n.steer(request).fields[0].requirement
    for wrong in [p.model_copy(update={"key": "n"}), p.model_copy(update={"key": "absent"})]:
        with pytest.raises(ValueError):
            wrong.steer(request)
    with pytest.raises(ValueError):
        n.steer(
            WordingRequest("x", "", (WordingField("n", "shipper name", "A", "", "individual"),))
        )
    with pytest.raises(ValidationError):
        BoundaryContrast(key="n", side="name_end", word="two words")
