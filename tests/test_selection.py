import pytest

from relagent.selection import select_one


def test_verifier_score_selection_uses_metadata():
    record = {
        "id": "sample",
        "outputs": ["low", "high"],
        "verifier_scores": [0.1, 0.9],
    }

    assert select_one(record, policy="verifier_score") == "high"


def test_longest_relationship_pairs_selection_parses_rel_outputs():
    record = {
        "id": "sample",
        "outputs": [
            '{"substructures": [], "relationships": []}',
            '{"substructures": [], "relationships": [{"relationship": "BondAttachment"}]}',
        ],
    }

    assert "BondAttachment" in select_one(record, policy="longest_relationship_pairs")


def test_selection_raises_on_alignment_mismatch():
    record = {
        "id": "sample",
        "outputs": ["o1", "o2"],
        "verifier_scores": [0.9],
    }
    with pytest.raises(ValueError, match="length mismatch"):
        select_one(record, policy="verifier_score")
