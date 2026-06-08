from relagent.verifiers import verify_localization


def test_v_loc_filters_invalid_and_unmentioned_entities():
    result = verify_localization(
        "c1ccccc1",
        "The molecule contains a benzene ring.",
        [
            {"name": "benzene", "smiles": "c1ccccc1"},
            {"name": "thiophene", "smiles": "c1ccsc1"},
            {"name": "benzene", "smiles": "not-a-smiles"},
        ],
    )

    assert result.passed
    assert result.accepted_entities == 1
    assert result.entities[0]["name"] == "benzene"
    assert result.entities[0]["indices"]
    assert {item.reason for item in result.rejected} == {
        "name_not_mentioned_in_caption",
        "invalid_entity_smiles",
    }
