from relagent.pipeline import _resolve_sample_cache_key


def test_resolve_sample_cache_key_is_stable_for_same_smiles():
    key1 = _resolve_sample_cache_key("c1ccccc1")
    key2 = _resolve_sample_cache_key("c1ccccc1")
    assert key1 == key2
    assert key1.startswith("e2e_")


def test_resolve_sample_cache_key_differs_for_different_smiles():
    key1 = _resolve_sample_cache_key("c1ccccc1")
    key2 = _resolve_sample_cache_key("CC")
    assert key1 != key2


def test_explicit_sample_id_overrides_hash():
    key = _resolve_sample_cache_key("c1ccccc1", sample_id="manual_key")
    assert key == "manual_key"
