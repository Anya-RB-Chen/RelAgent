"""
Ontology-based relationship context: use MolGenie ontology when available.
"""
import os
import pickle
from relagent.MolSubOnto import (
    MolSubOntoInstance,
    get_all_instances_and_relationships,
    find_relationship,
    find_relationship_dynamic,
)
from relagent.localizer import build_relationship_context_rdkit


def build_relationship_context(
    smiles: str,
    entities: list,
    molonto_instance=None,
    relationships_dict=None,
    molgenie_mols=None,
    molgenie_nodes=None,
    cache_dir=None,
    sample_id=None,
    dynamic_query: bool = False,
) -> str:
    """
    Build the relationship context string for the REL prompt.
    If dynamic_query and a molonto_instance are provided, instantiate the SPARQL
    template per localized pair. Otherwise use a cached relationships_dict when
    available, then fall back to RDKit-only relationship_from_indices.
    """
    if dynamic_query and molonto_instance is not None and entities:
        return _context_from_dynamic_ontology(entities, molonto_instance)
    if relationships_dict is not None and entities:
        return _context_from_ontology(entities, relationships_dict)
    return build_relationship_context_rdkit(smiles, entities)


def _context_from_ontology(entities: list, relationships_dict: dict) -> str:
    """Build context string from precomputed ontology relationships_dict."""
    entity_indices2name = {}
    for entity in entities:
        name = entity.get("name", "")
        indices_list = entity.get("indices") or []
        if not indices_list:
            continue
        for idx_tuple in indices_list:
            index_str = ",".join(map(str, sorted(idx_tuple)))
            entity_indices2name[index_str] = name

    lines = []
    mentioned = set()
    keys = list(entity_indices2name.keys())
    for i, index_a in enumerate(keys):
        for index_b in keys[i + 1 :]:
            if (index_b, index_a) in mentioned or (index_a, index_b) in mentioned:
                continue
            mentioned.add((index_a, index_b))
            mentioned.add((index_b, index_a))
            rel_label = find_relationship(relationships_dict, index_a, index_b)
            if rel_label:
                name_a = entity_indices2name[index_a]
                name_b = entity_indices2name[index_b]
                lines.append(
                    f"Relationship between {name_a} ({index_a}) and {name_b} ({index_b}): {rel_label}"
                )
    return "\n".join(lines)


def _context_from_dynamic_ontology(entities: list, molonto_instance) -> str:
    """Build context by issuing a template-instantiated SPARQL query per pair."""
    entity_indices2name = _entity_index_names(entities)
    lines = []
    mentioned = set()
    keys = list(entity_indices2name.keys())
    for i, index_a in enumerate(keys):
        for index_b in keys[i + 1 :]:
            if (index_b, index_a) in mentioned or (index_a, index_b) in mentioned:
                continue
            mentioned.add((index_a, index_b))
            mentioned.add((index_b, index_a))
            rel_label = find_relationship_dynamic(molonto_instance, index_a, index_b)
            if rel_label:
                name_a = entity_indices2name[index_a]
                name_b = entity_indices2name[index_b]
                lines.append(
                    f"Relationship between {name_a} ({index_a}) and {name_b} ({index_b}): {rel_label}"
                )
    return "\n".join(lines)


def _entity_index_names(entities: list) -> dict:
    entity_indices2name = {}
    for entity in entities:
        name = entity.get("name", "")
        indices_list = entity.get("indices") or []
        for idx_tuple in indices_list:
            index_str = ",".join(map(str, sorted(idx_tuple)))
            entity_indices2name[index_str] = name
    return entity_indices2name


def load_or_build_ontology(
    smiles: str,
    sample_id: str,
    cache_dir: str,
    all_mols,
    all_nodes_dict,
    return_instance: bool = False,
):
    """
    Load MolSubOntoInstance from cache if present, else build and cache.
    Returns (molonto, instances_dict, relationships_dict) or (None, None, None) on failure.
    """
    if all_mols is None or all_nodes_dict is None:
        return None, None, None
    os.makedirs(cache_dir, exist_ok=True)
    graph_path = os.path.join(cache_dir, f"{sample_id}.pickle")
    ontology_path = os.path.join(cache_dir, f"{sample_id}.ttl")
    inst_path = os.path.join(cache_dir, f"{sample_id}_instances.pickle")
    rel_path = os.path.join(cache_dir, f"{sample_id}_relationships.pickle")

    if os.path.exists(inst_path) and os.path.exists(rel_path):
        try:
            instances_dict = pickle.load(open(inst_path, "rb"))
            relationships_dict = pickle.load(open(rel_path, "rb"))
            if return_instance and os.path.exists(graph_path) and os.path.exists(ontology_path):
                molonto = MolSubOntoInstance(
                    smiles, all_mols, all_nodes_dict,
                    load_graph=True, graph_path=graph_path,
                    load_ontology=True, ontology_path=ontology_path,
                )
                return molonto, instances_dict, relationships_dict
            return None, instances_dict, relationships_dict
        except Exception:
            pass

    try:
        if os.path.exists(graph_path) and os.path.exists(ontology_path):
            molonto = MolSubOntoInstance(
                smiles, all_mols, all_nodes_dict,
                load_graph=True, graph_path=graph_path,
                load_ontology=True, ontology_path=ontology_path,
            )
        else:
            molonto = MolSubOntoInstance(smiles, all_mols, all_nodes_dict)
            molonto.save_graph(graph_path)
            molonto.save_ontology(ontology_path)
        instances_dict, relationships_dict = get_all_instances_and_relationships(molonto.ontology)
        pickle.dump(instances_dict, open(inst_path, "wb"))
        pickle.dump(relationships_dict, open(rel_path, "wb"))
        return molonto, instances_dict, relationships_dict
    except Exception:
        return None, None, None
