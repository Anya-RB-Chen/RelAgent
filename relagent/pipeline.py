"""
End-to-end pipeline: EE outputs -> localization -> relationship context -> REL prompts;
REL outputs -> selection -> parsed predictions.
"""
import json
import hashlib
import os
from tqdm import tqdm

from relagent.config import MOLGENIE_DIR, MOLONTO_CACHE_DIR
from relagent.util import parse_ee_output, parse_rel_output
from relagent.template import EE_TEMPLATE, REL_TEMPLATE
from relagent.selection import select_many, select_one
from relagent.verifiers import verify_localization, verify_relationships, verifier_score


def load_test_data(path: str) -> list:
    """Load molground test/val JSON. Each item: id, smiles, caption, ground_truth, optionally entity_extraction."""
    with open(path, "r") as f:
        return json.load(f)


def load_ee_outputs(path: str) -> list:
    """Load EE outputs: list of {id, outputs: [str, ...]}."""
    with open(path, "r") as f:
        return json.load(f)


def load_rel_outputs(path: str) -> list:
    """Load REL outputs: list of {id, entities?, relationships?, outputs: [str, ...]}."""
    with open(path, "r") as f:
        return json.load(f)


def _load_molgenie(molgenie_dir: str):
    """Load MolGenie pickles if present. Returns (all_mols, all_nodes_dict) or (None, None)."""
    if not molgenie_dir or not os.path.isdir(molgenie_dir):
        return None, None
    pkl_mols = os.path.join(molgenie_dir, "molgenie_all_mols.pkl")
    pkl_nodes = os.path.join(molgenie_dir, "molgenie_all_nodes_dict.pkl")
    if not os.path.isfile(pkl_mols) or not os.path.isfile(pkl_nodes):
        return None, None
    try:
        import pickle
        with open(pkl_mols, "rb") as f:
            all_mols = pickle.load(f)
        with open(pkl_nodes, "rb") as f:
            all_nodes_dict = pickle.load(f)
        return all_mols, all_nodes_dict
    except Exception:
        return None, None


def _resolve_sample_cache_key(smiles: str, sample_id: str = None) -> str:
    """Use a deterministic cache key so different molecules cannot collide."""
    if sample_id:
        return sample_id
    digest = hashlib.sha256(smiles.encode("utf-8")).hexdigest()[:16]
    return f"e2e_{digest}"


def ee_to_rel_prompts(
    test_data: list,
    ee_outputs: list,
    rel_template: str = None,
    molgenie_dir: str = None,
    molonto_cache_dir: str = None,
    dynamic_sparql: bool = False,
) -> list:
    """
    From test_data and ee_outputs, run localization and build relationship context for each
    EE candidate; produce REL prompts. Returns list of dicts:
    {id, entities_list, relationships_list, prompts_list} so that prompts_list[i] corresponds
    to entities_list[i] and relationships_list[i].
    """
    from relagent.ontology import load_or_build_ontology

    rel_template = rel_template or REL_TEMPLATE
    molonto_cache_dir = molonto_cache_dir or MOLONTO_CACHE_DIR
    all_mols, all_nodes_dict = _load_molgenie(molgenie_dir or MOLGENIE_DIR)
    ee_by_id = {x["id"]: x for x in ee_outputs}

    result = []
    for test in tqdm(test_data, desc="Building REL prompts"):
        sample_id = test["id"]
        smiles = test["smiles"]
        caption = test["caption"]
        ee_record = ee_by_id.get(sample_id)
        if not ee_record or not ee_record.get("outputs"):
            result.append({"id": sample_id, "entities_list": [], "relationships_list": [], "prompts_list": []})
            continue

        ee_candidates = []
        for raw in ee_record["outputs"]:
            parsed = parse_ee_output(raw)
            ee_candidates.append(parsed)

        entities_list = []
        relationships_list = []
        verifier_details = []
        relationships_dict = None
        molonto_instance = None
        if all_mols is not None and all_nodes_dict is not None:
            molonto_instance, _, relationships_dict = load_or_build_ontology(
                smiles, sample_id, molonto_cache_dir, all_mols, all_nodes_dict,
                return_instance=dynamic_sparql,
            )

        for ee_cand in ee_candidates:
            if ee_cand is None:
                entities_list.append(None)
                relationships_list.append(None)
                verifier_details.append({"v_loc": {"score": 0.0, "rejected": [{"reason": "parse_failed"}]}, "v_rel": None, "combined_score": 0.0})
                continue
            v_loc = verify_localization(smiles, caption, ee_cand)
            entities = v_loc.entities
            entities_list.append(entities)
            if not entities:
                relationships_list.append("")
                verifier_details.append({"v_loc": v_loc.to_dict(), "v_rel": None, "combined_score": 0.0})
                continue
            v_rel = verify_relationships(
                smiles,
                entities,
                relationships_dict=relationships_dict,
                molonto_instance=molonto_instance,
                dynamic_query=dynamic_sparql,
            )
            ctx = v_rel.context
            relationships_list.append(ctx)
            verifier_details.append({
                "v_loc": v_loc.to_dict(),
                "v_rel": v_rel.to_dict(),
                "combined_score": verifier_score(v_loc, v_rel),
            })

        prompts_list = []
        for n, (entities, rel_ctx) in enumerate(zip(entities_list, relationships_list)):
            if entities is None or rel_ctx is None:
                prompts_list.append(None)
                continue
            if not entities:
                prompts_list.append(None)
                continue
            entities_str = json.dumps(entities, indent=4)
            prompt = rel_template.format(
                smiles=smiles,
                caption=caption,
                entities=entities_str,
                relationships=rel_ctx,
            )
            prompts_list.append(prompt)

        result.append({
            "id": sample_id,
            "entities_list": entities_list,
            "relationships_list": relationships_list,
            "prompts_list": prompts_list,
            "verifier_details": verifier_details,
            "verifier_scores": [item.get("combined_score", 0.0) for item in verifier_details],
        })
    return result


def select_outputs(rel_outputs: list, policy: str = "first") -> list:
    """
    Select one output per sample from REL outputs. policy: first, majority_voting, random.
    Returns list of {id, output: str}.
    """
    return select_many(rel_outputs, policy=policy)


def parse_predictions(selected: list) -> list:
    """Parse each selected REL output string to {substructures, relationships}. Returns list of {id, graph}."""
    from relagent.util import parse_rel_output
    result = []
    for item in selected:
        g = parse_rel_output(item["output"]) if item.get("output") else None
        result.append({"id": item["id"], "graph": g})
    return result


def run_pipeline_from_ee_and_rel(
    test_path: str,
    ee_outputs_path: str,
    rel_outputs_path: str,
    output_dir: str = None,
    policy: str = "first",
    molgenie_dir: str = None,
) -> list:
    """
    Load test data, EE outputs, and REL outputs; select one output per sample; parse to graphs.
    Optionally save selected and parsed to output_dir.
    """
    test_data = load_test_data(test_path)
    ee_outputs = load_ee_outputs(ee_outputs_path)
    rel_outputs = load_rel_outputs(rel_outputs_path)
    selected = select_outputs(rel_outputs, policy=policy)
    predictions = parse_predictions(selected)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "selected_outputs.json"), "w") as f:
            json.dump(selected, f, indent=2)
        with open(os.path.join(output_dir, "predictions.json"), "w") as f:
            json.dump(predictions, f, indent=2)
    return predictions


def run_end_to_end(
    smiles: str,
    caption: str,
    llm=None,
    llm_ee=None,
    llm_rel=None,
    n_ee_samples: int = 1,
    rel_selection_policy: str = "first",
    molgenie_dir: str = None,
    molonto_cache_dir: str = None,
    sample_id: str = None,
    dynamic_sparql: bool = False,
) -> dict:
    """
    Run the full pipeline on a single input (SMILES, caption) and return the predicted graph.

    Args:
        smiles: SMILES string of the molecule.
        caption: Natural language caption.
        llm: RelAgentLLM instance (from relagent.llm) for both EE and REL generation (if llm_ee/llm_rel not provided).
        llm_ee: Optional separate RelAgentLLM instance for Entity Extraction. If None, uses `llm`.
        llm_rel: Optional separate RelAgentLLM instance for Relationship Reasoning. If None, uses `llm` or `llm_ee`.
        n_ee_samples: Number of EE samples (Best-of-N); one REL run per valid EE candidate.
        rel_selection_policy: How to pick final graph among REL outputs. See selection.SELECTION_POLICIES.
        molgenie_dir: Optional path to MolGenie pickles for ontology context.
        molonto_cache_dir: Optional cache dir for ontology artifacts.
        sample_id: Optional id for ontology cache keys. If omitted, derived from SMILES hash.

    Returns:
        Graph dict with keys "substructures" and "relationships", or None if pipeline failed.
    """
    from relagent.ontology import load_or_build_ontology
    from relagent.util import parse_rel_output

    # Resolve LLM instances: llm_ee and llm_rel take precedence
    if llm_ee is None:
        llm_ee = llm
    if llm_rel is None:
        llm_rel = llm_ee
    
    if llm_ee is None:
        raise ValueError("Either llm or llm_ee must be provided")

    sample_id = _resolve_sample_cache_key(smiles, sample_id=sample_id)
    molonto_cache_dir = molonto_cache_dir or MOLONTO_CACHE_DIR
    all_mols, all_nodes_dict = _load_molgenie(molgenie_dir or MOLGENIE_DIR)
    relationships_dict = None
    molonto_instance = None
    if all_mols is not None and all_nodes_dict is not None:
        molonto_instance, _, relationships_dict = load_or_build_ontology(
            smiles, sample_id, molonto_cache_dir, all_mols, all_nodes_dict,
            return_instance=dynamic_sparql,
        )

    # 1) Entity Extraction
    ee_raw_list = llm_ee.generate_ee(smiles, caption, n=n_ee_samples)
    ee_candidates = [parse_ee_output(raw) for raw in ee_raw_list]

    # 2) Localization + relationship context per EE candidate
    entities_list = []
    relationships_list = []
    prompts_list = []
    verifier_details = []
    for ee_cand in ee_candidates:
        if ee_cand is None:
            continue
        v_loc = verify_localization(smiles, caption, ee_cand)
        entities = v_loc.entities
        if not entities:
            continue
        v_rel = verify_relationships(
            smiles,
            entities,
            relationships_dict=relationships_dict,
            molonto_instance=molonto_instance,
            dynamic_query=dynamic_sparql,
        )
        ctx = v_rel.context
        entities_str = json.dumps(entities, indent=4)
        prompt = REL_TEMPLATE.format(
            smiles=smiles,
            caption=caption,
            entities=entities_str,
            relationships=ctx,
        )
        entities_list.append(entities)
        relationships_list.append(ctx)
        prompts_list.append(prompt)
        verifier_details.append({
            "v_loc": v_loc.to_dict(),
            "v_rel": v_rel.to_dict(),
            "combined_score": verifier_score(v_loc, v_rel),
        })

    if not prompts_list:
        return None

    # 3) Relationship Reasoning
    rel_outputs = llm_rel.generate_rel(prompts_list, use_tqdm=len(prompts_list) > 1)

    # 4) Select one output
    selection_record = {
        "id": sample_id,
        "outputs": rel_outputs,
        "entities_list": entities_list,
        "relationships_list": relationships_list,
        "verifier_details": verifier_details,
        "verifier_scores": [item.get("combined_score", 0.0) for item in verifier_details],
    }
    chosen = select_one(selection_record, policy=rel_selection_policy)

    # 5) Parse to graph
    graph = parse_rel_output(chosen)
    return graph
