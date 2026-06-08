"""Best-of-N selection policies for RelAgent."""
import random
from typing import Any, Dict, List, Optional

from relagent.util import parse_rel_output


SELECTION_POLICIES = [
    "first",
    "majority_voting",
    "random",
    "verifier_score",
    "most_relation_retrieved",
    "least_failed_localization",
    "longest_relationship_pairs",
    "similarity_based",
]


def select_one(record: Dict[str, Any], policy: str = "first", seed: int = 42) -> Optional[str]:
    """Select one REL output from a sample record."""
    outputs = record.get("outputs") or []
    if not outputs:
        return None
    _validate_alignment(record, outputs)
    nonempty = [output for output in outputs if output]
    if not nonempty:
        return outputs[0]

    if policy == "first":
        return nonempty[0]
    if policy == "majority_voting":
        counts = {}
        for output in nonempty:
            counts[output] = counts.get(output, 0) + 1
        return max(counts, key=counts.get)
    if policy == "random":
        rng = random.Random(seed)
        return rng.choice(nonempty)
    if policy in {"verifier_score", "similarity_based"}:
        if policy == "similarity_based" and record.get("similarity_scores"):
            return _select_by_index(record, _best_numeric_index(record.get("similarity_scores") or []))
        # similarity_based is implemented as verifier_score unless optional
        # retrieval metadata is supplied by an external caller.
        return _select_by_index(record, _best_verifier_index(record, outputs))
    if policy == "most_relation_retrieved":
        return _select_by_index(record, _best_relationship_context_index(record, outputs))
    if policy == "least_failed_localization":
        return _select_by_index(record, _least_failed_localization_index(record, outputs))
    if policy == "longest_relationship_pairs":
        return _select_by_index(record, _longest_relationship_output_index(outputs))
    return nonempty[0]


def select_many(rel_outputs: List[Dict[str, Any]], policy: str = "first", seed: int = 42) -> List[Dict[str, Any]]:
    """Select one output per sample."""
    selected = []
    for record in rel_outputs:
        selected.append({"id": record["id"], "output": select_one(record, policy=policy, seed=seed)})
    return selected


def _select_by_index(record: Dict[str, Any], index: Optional[int]) -> Optional[str]:
    outputs = record.get("outputs") or []
    if index is None or index >= len(outputs):
        return next((output for output in outputs if output), None)
    if outputs[index] is None:
        return next((output for output in outputs if output), None)
    return outputs[index]


def _best_verifier_index(record: Dict[str, Any], outputs: List[str]) -> Optional[int]:
    scores = record.get("verifier_scores") or []
    if scores:
        return max(range(len(scores)), key=lambda i: scores[i] if i < len(scores) else -1)
    details = record.get("verifier_details") or []
    if details:
        def score_at(i):
            item = details[i] if i < len(details) else {}
            return item.get("combined_score", -1)
        return max(range(len(details)), key=score_at)
    return _best_relationship_context_index(record, outputs)


def _validate_alignment(record: Dict[str, Any], outputs: List[str]) -> None:
    """Fail fast when metadata/output lengths cannot support indexed selection."""
    expected = len(outputs)
    for key in ("verifier_scores", "verifier_details", "relationships_list", "entities_list", "similarity_scores"):
        values = record.get(key)
        if values is None:
            continue
        if not isinstance(values, list):
            raise ValueError(f"{key} must be a list when provided.")
        if len(values) not in (0, expected):
            sample_id = record.get("id", "<unknown>")
            raise ValueError(
                f"Selection metadata length mismatch for sample {sample_id}: "
                f"{key} has {len(values)} entries but outputs has {expected}. "
                "Preserve BoN candidate slot alignment (including null placeholders)."
            )


def _best_numeric_index(scores: List[float]) -> Optional[int]:
    if not scores:
        return None
    return max(range(len(scores)), key=lambda i: scores[i])


def _best_relationship_context_index(record: Dict[str, Any], outputs: List[str]) -> Optional[int]:
    relationships = record.get("relationships_list") or record.get("relationships") or []
    if not relationships:
        return _longest_relationship_output_index(outputs)
    return max(range(len(relationships)), key=lambda i: _context_line_count(relationships[i]))


def _least_failed_localization_index(record: Dict[str, Any], outputs: List[str]) -> Optional[int]:
    details = record.get("verifier_details") or []
    if details:
        def failures_at(i):
            item = details[i] if i < len(details) else {}
            vloc = item.get("v_loc") or {}
            return vloc.get("total_entities", 0) - vloc.get("accepted_entities", 0)
        return min(range(len(details)), key=failures_at)

    entities_list = record.get("entities_list") or record.get("entities") or []
    if not entities_list:
        return _longest_relationship_output_index(outputs)

    def failed_count(entities):
        if entities is None:
            return 10**9
        return sum(1 for entity in entities if not entity.get("indices"))

    return min(range(len(entities_list)), key=lambda i: failed_count(entities_list[i]))


def _longest_relationship_output_index(outputs: List[str]) -> Optional[int]:
    if not outputs:
        return None
    return max(range(len(outputs)), key=lambda i: _parsed_relationship_count(outputs[i]))


def _parsed_relationship_count(output: str) -> int:
    graph = parse_rel_output(output) if output else None
    if not graph:
        return -1
    return len(graph.get("relationships") or [])


def _context_line_count(context: Any) -> int:
    if isinstance(context, list):
        return len(context)
    if not isinstance(context, str):
        return 0
    return sum(1 for line in context.splitlines() if line.strip().startswith("Relationship between "))


def morgan_tanimoto_similarity(smiles_a: str, smiles_b: str, radius: int = 2, n_bits: int = 1024) -> float:
    """Optional Morgan/ECFP similarity helper used by notebook-style selection."""
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem
        mol_a = Chem.MolFromSmiles(smiles_a)
        mol_b = Chem.MolFromSmiles(smiles_b)
        if mol_a is None or mol_b is None:
            return 0.0
        fp_a = AllChem.GetMorganFingerprintAsBitVect(mol_a, radius, nBits=n_bits)
        fp_b = AllChem.GetMorganFingerprintAsBitVect(mol_b, radius, nBits=n_bits)
        return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))
    except Exception:
        return 0.0
