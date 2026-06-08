"""
Explicit RelAgent verifiers.

V_LOC validates entity extraction candidates against the caption and RDKit
localization. V_REL scores how much relationship evidence is available for the
localized candidate before Relationship Reasoning.
"""
from dataclasses import dataclass, field
import re
from typing import Any, Dict, Iterable, List, Optional

from rdkit import Chem

from relagent.localizer import localize_entities
from relagent.ontology import build_relationship_context


@dataclass
class Rejection:
    """A rejected EE entity with a machine-readable reason."""

    entity: Dict[str, Any]
    reason: str


@dataclass
class VLocResult:
    """Output of the RDKit localization verifier."""

    entities: List[Dict[str, Any]]
    rejected: List[Rejection] = field(default_factory=list)
    score: float = 0.0
    total_entities: int = 0
    accepted_entities: int = 0

    @property
    def passed(self) -> bool:
        return bool(self.entities)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "total_entities": self.total_entities,
            "accepted_entities": self.accepted_entities,
            "rejected": [
                {"entity": item.entity, "reason": item.reason} for item in self.rejected
            ],
        }


@dataclass
class VRelResult:
    """Output of the ontology/RDKit relationship verifier."""

    context: str
    score: float
    relationship_count: int
    candidate_pair_count: int

    @property
    def passed(self) -> bool:
        return self.relationship_count > 0 or self.candidate_pair_count == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "relationship_count": self.relationship_count,
            "candidate_pair_count": self.candidate_pair_count,
        }


def canonical_entity(raw: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """Normalize common EE key variants without changing values."""
    return {
        "name": raw.get("name") or raw.get("Name"),
        "smiles": raw.get("smiles") or raw.get("SMILES"),
    }


def entity_is_mentioned(name: Optional[str], caption: str) -> bool:
    """Conservative semantic relevance check against the caption text."""
    if not name or not caption:
        return False
    normalized_caption = _normalize_text(caption)
    normalized_name = _normalize_text(name)
    if not normalized_name:
        return False
    if normalized_name in normalized_caption:
        return True
    # Accept singular/plural variants such as atom/atoms and ring/rings.
    tokens = normalized_name.split()
    if tokens and tokens[-1].endswith("s"):
        singular = " ".join(tokens[:-1] + [tokens[-1].rstrip("s")])
        return bool(singular and singular in normalized_caption)
    plural = normalized_name + "s"
    return plural in normalized_caption


def smiles_is_valid(smiles: Optional[str]) -> bool:
    """Return True if RDKit can parse and sanitize an entity SMILES."""
    if not smiles:
        return False
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=True)
        return mol is not None
    except Exception:
        return False


def verify_localization(parent_smiles: str, caption: str, ee_list: Iterable[Dict[str, Any]]) -> VLocResult:
    """
    V_LOC: filter an EE candidate by semantic relevance, RDKit validity, and
    substructure localization in the parent molecule.
    """
    raw_entities = list(ee_list or [])
    total = len(raw_entities)
    rejected: List[Rejection] = []
    candidates: List[Dict[str, Optional[str]]] = []

    if Chem.MolFromSmiles(parent_smiles) is None:
        return VLocResult(
            entities=[],
            rejected=[Rejection({"smiles": parent_smiles}, "invalid_parent_smiles")],
            score=0.0,
            total_entities=total,
            accepted_entities=0,
        )

    for raw in raw_entities:
        entity = canonical_entity(raw)
        if not entity["name"] or not entity["smiles"]:
            rejected.append(Rejection(dict(raw), "missing_name_or_smiles"))
            continue
        if not entity_is_mentioned(entity["name"], caption):
            rejected.append(Rejection(entity, "name_not_mentioned_in_caption"))
            continue
        if not smiles_is_valid(entity["smiles"]):
            rejected.append(Rejection(entity, "invalid_entity_smiles"))
            continue
        candidates.append(entity)

    localized = localize_entities(parent_smiles, candidates)
    accepted: List[Dict[str, Any]] = []
    for entity in localized:
        indices = entity.get("indices")
        if not indices:
            rejected.append(
                Rejection(
                    {"name": entity.get("name"), "smiles": entity.get("smiles")},
                    "not_localized_in_parent_smiles",
                )
            )
            continue
        accepted.append(entity)

    score = len(accepted) / total if total else 0.0
    return VLocResult(
        entities=accepted,
        rejected=rejected,
        score=score,
        total_entities=total,
        accepted_entities=len(accepted),
    )


def verify_relationships(
    smiles: str,
    entities: List[Dict[str, Any]],
    relationships_dict: Optional[dict] = None,
    molonto_instance=None,
    dynamic_query: bool = False,
) -> VRelResult:
    """
    V_REL: build relationship evidence and score ontology/RDKit coverage.

    When `dynamic_query` is true and a MolSubOntoInstance is available, ontology
    lookup is done by template-instantiated SPARQL per localized entity pair.
    """
    context = build_relationship_context(
        smiles,
        entities,
        molonto_instance=molonto_instance,
        relationships_dict=relationships_dict,
        dynamic_query=dynamic_query,
    )
    relationship_count = _relationship_line_count(context)
    pair_count = _localized_pair_count(entities)
    score = relationship_count / pair_count if pair_count else 0.0
    return VRelResult(
        context=context,
        score=score,
        relationship_count=relationship_count,
        candidate_pair_count=pair_count,
    )


def verifier_score(vloc: VLocResult, vrel: VRelResult) -> float:
    """Combined BoN score used by verifier-aware selection."""
    return 0.7 * vloc.score + 0.3 * vrel.score


def _localized_pair_count(entities: List[Dict[str, Any]]) -> int:
    instance_count = sum(len(entity.get("indices") or []) for entity in entities or [])
    return instance_count * (instance_count - 1) // 2


def _relationship_line_count(context: str) -> int:
    if not context:
        return 0
    return sum(1 for line in context.splitlines() if line.strip().startswith("Relationship between "))


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
