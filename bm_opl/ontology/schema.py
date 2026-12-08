"""Self-contained loader for the SWDO v1.1 clinical ontology schema (zero external repo coupling)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DEFAULT_SCHEMA_DIR = Path(__file__).resolve().parents[2] / "ontology_schema"

SCHEME_MUTUALLY_EXCLUSIVE_PAIRS = (
    ("swdo:F1_Emotion_Base6", "swdo:F1_Emotion_Finegrained"),
    ("swdo:F3_FacilitateEnvironment", "swdo:F3_Empathy_SessionGlobal"),
    ("swdo:F3_FacilitateEnvironment", "swdo:F3_Acceptance"),
)

UTTERANCE_MUTUALLY_EXCLUSIVE_PAIRS = (
    ("swdo:F3_Empathy_Utterance_AffectiveReaction", "swdo:F3_Empathy_Utterance_SympatheticTrope"),
    ("swdo:F3_Empathy_Utterance_Validation", "swdo:F3_Empathy_Utterance_SympatheticTrope"),
    ("swdo:F5_Advise_WithPermission", "swdo:F5_Advise_WithoutPermission"),
    ("swdo:F5_OARS_Question_Open", "swdo:F5_OARS_Question_Closed"),
    ("swdo:F5_OARS_Reflection_Simple", "swdo:F5_OARS_Reflection_Complex"),
    ("swdo:F6_ClarificationDelivery", "swdo:F6_ClarificationRequest_Client"),
    ("swdo:F6_PositiveAnswer", "swdo:F6_NegativeAnswer"),
)


@dataclass(frozen=True)
class Concept:
    id: str
    label: str
    facet: str
    layer: str
    parent_ids: tuple[str, ...]
    roles: tuple[str, ...]
    unit: str
    definition: str
    boundary_rules: str
    values: tuple[str, ...]
    is_container: bool

    @property
    def broader(self) -> tuple[str, ...]:
        return self.parent_ids


@dataclass(frozen=True)
class RelationAssertion:
    rel_id: str
    subject: str
    predicate: str
    object: str
    executable: bool
    adjudication_note: str


class SWDOOntology:
    """Verified in-memory representation of the SWDO v1.1 ontology."""

    def __init__(self, schema_dir: Path = DEFAULT_SCHEMA_DIR) -> None:
        self.schema_dir = Path(schema_dir)
        raw_concepts = json.loads((self.schema_dir / "canonical_concepts.json").read_text(encoding="utf-8"))
        raw_relations = json.loads((self.schema_dir / "relations.json").read_text(encoding="utf-8"))

        self.concepts: dict[str, Concept] = {}
        for item in raw_concepts:
            iri = item["id"]
            roles = tuple(item.get("roles") or ())
            self.concepts[iri] = Concept(
                id=iri,
                label=item["label"],
                facet=item["facet"],
                layer=item["layer"],
                parent_ids=tuple(item.get("parent_ids") or ()),
                roles=roles,
                unit=(item.get("unit") or {}).get("value", "unknown"),
                definition=item.get("definition", ""),
                boundary_rules=item.get("boundary_rules_v1_1", ""),
                values=tuple((item.get("values") or {}).get("items") or ()),
                is_container="organization" in roles,
            )

        self.relations: tuple[RelationAssertion, ...] = tuple(
            RelationAssertion(
                rel_id=r["rel_id"],
                subject=r["subject"],
                predicate=r["predicate"],
                object=r["object"],
                executable=bool(r.get("executable", False)),
                adjudication_note=r.get("adjudication_note", ""),
            )
            for r in raw_relations["assertions"]
        )

        self.parents: dict[str, tuple[str, ...]] = {}
        self.children: dict[str, list[str]] = {iri: [] for iri in self.concepts}
        for iri, c in self.concepts.items():
            valid_parents = tuple(p for p in c.parent_ids if p in self.concepts)
            self.parents[iri] = valid_parents
            for p in valid_parents:
                self.children[p].append(iri)

        self.operational_iris: frozenset[str] = frozenset(
            iri for iri, c in self.concepts.items() if not c.is_container
        )
        self.container_iris: frozenset[str] = frozenset(
            iri for iri, c in self.concepts.items() if c.is_container
        )
        self.parallel_scheme_pairs: tuple[tuple[str, str], ...] = tuple(
            (r.subject, r.object)
            for r in self.relations
            if r.rel_id == "REL-021" or "parallel" in r.predicate.lower()
        ) or (("swdo:F7_SuicideRisk_D4", "swdo:F7_RiskLevel_UMD4"),)
        self.mutually_exclusive_scheme_pairs = SCHEME_MUTUALLY_EXCLUSIVE_PAIRS
        self.mutually_exclusive_utterance_pairs = UTTERANCE_MUTUALLY_EXCLUSIVE_PAIRS

    def ancestors(self, iri: str) -> set[str]:
        visited: set[str] = set()
        stack = list(self.parents.get(iri, ()))
        while stack:
            cur = stack.pop()
            if cur not in visited:
                visited.add(cur)
                stack.extend(self.parents.get(cur, ()))
        return visited

    def operational_ancestors(self, iri: str) -> set[str]:
        return {a for a in self.ancestors(iri) if a in self.operational_iris}


@lru_cache(maxsize=2)
def load_ontology(schema_dir: str | Path = DEFAULT_SCHEMA_DIR) -> SWDOOntology:
    return SWDOOntology(Path(schema_dir))
