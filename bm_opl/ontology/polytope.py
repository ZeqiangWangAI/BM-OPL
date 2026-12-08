"""SWDO v1.1 operational constraint polytope decomposition and integrality verifier."""

from __future__ import annotations

import itertools
import json
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bm_opl.ontology.schema import SWDOOntology as Ontology
from bm_opl.ontology.schema import load_ontology as load_sys1_ontology


@dataclass(frozen=True)
class PolytopeComponent:
    """One connected constraint subgraph A @ p <= b over p in (0, 1)^d."""

    component_id: int
    iris: tuple[str, ...]
    A: np.ndarray  # shape (m, d), float64
    b: np.ndarray  # shape (m,), float64
    constraint_labels: tuple[str, ...]

    @property
    def dim(self) -> int:
        return len(self.iris)

    @property
    def num_constraints(self) -> int:
        return int(self.A.shape[0])


@dataclass(frozen=True)
class SWDOPolytope:
    """Full decomposition of the 150 operational SWDO concepts into independent components."""

    operational_iris: tuple[str, ...]
    iri_to_index: dict[str, int]
    isolated_iris: tuple[str, ...]
    components: tuple[PolytopeComponent, ...]
    iri_to_component: dict[str, int]

    def summary(self) -> dict[str, Any]:
        return {
            "num_operational": len(self.operational_iris),
            "num_isolated": len(self.isolated_iris),
            "num_components": len(self.components),
            "max_component_dim": max((c.dim for c in self.components), default=1),
            "components": [
                {
                    "id": c.component_id,
                    "dim": c.dim,
                    "num_constraints": c.num_constraints,
                    "iris": list(c.iris),
                    "constraints": list(c.constraint_labels),
                }
                for c in self.components
            ],
        }

    def save_json(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.summary()
        for comp_dict, comp in zip(payload["components"], self.components, strict=True):
            comp_dict["A"] = comp.A.tolist()
            comp_dict["b"] = comp.b.tolist()
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_swdo_polytope(
    ontology: Ontology | None = None,
    granularity: str = "session",
) -> SWDOPolytope:
    """Construct minimal, non-redundant linear inequalities for SWDO v1.1 operational concepts.

    Granularity-aware dual polytopes (both strictly Totally Unimodular):
      - granularity="session":
          1. All direct operational parent-child entailments: p_child - p_parent <= 0
          2. Scheme-level mutual exclusion pairs (SCHEME_MUTUALLY_EXCLUSIVE_PAIRS): p_a + p_b <= 1
          (Utterance-level sibling splits such as Open/Closed questions or Simple/Complex
           reflections can legitimately co-occur across different turns of the same session,
           so at session granularity only their parent entailments p_a <= p_v, p_b <= p_v hold.)
      - granularity="turn":
          1. Direct operational parent-child entailments: p_child - p_parent <= 0
          2. Both utterance-level and scheme-level mutual exclusion pairs (tightened to
             p_a + p_b - p_v <= 0 when sharing operational parent v).
      - REL-021 parallel ordinal schemes (D4 vs UMD4) remain explicitly unlinked in both.
    """
    if granularity not in ("session", "turn"):
        raise ValueError(f"Unsupported polytope granularity: {granularity}")
    ont = ontology or load_sys1_ontology()
    op_iris = tuple(sorted(ont.operational_iris))
    op_set = set(op_iris)
    iri_to_idx = {iri: idx for idx, iri in enumerate(op_iris)}

    # Guard REL-021 parallel scheme independence.
    parallel_pairs = {frozenset(pair) for pair in ont.parallel_scheme_pairs}

    raw_constraints: list[tuple[dict[str, float], float, str]] = []
    covered_entailments: set[tuple[str, str]] = set()

    # 1. Mutual exclusion constraints matching the target granularity.
    if granularity == "turn":
        mutex_pairs = ont.mutually_exclusive_utterance_pairs + ont.mutually_exclusive_scheme_pairs
    else:
        mutex_pairs = ont.mutually_exclusive_scheme_pairs
    seen_mutex: set[frozenset[str]] = set()
    for a, b in mutex_pairs:
        if a not in op_set or b not in op_set:
            continue
        pair_key = frozenset((a, b))
        if pair_key in seen_mutex:
            continue
        if pair_key in parallel_pairs:
            raise ValueError(f"REL-021 violation: parallel scheme pair {a}, {b} marked mutex")
        seen_mutex.add(pair_key)

        shared_op_parents = sorted(
            (set(ont.parents[a]) & set(ont.parents[b])) & op_set
        )
        if shared_op_parents:
            for parent in shared_op_parents:
                raw_constraints.append(
                    ({a: 1.0, b: 1.0, parent: -1.0}, 0.0, f"mutex_parent:{a}+{b}<={parent}")
                )
                covered_entailments.add((a, parent))
                covered_entailments.add((b, parent))
        else:
            raw_constraints.append(({a: 1.0, b: 1.0}, 1.0, f"mutex:{a}+{b}<=1"))

    # 2. Direct operational parent-child entailment constraints not already tightened by mutex_parent.
    for iri in op_iris:
        for parent in ont.parents[iri]:
            if parent not in op_set:
                continue
            if frozenset((iri, parent)) in parallel_pairs:
                continue
            if (iri, parent) in covered_entailments:
                continue
            raw_constraints.append(({iri: 1.0, parent: -1.0}, 0.0, f"entail:{iri}<={parent}"))

    # 3. Connected-component decomposition across involved nodes.
    adj: dict[str, set[str]] = defaultdict(set)
    for coeffs, _, _ in raw_constraints:
        nodes = list(coeffs.keys())
        for u in nodes:
            for v in nodes:
                if u != v:
                    adj[u].add(v)

    visited: set[str] = set()
    isolated: list[str] = []
    comp_node_lists: list[tuple[str, ...]] = []
    for iri in op_iris:
        if iri in visited:
            continue
        if not adj[iri]:
            visited.add(iri)
            isolated.append(iri)
            continue
        queue = deque([iri])
        visited.add(iri)
        nodes = []
        while queue:
            cur = queue.popleft()
            nodes.append(cur)
            for nxt in sorted(adj[cur]):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        comp_node_lists.append(tuple(sorted(nodes)))

    # 4. Build local (A_r, b_r) matrices per non-trivial component.
    components: list[PolytopeComponent] = []
    iri_to_comp: dict[str, int] = {}
    for comp_id, nodes in enumerate(comp_node_lists):
        node_set = set(nodes)
        local_idx = {iri: i for i, iri in enumerate(nodes)}
        rows: list[np.ndarray] = []
        rhs: list[float] = []
        labels: list[str] = []
        for coeffs, bound, lbl in raw_constraints:
            if set(coeffs.keys()).issubset(node_set):
                row = np.zeros(len(nodes), dtype=np.float64)
                for iri, val in coeffs.items():
                    row[local_idx[iri]] = val
                rows.append(row)
                rhs.append(bound)
                labels.append(lbl)
        comp = PolytopeComponent(
            component_id=comp_id,
            iris=nodes,
            A=np.vstack(rows),
            b=np.array(rhs, dtype=np.float64),
            constraint_labels=tuple(labels),
        )
        components.append(comp)
        for iri in nodes:
            iri_to_comp[iri] = comp_id

    return SWDOPolytope(
        operational_iris=op_iris,
        iri_to_index=iri_to_idx,
        isolated_iris=tuple(sorted(isolated)),
        components=tuple(components),
        iri_to_component=iri_to_comp,
    )


def _is_totally_unimodular_ghouila_houri(A: np.ndarray) -> bool:
    """Exact Ghouila-Houri characterization of Total Unimodularity for small matrices.

    A {-1, 0, 1} matrix A (m x d) is TU iff every subset R of rows can be signed
    with s_r in {-1, +1} such that sum_{r in R} s_r A_r has all entries in {-1, 0, +1}.
    By symmetry we check whichever of m or d is smaller.
    """
    M = A if A.shape[0] <= A.shape[1] else A.T
    k = M.shape[0]
    if not np.all(np.isin(M, (-1.0, 0.0, 1.0))):
        return False
    M_int = M.astype(np.int64)
    for r in range(1, k + 1):
        for subset in itertools.combinations(range(k), r):
            sub = M_int[list(subset)]
            found = False
            # Fix first sign to +1 by global sign symmetry.
            for rest in itertools.product((-1, 1), repeat=r - 1):
                signs = np.array((1,) + rest, dtype=np.int64)
                comb = signs @ sub
                if np.all(np.abs(comb) <= 1):
                    found = True
                    break
            if not found:
                return False
    return True


def verify_component_integrality(comp: PolytopeComponent, tol: float = 1e-9) -> dict[str, Any]:
    """Mechanically verify that L_r = {p in [0,1]^d : A_r p <= b_r} has only {0,1} vertices.

    For d <= 8 (all SWDO components), enumerates every basic feasible vertex directly and
    verifies exact equality with all valid {0,1}^d configurations Omega_r, plus TU check.
    """
    d = comp.dim
    A_full = np.vstack([comp.A, np.eye(d, dtype=np.float64), -np.eye(d, dtype=np.float64)])
    b_full = np.concatenate([comp.b, np.ones(d, dtype=np.float64), np.zeros(d, dtype=np.float64)])
    m_full = A_full.shape[0]

    # Exact TU check when min(m, d) <= 10.
    is_tu: bool | None = None
    if min(comp.A.shape) <= 10:
        is_tu = _is_totally_unimodular_ghouila_houri(comp.A)

    # Enumerate valid integer states Omega_r in {0, 1}^d.
    valid_int_states: set[tuple[int, ...]] = set()
    if d <= 16:
        for bits in itertools.product((0, 1), repeat=d):
            vec = np.array(bits, dtype=np.float64)
            if np.all(comp.A @ vec <= comp.b + tol):
                valid_int_states.add(bits)

    # Exact vertex enumeration for small polytopes via basic feasible solutions.
    fractional_vertices: list[list[float]] = []
    integral_vertices: set[tuple[int, ...]] = set()
    if d <= 8 and m_full <= 24:
        for row_idx in itertools.combinations(range(m_full), d):
            sub_A = A_full[list(row_idx)]
            if abs(float(np.linalg.det(sub_A))) < 1e-10:
                continue
            v = np.linalg.solve(sub_A, b_full[list(row_idx)])
            if np.all(A_full @ v <= b_full + tol):
                dist_int = np.max(np.minimum(np.abs(v), np.abs(1.0 - v)))
                if dist_int > tol:
                    fractional_vertices.append(np.round(v, 6).tolist())
                else:
                    integral_vertices.add(tuple(int(round(x)) for x in v))
        exact_match_omega = integral_vertices == valid_int_states
    else:
        # Fallback for any larger component: Ghouila-Houri TU guarantees integrality via Hoffman-Kruskal.
        exact_match_omega = bool(is_tu)

    return {
        "component_id": comp.component_id,
        "dim": d,
        "num_constraints": comp.num_constraints,
        "iris": list(comp.iris),
        "is_totally_unimodular": is_tu,
        "num_valid_binary_states": len(valid_int_states),
        "num_enumerated_integral_vertices": len(integral_vertices),
        "fractional_vertices": fractional_vertices,
        "exact_conv_hull": (len(fractional_vertices) == 0) and exact_match_omega,
    }


def verify_polytope_integrality(polytope: SWDOPolytope) -> dict[str, Any]:
    """Run mechanical integrality & TU verification over every non-trivial SWDO component."""
    reports = [verify_component_integrality(c) for c in polytope.components]
    non_integral = [r for r in reports if not r["exact_conv_hull"]]
    return {
        "all_integral": len(non_integral) == 0,
        "num_non_integral": len(non_integral),
        "num_components": len(reports),
        "max_component_dim": max((r["dim"] for r in reports), default=1),
        "components": reports,
    }


if __name__ == "__main__":
    poly = build_swdo_polytope()
    report = verify_polytope_integrality(poly)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["all_integral"]:
        raise SystemExit(1)
