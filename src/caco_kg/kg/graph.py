"""Property-graph and RDF-triple knowledge graph with lightweight RDFS materializ"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

Triple = tuple[str, str, str]


@dataclass
class KGNode:
    """A typed graph node with a human-readable name and scalar properties."""

    node_id: str
    ntype: str
    name: str
    props: dict[str, Any] = field(default_factory=dict)


class KnowledgeGraph:
    """Directed labeled multi-relational graph with provenance tracking.

    The class supports property-graph style traversal (``out_edges`` / ``in_edges``)
    alongside RDF triple access (``to_rdf_triples``), so both symbolic rule reasoning
    and state-space search operate on the same underlying knowledge base.
    """

    def __init__(self) -> None:
        self.nodes: dict[str, KGNode] = {}
        self.adj: dict[str, list[tuple[str, str]]] = {}
        self.in_adj: dict[str, list[tuple[str, str]]] = {}
        self.provenance: dict[Triple, str] = {}
        self._edge_set: set[Triple] = set()
        self.inferred_edge_count: int = 0
        self._out_deg_sorted: dict[str, float] = {}
        self._dist_cache: dict[tuple[str, str], dict[str, int]] = {}

    def add_node(
        self,
        node_id: str,
        ntype: str,
        name: str,
        props: dict[str, Any] | None = None,
    ) -> None:
        """Insert or update a node."""
        if not node_id:
            raise ValueError("node_id must be non-empty")
        if node_id in self.nodes:
            existing = self.nodes[node_id]
            existing.name = name or existing.name
            if props:
                existing.props.update(props)
            return
        self.nodes[node_id] = KGNode(node_id, ntype, name, dict(props or {}))
        self.adj[node_id] = []
        self.in_adj[node_id] = []

    def add_edge(self, s: str, rel: str, o: str, source: str = "asserted") -> bool:
        """Add a directed edge, returning True if newly created."""
        if s not in self.nodes or o not in self.nodes:
            raise KeyError(f"Edge endpoint missing: ({s}, {rel}, {o})")
        triple = (s, rel, o)
        self.provenance[triple] = source
        if triple in self._edge_set:
            return False
        self._edge_set.add(triple)
        self.adj[s].append((rel, o))
        self.in_adj[o].append((rel, s))
        self._dist_cache.clear()
        self._out_deg_sorted.clear()
        return True

    def has_edge(self, s: str, rel: str, o: str) -> bool:
        """Return whether triple ``(s, rel, o)`` is present."""
        return (s, rel, o) in self._edge_set

    def get_provenance(self, s: str, rel: str, o: str) -> str:
        """Return how a triple was obtained (``asserted`` or rule identifier)."""
        return self.provenance.get((s, rel, o), "missing")

    def out_edges(
        self,
        u: str,
        rel_filter: set[str] | frozenset[str] | None = None,
    ) -> list[tuple[str, str]]:
        """Return outgoing ``(relation, neighbor)`` pairs."""
        edges = self.adj.get(u, [])
        if rel_filter is None:
            return list(edges)
        return [(r, v) for r, v in edges if r in rel_filter]

    def in_edges(self, u: str) -> list[tuple[str, str]]:
        """Return incoming ``(relation, predecessor)`` pairs."""
        return list(self.in_adj.get(u, []))

    def node_type(self, u: str) -> str:
        """Return entity type of node ``u``."""
        return self.nodes[u].ntype

    def name(self, u: str) -> str:
        """Return display name of node ``u``."""
        return self.nodes[u].name

    def get_prop(self, u: str, key: str, default: Any = None) -> Any:
        """Read a node property."""
        return self.nodes[u].props.get(key, default)

    def out_degree(self, u: str, rel_filter: set[str] | None = None) -> int:
        """Count outgoing neighbors under optional relation filter."""
        if rel_filter is None:
            return len(self.adj.get(u, []))
        return sum(1 for r, _ in self.adj.get(u, []) if r in rel_filter)

    def to_rdf_triples(self, include_type: bool = True) -> set[Triple]:
        """Export knowledge as RDF-style triples (relations + rdf:type assertions)."""
        triples = set(self._edge_set)
        if include_type:
            for nid, node in self.nodes.items():
                triples.add((nid, "rdf:type", node.ntype))
        return triples

    def materialize_rdfs(
        self,
        subclass: list[tuple[str, str]] | None = None,
        domain: dict[str, str] | None = None,
        range_types: dict[str, str] | None = None,
        inverse: dict[str, str] | None = None,
        traversable_inverses: set[str] | None = None,
    ) -> dict[str, int]:
        """Materialize lightweight RDFS/OWL axioms with explicit provenance.

        Implements ``rdfs:subClassOf`` transitive closure on types, ``rdfs:domain``,
        ``rdfs:range`` type inference stored as node metadata, and ``owl:inverseOf``
        edge materialization (recorded with ``ontology:inverseOf(...)`` provenance).
        """
        subclass = subclass or []
        domain = domain or {}
        range_types = range_types or {}
        inverse = inverse or {}
        traversable_inverses = traversable_inverses or set()

        parents: dict[str, set[str]] = {}
        for child, parent in subclass:
            parents.setdefault(child, set()).add(parent)

        changed = True
        while changed:
            changed = False
            for child in list(parents):
                ancestors = set().union(
                    *(parents.get(p, set()) for p in list(parents[child]))
                )
                if not ancestors.issubset(parents[child]):
                    parents[child].update(ancestors)
                    changed = True

        type_inferred = 0
        for s, rel, o in list(self._edge_set):
            for node_id, t in ((s, domain.get(rel)), (o, range_types.get(rel))):
                if t and node_id in self.nodes:
                    inferred_types = self.nodes[node_id].props.setdefault(
                        "inferred_types", []
                    )
                    closure = {t} | parents.get(t, set())
                    for cls in sorted(closure):
                        if cls not in inferred_types:
                            inferred_types.append(cls)
                            type_inferred += 1

        edge_inferred = 0
        added_for_traversal = 0
        for fwd, inv in sorted(inverse.items()):
            for s, rel, o in list(self._edge_set):
                if rel != fwd:
                    continue
                if self.add_edge(o, inv, s, source=f"ontology:inverseOf({fwd})"):
                    edge_inferred += 1
                    self.inferred_edge_count += 1
                    if inv in traversable_inverses:
                        added_for_traversal += 1

        return {
            "type_assertions_added": type_inferred,
            "inverse_edges_added": edge_inferred,
            "traversable_inverse_edges_added": added_for_traversal,
        }

    def shortest_dist_to_type(
        self, target_type: str, max_depth: int = 6
    ) -> dict[str, int]:
        """Compute exact multi-source BFS distances to nodes of ``target_type``.

        Used by structural heuristics; cached per ``(target_type, max_depth)`` and
        invalidated whenever an edge is added.
        """
        key = (target_type, max_depth)
        if key in self._dist_cache:
            return self._dist_cache[key]
        dist: dict[str, int] = {}
        queue: deque[str] = deque()
        for nid, node in self.nodes.items():
            if node.ntype == target_type:
                dist[nid] = 0
                queue.append(nid)
        while queue:
            cur = queue.popleft()
            d = dist[cur]
            if d >= max_depth:
                continue
            for _, prev in self.in_adj.get(cur, []):
                if prev not in dist:
                    dist[prev] = d + 1
                    queue.append(prev)
        self._dist_cache[key] = dist
        return dist

    def stats(self) -> dict[str, Any]:
        """Summarize entity counts by type and relation counts."""
        by_type: dict[str, int] = {}
        for node in self.nodes.values():
            by_type[node.ntype] = by_type.get(node.ntype, 0) + 1
        by_rel: dict[str, int] = {}
        for _, rel, _ in self._edge_set:
            by_rel[rel] = by_rel.get(rel, 0) + 1
        return {
            "num_entities": len(self.nodes),
            "num_edges": len(self._edge_set),
            "num_inferred_edges": self.inferred_edge_count,
            "entities_by_type": dict(sorted(by_type.items())),
            "edges_by_relation": dict(sorted(by_rel.items())),
        }

    def subgraph_payload(
        self,
        node_ids: list[str] | set[str],
        highlight_nodes: set[str] | None = None,
        highlight_edges: set[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Build JSON-serializable subgraph for frontend visualization."""
        wanted = [nid for nid in dict.fromkeys(node_ids) if nid in self.nodes][:80]
        wset = set(wanted)
        nodes = []
        for nid in wanted:
            node = self.nodes[nid]
            nodes.append(
                {
                    "id": nid,
                    "name": node.name,
                    "type": node.ntype,
                    "in_highlight": bool(highlight_nodes and nid in highlight_nodes),
                }
            )
        links = []
        hl_edges = highlight_edges or set()
        for u in wanted:
            for rel, v in self.adj.get(u, []):
                if v in wset:
                    links.append(
                        {
                            "source": u,
                            "target": v,
                            "relation": rel,
                            "highlight": (u, v) in hl_edges,
                            "provenance": self.get_provenance(u, rel, v),
                        }
                    )
        return {"nodes": nodes, "links": links[:250]}
