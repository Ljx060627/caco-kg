"""OpenAlex academic knowledge-graph construction (CC0) with caching."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import requests

from caco_kg.kg.graph import KnowledgeGraph
from caco_kg.kg.rules import RuleEngine, default_domain_rules
from caco_kg.qa.schema import RELATION_END_TYPE, RELATION_START_TYPE

logger = logging.getLogger(__name__)

OPENALEX_WORKS_URL = "https://api.openalex.org/works"

# Common ISO 3166-1 alpha-2 country codes -> English names (fallback to code when
# unseen)
ISO_COUNTRY_NAMES: dict[str, str] = {
    "US": "United States",
    "CN": "China",
    "GB": "United Kingdom",
    "DE": "Germany",
    "FR": "France",
    "CA": "Canada",
    "AU": "Australia",
    "JP": "Japan",
    "IN": "India",
    "IT": "Italy",
    "ES": "Spain",
    "NL": "Netherlands",
    "CH": "Switzerland",
    "SE": "Sweden",
    "KR": "South Korea",
    "SG": "Singapore",
    "IL": "Israel",
    "HK": "Hong Kong",
    "TW": "Taiwan",
    "BR": "Brazil",
    "RU": "Russia",
    "PL": "Poland",
    "AT": "Austria",
    "BE": "Belgium",
    "DK": "Denmark",
    "FI": "Finland",
    "NO": "Norway",
    "PT": "Portugal",
    "IE": "Ireland",
    "NZ": "New Zealand",
    "MX": "Mexico",
    "TR": "Turkey",
    "SA": "Saudi Arabia",
    "AE": "United Arab Emirates",
    "ZA": "South Africa",
    "MY": "Malaysia",
    "TH": "Thailand",
    "ID": "Indonesia",
    "VN": "Vietnam",
    "PK": "Pakistan",
    "IR": "Iran",
    "EG": "Egypt",
    "NG": "Nigeria",
    "KE": "Kenya",
    "AR": "Argentina",
    "CL": "Chile",
    "CO": "Colombia",
    "CZ": "Czechia",
    "GR": "Greece",
    "HU": "Hungary",
    "RO": "Romania",
    "UA": "Ukraine",
}


def _short_id(url_or_id: str) -> str:
    return str(url_or_id).rstrip("/").rsplit("/", 1)[-1]


def _get_with_backoff(
    session: requests.Session,
    params: dict[str, Any],
    max_retries: int = 5,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """GET OpenAlex API with 429/5xx exponential backoff honoring Retry-After."""
    api_key = os.environ.get("OPENALEX_API_KEY", "")
    if api_key:
        params = dict(params, api_key=api_key)
    last_err = ""
    for attempt in range(max_retries):
        try:
            resp = session.get(OPENALEX_WORKS_URL, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            last_err = f"HTTP {resp.status_code}: {resp.text[:100]}"
            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                wait_s = (
                    float(retry_after)
                    if retry_after and retry_after.isdigit()
                    else (2.0 * (2**attempt))
                )
                time.sleep(min(30.0, wait_s))
                continue
            raise RuntimeError(f"OpenAlex request failed: {last_err}")
        except requests.RequestException as exc:
            last_err = type(exc).__name__
            time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"OpenAlex failed after {max_retries} retries: {last_err}")


def fetch_openalex_corpus(
    queries: list[str] | None = None,
    subfield_ids: list[str] | None = None,
    pages_per_query: int = 3,
    per_page: int = 50,
    from_year: int = 2015,
    max_papers: int = 1200,
    max_cited_targets: int = 300,
    raw_dir: Path | str = "data/raw",
) -> list[dict[str, Any]]:
    """Fetch OpenAlex works via index ``filter`` with page-level cache.

    Uses ``primary_topic.subfield.id`` filters rather than anonymous full-text search to
    avoid shared-IP search rate limits. Every successful page/batch is persisted
    immediately to ``raw_dir`` so interrupted runs never re-request completed pages.
    """
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "CaCoKG-Research/1.0 (academic KG study)"})
    mailto = os.environ.get("OPENALEX_MAILTO", "")
    select_fields = (
        "id,display_name,publication_year,cited_by_count,doi,authorships,"
        "primary_location,topics,referenced_works,language"
    )

    def cached_get(tag: str, params: dict[str, Any]) -> dict[str, Any]:
        ckey = hashlib.sha256(
            json.dumps(params, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        fpath = raw_path / f"openalex_page_{tag}_{ckey}.json"
        if fpath.exists():
            return json.loads(fpath.read_text(encoding="utf-8"))
        p = dict(params)
        if mailto:
            p["mailto"] = mailto
        data = _get_with_backoff(session, p)
        fpath.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        time.sleep(0.35)
        return data

    works_by_id: dict[str, dict[str, Any]] = {}
    if subfield_ids:
        for sid in subfield_ids:
            for page in range(1, pages_per_query + 1):
                params = {
                    "filter": (
                        f"primary_topic.subfield.id:{sid},"
                        f"from_publication_date:{from_year}-01-01,type:article"
                    ),
                    "sort": "cited_by_count:desc",
                    "per-page": per_page,
                    "page": page,
                    "select": select_fields,
                }
                data = cached_get(f"sf{sid}", params)
                results = data.get("results", [])
                for w in results:
                    wid = w.get("id")
                    if wid and w.get("display_name"):
                        works_by_id[_short_id(wid)] = w
                logger.info(
                    "OpenAlex subfield %s page %d: got %d works (total unique %d)",
                    sid,
                    page,
                    len(results),
                    len(works_by_id),
                )
                if len(works_by_id) >= max_papers:
                    break
            if len(works_by_id) >= max_papers:
                break
    else:
        for q in queries or ["knowledge graph"]:
            for page in range(1, pages_per_query + 1):
                params = {
                    "search": q,
                    "filter": f"from_publication_date:{from_year}-01-01,type:article",
                    "per-page": per_page,
                    "page": page,
                    "select": select_fields,
                }
                data = cached_get("q" + hashlib.md5(q.encode()).hexdigest()[:6], params)
                for w in data.get("results", []):
                    wid = w.get("id")
                    if wid and w.get("display_name"):
                        works_by_id[_short_id(wid)] = w
                time.sleep(0.35)

    ref_counts: dict[str, int] = {}
    for w in works_by_id.values():
        for r in w.get("referenced_works", []):
            sid = _short_id(r)
            if sid not in works_by_id:
                ref_counts[sid] = ref_counts.get(sid, 0) + 1
    top_refs = sorted(ref_counts.items(), key=lambda kv: (-kv[1], kv[0]))[
        :max_cited_targets
    ]

    for start in range(0, len(top_refs), 50):
        batch_ids = [sid for sid, _ in top_refs[start : start + 50]]
        params = {
            "filter": "openalex_id:" + "|".join(batch_ids),
            "per-page": 50,
            "select": select_fields,
        }
        data = cached_get(f"ref{start // 50}", params)
        for w in data.get("results", []):
            wid = w.get("id")
            if wid and w.get("display_name"):
                works_by_id.setdefault(_short_id(wid), w)

    works = list(works_by_id.values())
    logger.info("Total unique OpenAlex works assembled: %d", len(works))
    session.close()
    return works


def build_openalex_kg(
    works: list[dict[str, Any]],
) -> tuple[KnowledgeGraph, dict[str, Any]]:
    """Construct typed academic KG from OpenAlex works JSON.

    Includes asserted edges plus ontology-materialized inverse ``wrote`` edges (tracked
    via ``provenance``), and runs a separate production rule engine audit whose derived
    auxiliary predicates are reported without polluting search hop edges.
    """
    kg = KnowledgeGraph()
    work_ids = {_short_id(w["id"]) for w in works if w.get("id")}

    for w in works:
        wid = w.get("id")
        if not wid or not w.get("display_name"):
            continue
        sid = _short_id(wid)
        pid = f"paper:{sid}"
        kg.add_node(
            pid,
            "Paper",
            str(w["display_name"]),
            {
                "year": w.get("publication_year"),
                "cited_by_count": w.get("cited_by_count", 0),
                "doi": w.get("doi"),
            },
        )

        # Venues
        loc = w.get("primary_location") or {}
        source = loc.get("source") if isinstance(loc, dict) else None
        if source and source.get("id") and source.get("display_name"):
            vid = "venue:" + _short_id(source["id"])
            kg.add_node(
                vid,
                "Venue",
                source["display_name"],
                {"venue_type": source.get("type", "")},
            )
            kg.add_edge(pid, "published_in", vid)

        # Topics -> Subfields -> Fields (top 2 scored topics per paper)
        topics = sorted(w.get("topics") or [], key=lambda t: -(t.get("score") or 0))[:2]
        for t in topics:
            tid = t.get("id")
            tname = t.get("display_name")
            if not tid or not tname:
                continue
            topic_nid = "topic:" + _short_id(tid)
            kg.add_node(topic_nid, "Topic", tname)
            kg.add_edge(pid, "has_topic", topic_nid)
            sub = t.get("subfield") or {}
            fld = t.get("field") or {}
            if sub.get("id") and sub.get("display_name"):
                sub_nid = "subfield:" + _short_id(sub["id"])
                kg.add_node(sub_nid, "Subfield", sub["display_name"])
                kg.add_edge(topic_nid, "in_subfield", sub_nid)
                if fld.get("id") and fld.get("display_name"):
                    fld_nid = "field:" + _short_id(fld["id"])
                    kg.add_node(fld_nid, "Field", fld["display_name"])
                    kg.add_edge(sub_nid, "in_field", fld_nid)

        # Authorships -> Authors -> Institutions -> Countries
        for au in w.get("authorships", [])[:15]:
            a = au.get("author") or {}
            if not a.get("id") or not a.get("display_name"):
                continue
            aid = "author:" + _short_id(a["id"])
            kg.add_node(aid, "Author", a["display_name"])
            kg.add_edge(pid, "authored_by", aid)
            for inst in au.get("institutions", []):
                if not inst.get("id") or not inst.get("display_name"):
                    continue
                iid = "inst:" + _short_id(inst["id"])
                kg.add_node(iid, "Institution", inst["display_name"])
                kg.add_edge(aid, "affiliated_with", iid)
                cc = inst.get("country_code")
                if cc:
                    cid = "country:" + cc
                    cname = ISO_COUNTRY_NAMES.get(cc, f"{cc} (country)")
                    kg.add_node(cid, "Country", cname)
                    kg.add_edge(iid, "located_in", cid)

    # Intra-corpus citation edges only (both endpoints are real Paper nodes)
    citation_edges = 0
    for w in works:
        wid = w.get("id")
        if not wid:
            continue
        spid = f"paper:{_short_id(wid)}"
        if spid not in kg.nodes:
            continue
        seen_targets: set[str] = set()
        for r in w.get("referenced_works", []) or []:
            rsid = _short_id(r)
            if rsid not in work_ids or rsid == _short_id(wid):
                continue
            tpid = f"paper:{rsid}"
            if tpid in kg.nodes and tpid not in seen_targets:
                seen_targets.add(tpid)
                if kg.add_edge(spid, "cites", tpid):
                    citation_edges += 1

    # RDFS domain/range annotations and owl:inverseOf materialization
    domain = dict(RELATION_START_TYPE)
    range_types = dict(RELATION_END_TYPE)
    rdfs_stats = kg.materialize_rdfs(
        subclass=[
            ("Topic", "Concept"),
            ("Subfield", "Concept"),
            ("Field", "Concept"),
        ],
        domain=domain,
        range_types=range_types,
        inverse={"authored_by": "wrote", "cites": "cited_by"},
        traversable_inverses={"wrote", "cited_by"},
    )

    # Independent production-rule forward-chaining audit (auxiliary predicates only)
    rules = [r for r in default_domain_rules() if r.rule_id != "R_coauthor"]
    engine = RuleEngine(rules, max_partial_bindings=40000)
    inf = engine.forward_chain(kg, max_rounds=4)

    stats = kg.stats()
    stats["citation_edges"] = citation_edges
    stats["rdfs_materialization"] = rdfs_stats
    stats["rule_inference_audit"] = {
        "rounds": inf.rounds,
        "total_fired": inf.total_fired,
        "num_new_auxiliary_facts": len(inf.derived_triples),
        "elapsed_ms": round(inf.elapsed_ms, 2),
        "note": (
            "Auxiliary rule facts stored outside hop traversal to prevent hop shortcuts"
        ),
    }
    # Degree summary
    out_degs = [kg.out_degree(nid) for nid in kg.nodes]
    stats["avg_out_degree"] = sum(out_degs) / max(1, len(out_degs))
    stats["max_out_degree"] = max(out_degs) if out_degs else 0
    return kg, stats


def save_kg(
    kg: KnowledgeGraph, path: Path | str, extra: dict[str, Any] | None = None
) -> None:
    """Persist KG nodes, edges, provenance and optional metadata to JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "nodes": [
            {"id": nid, "ntype": n.ntype, "name": n.name, "props": n.props}
            for nid, n in kg.nodes.items()
        ],
        "edges": [
            {"s": s, "r": r, "o": o, "source": kg.get_provenance(s, r, o)}
            for (s, r, o) in sorted(kg._edge_set)
        ],
        "extra": extra or {},
    }
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load_kg(path: Path | str) -> tuple[KnowledgeGraph, dict[str, Any]]:
    """Load KG from JSON saved by ``save_kg``."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    kg = KnowledgeGraph()
    for n in raw["nodes"]:
        kg.add_node(n["id"], n["ntype"], n["name"], n.get("props") or {})
    for e in raw["edges"]:
        kg.add_edge(e["s"], e["r"], e["o"], e.get("source", "asserted"))
    kg.inferred_edge_count = sum(
        1 for e in raw["edges"] if e.get("source", "").startswith("ontology:")
    )
    return kg, raw.get("extra", {})
