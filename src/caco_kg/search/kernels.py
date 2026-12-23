"""Breadth-first search, A* search, and Monte Carlo Tree Search on KG state space."""

from __future__ import annotations

import heapq
import math
import random
import time
from collections import deque
from dataclasses import dataclass, field

from caco_kg.search.heuristics import (
    HeuristicFunction,
    SearchContext,
    build_feature_vector,
    legal_actions,
)


@dataclass
class CandidatePath:
    """A terminal candidate path discovered by a search kernel."""

    nodes: tuple[str, ...]
    relations: tuple[str, ...]
    score: float
    expansions_at_found: int


@dataclass
class SearchResult:
    """Result returned by any search kernel."""

    candidates: list[CandidatePath] = field(default_factory=list)
    expansions: int = 0
    state_evaluations: int = 0
    budget_exhausted: bool = False
    elapsed_ms: float = 0.0
    pruned_count: int = 0
    visited_node_ids: list[str] = field(default_factory=list)
    expanded_states: list[dict] = field(default_factory=list)


def _is_terminal(ctx: SearchContext, node: str, depth: int) -> bool:
    """Terminal condition G(s): exact hop L and node type equals answer_type."""
    return depth == ctx.max_hop and ctx.kg.node_type(node) == ctx.answer_type


def run_bfs(ctx: SearchContext, pool_size: int = 1) -> SearchResult:
    """Breadth-first search over ``(node, mask, depth)`` state space."""
    start_t = time.perf_counter()
    res = SearchResult()
    q: deque[tuple[str, int, int, tuple[str, ...], tuple[str, ...]]] = deque(
        [(ctx.start_id, 0, 0, (ctx.start_id,), ())]
    )
    visited: set[tuple[str, int, int]] = {(ctx.start_id, 0, 0)}

    while q and res.expansions < ctx.max_expansions:
        u, d, mask, path, rels = q.popleft()
        res.expansions += 1
        res.state_evaluations += 1
        res.visited_node_ids.append(u)
        if len(res.expanded_states) < 120:
            res.expanded_states.append({"node": u, "depth": d, "method": "bfs"})

        for rel, v in legal_actions(ctx, u, path):
            new_depth = d + 1
            new_mask = (
                1
                if (ctx.linked_bridge_id is not None and v == ctx.linked_bridge_id)
                else mask
            )
            new_path = path + (v,)
            new_rels = rels + (rel,)
            res.state_evaluations += 1
            if _is_terminal(ctx, v, new_depth):
                res.candidates.append(
                    CandidatePath(new_path, new_rels, 1.0 / new_depth, res.expansions)
                )
                if len(res.candidates) >= pool_size:
                    res.elapsed_ms = (time.perf_counter() - start_t) * 1000.0
                    return res
                continue
            skey = (v, new_mask, new_depth)
            if skey in visited or new_depth >= ctx.max_hop:
                continue
            visited.add(skey)
            q.append((v, new_depth, new_mask, new_path, new_rels))

    res.budget_exhausted = (
        res.expansions >= ctx.max_expansions and len(res.candidates) < pool_size
    )
    res.elapsed_ms = (time.perf_counter() - start_t) * 1000.0
    return res


def run_astar(ctx: SearchContext, pool_size: int = 1) -> SearchResult:
    """Graph-search A* with priority ``f = g + h`` and tie-break ``-h``."""
    start_t = time.perf_counter()
    res = SearchResult()
    heur = HeuristicFunction(
        weights=ctx.heuristic_weights,
        value_predictor=ctx.value_predictor,
        value_blend_weight=ctx.value_blend_weight,
    )

    counter = 0
    heap: list[tuple] = []
    h0 = float(ctx.max_hop) * 0.5
    # Heap item: (f, -depth, -s_last, counter, u, d, mask, path, rels, g_cost, s_sum)
    heapq.heappush(
        heap, (h0, 0, 0.0, counter, ctx.start_id, 0, 0, (ctx.start_id,), (), 0.0, 0.0)
    )
    closed: set[tuple[str, int, int]] = set()

    while heap and res.expansions < ctx.max_expansions:
        f_pop, _, _, _, u, d, mask, path, rels, g_cost, s_sum = heapq.heappop(heap)
        skey = (u, mask, d)
        if skey in closed:
            continue
        closed.add(skey)
        res.expansions += 1
        res.state_evaluations += 1
        res.visited_node_ids.append(u)
        if len(res.expanded_states) < 120:
            res.expanded_states.append(
                {
                    "node": u,
                    "depth": d,
                    "f": round(f_pop, 4),
                    "g": round(g_cost, 4),
                    "method": "astar",
                }
            )

        if _is_terminal(ctx, u, d):
            avg_s = s_sum / max(1, len(path) - 1)
            res.candidates.append(CandidatePath(path, rels, avg_s, res.expansions))
            if len(res.candidates) >= pool_size:
                break
            continue

        if d >= ctx.max_hop:
            continue

        for rel, v in legal_actions(ctx, u, path):
            new_depth = d + 1
            new_mask = (
                1
                if (ctx.linked_bridge_id is not None and v == ctx.linked_bridge_id)
                else mask
            )
            nkey = (v, new_mask, new_depth)
            if nkey in closed:
                res.pruned_count += 1
                continue
            feats_child = build_feature_vector(ctx, u, rel, v, new_depth, new_mask)
            s_child = heur.score_s(ctx, feats_child)
            # Transition cost c = 1 - s in [0,1]; promising semantic steps are cheap,
            # so accumulated path cost g and remaining estimate h both shrink on good
            # paths.
            step_c = 1.0 - s_child
            g_next = g_cost + step_c
            h_use = (
                (ctx.max_hop - new_depth) * step_c if new_depth < ctx.max_hop else 0.0
            )
            f_val = g_next + h_use
            counter += 1
            res.state_evaluations += 1
            heapq.heappush(
                heap,
                (
                    f_val,
                    -new_depth,
                    -s_child,
                    counter,
                    v,
                    new_depth,
                    new_mask,
                    path + (v,),
                    rels + (rel,),
                    g_next,
                    s_sum + s_child,
                ),
            )

    res.budget_exhausted = (
        res.expansions >= ctx.max_expansions and len(res.candidates) < pool_size
    )
    res.elapsed_ms = (time.perf_counter() - start_t) * 1000.0
    return res


@dataclass
class _MCTSNode:
    state_u: str
    d: int
    mask: int
    path: tuple[str, ...]
    rels: tuple[str, ...]
    parent: _MCTSNode | None = None
    action: tuple[str, str] | None = None
    children: list[_MCTSNode] = field(default_factory=list)
    untried: list[tuple[str, str]] = field(default_factory=list)
    visits: int = 0
    value_sum: float = 0.0


def _iter_nodes(root: _MCTSNode):
    stack = [root]
    while stack:
        cur = stack.pop()
        yield cur
        stack.extend(cur.children)


def run_mcts(
    ctx: SearchContext,
    simulations: int = 80,
    c_uct: float = 1.2,
    gamma: float = 0.9,
    pool_size: int = 1,
) -> SearchResult:
    """Monte Carlo Tree Search with UCT selection and heuristic-guided rollouts.

    Reward is +1 when a simulated path terminates at depth L with ``answer_type``.
    Tree node expansions and all rollout state evaluations are both recorded so
    simulation overhead is reported transparently rather than hidden.
    """
    start_t = time.perf_counter()
    res = SearchResult()
    rng = random.Random(ctx.random_seed)
    heur = HeuristicFunction(
        weights=ctx.heuristic_weights,
        value_predictor=None,
        value_blend_weight=0.0,
    )
    terminals_seen: dict[tuple[str, ...], tuple[int, float]] = {}

    root = _MCTSNode(
        state_u=ctx.start_id,
        d=0,
        mask=0,
        path=(ctx.start_id,),
        rels=(),
        untried=legal_actions(ctx, ctx.start_id, (ctx.start_id,)),
    )

    def record_terminal(path: tuple[str, ...]) -> None:
        cnt, ssum = terminals_seen.get(path, (0, 0.0))
        terminals_seen[path] = (cnt + 1, ssum + 1.0)

    def rollout(
        u: str, d: int, mask: int, path: tuple[str, ...], rels: tuple[str, ...]
    ) -> float:
        total = 0.0
        disc = 1.0
        cur_u, cur_d, cur_mask, cur_path = u, d, mask, path
        for _ in range(max(0, ctx.max_hop - d)):
            res.state_evaluations += 1
            actions = legal_actions(ctx, cur_u, cur_path)
            if not actions:
                break
            scored = []
            for rel, v in actions:
                feats = build_feature_vector(ctx, cur_u, rel, v, cur_d + 1, cur_mask)
                scored.append((rel, v, heur.score_s(ctx, feats)))
            top_actions = sorted(scored, key=lambda x: x[2], reverse=True)[:8]
            weights = [math.exp(3.0 * s) for _, _, s in top_actions]
            pick = rng.choices(range(len(top_actions)), weights=weights, k=1)[0]
            _, v, _ = top_actions[pick]
            cur_d += 1
            if ctx.linked_bridge_id is not None and v == ctx.linked_bridge_id:
                cur_mask = 1
            cur_path = cur_path + (v,)
            cur_u = v
            if _is_terminal(ctx, cur_u, cur_d):
                record_terminal(cur_path)
                total += disc
                break
            disc *= gamma
        return total

    for _ in range(simulations):
        node = root
        while not node.untried and node.children:
            log_n = math.log(max(1, node.visits))
            best_c = None
            best_uct = -1e18
            for ch in node.children:
                q_val = ch.value_sum / ch.visits if ch.visits > 0 else 0.0
                uct = q_val + c_uct * math.sqrt(log_n / max(1, ch.visits))
                if uct > best_uct:
                    best_uct = uct
                    best_c = ch
            if best_c is None:
                break
            node = best_c

        if node.untried and node.d < ctx.max_hop:
            idx = rng.randrange(len(node.untried))
            rel, v = node.untried.pop(idx)
            new_d = node.d + 1
            new_mask = (
                1
                if (ctx.linked_bridge_id is not None and v == ctx.linked_bridge_id)
                else node.mask
            )
            child = _MCTSNode(
                state_u=v,
                d=new_d,
                mask=new_mask,
                path=node.path + (v,),
                rels=node.rels + (rel,),
                parent=node,
                action=(rel, v),
                untried=legal_actions(ctx, v, node.path + (v,))
                if new_d < ctx.max_hop
                else [],
            )
            node.children.append(child)
            res.expansions += 1
            res.state_evaluations += 1
            node = child

        val = rollout(node.state_u, node.d, node.mask, node.path, node.rels)
        if _is_terminal(ctx, node.state_u, node.d):
            val += 1.0
            record_terminal(node.path)

        cur: _MCTSNode | None = node
        back_disc = 1.0
        while cur is not None:
            cur.visits += 1
            cur.value_sum += back_disc * val
            cur = cur.parent
            back_disc *= gamma

    terminal_nodes = [n for n in _iter_nodes(root) if _is_terminal(ctx, n.state_u, n.d)]
    if terminal_nodes:
        terminal_nodes.sort(
            key=lambda n: (-(n.value_sum / max(1, n.visits)), -n.visits, n.path)
        )
        for n in terminal_nodes[:pool_size]:
            res.candidates.append(
                CandidatePath(
                    n.path, n.rels, float(n.value_sum / max(1, n.visits)), n.visits
                )
            )
    elif terminals_seen:
        ordered = sorted(
            terminals_seen.items(),
            key=lambda item: (-item[1][1] / max(1, item[1][0]), -item[1][0], item[0]),
        )
        for path, (cnt, _) in ordered[:pool_size]:
            rels = tuple(r for r, _ in _path_rel_pairs(ctx, path))
            res.candidates.append(CandidatePath(path, rels, float(cnt), cnt))

    res.budget_exhausted = not res.candidates
    res.elapsed_ms = (time.perf_counter() - start_t) * 1000.0
    return res


def _path_rel_pairs(ctx: SearchContext, path: tuple[str, ...]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for u, v in zip(path[:-1], path[1:], strict=False):
        rels = sorted(r for r, w in ctx.kg.adj.get(u, []) if w == v)
        pairs.append((rels[0] if rels else "related_to", v))
    return pairs
