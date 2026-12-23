"""Unit tests for LLM guardrails, client caching/retry logic, and offline simulat"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from caco_kg.llm.client import LLMError, OpenAICompatibleClient
from caco_kg.llm.guard import GuardStats, validate_scores_payload
from caco_kg.llm.simulator import GuidanceCandidate, RealLLMGuidance
from caco_kg.rag.offline_generator import (
    OfflineSimulatedLLMClient,
    extract_candidate_spans,
)


def test_guard_stats_and_payload_validation_branches() -> None:
    st = GuardStats()
    assert st.total_violations == 0

    # Non-JSON -> parse failure
    assert validate_scores_payload("not json {", ["c0"], st) is None
    assert st.parse_failures == 1

    # Answer leak inside text
    assert (
        validate_scores_payload('{"scores":{"c0":0.9},"note":"答案是北京"}', ["c0"], st)
        is None
    )
    assert st.answer_leaks == 1
    assert (
        validate_scores_payload(
            '{"scores":{"c0":0.9},"extra":"the answer is Paris"}', ["c0"], st
        )
        is None
    )
    assert st.answer_leaks >= 2

    # Top-level answer / reasoning keys leak
    assert (
        validate_scores_payload('{"answer":"Beijing","scores":{"c0":0.5}}', ["c0"], st)
        is None
    )
    assert (
        validate_scores_payload('{"path":["A","B"],"scores":{"c0":0.5}}', ["c0"], st)
        is None
    )

    # Schema violation: not dict or missing scores object
    assert validate_scores_payload("[0.1, 0.2]", ["c0"], st) is None
    assert validate_scores_payload('{"values":{"c0":0.5}}', ["c0"], st) is None

    # Range clipping for out-of-bounds scores
    ok = validate_scores_payload('{"scores":{"c0":5.0,"c1":-2.0}}', ["c0", "c1"], st)
    assert ok == {"c0": 1.0, "c1": 0.0}
    assert st.range_clipped >= 2

    # Valid clean payload produces zero new violations
    before = st.to_dict()
    clean = validate_scores_payload('{"scores":{"c0":0.3,"c1":0.7}}', ["c0", "c1"], st)
    assert clean == {"c0": 0.3, "c1": 0.7}
    b2 = {k: v for k, v in st.to_dict().items() if k != "requests"}
    b1 = {k: v for k, v in before.items() if k != "requests"}
    assert b2 == b1
    assert isinstance(st.total_violations, int) and st.total_violations > 0
    assert "schema_violations" in st.to_dict()


def _mock_http_response(
    status_code: int = 200, content: str = '{"answer":"Beijing"}'
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    resp.text = content
    if status_code >= 400:
        resp.raise_for_status.side_effect = RuntimeError(f"HTTP {status_code}")
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_openai_compatible_client_cache_and_error_without_network(
    tmp_path: Path,
) -> None:
    cache_file = tmp_path / "llm_cache.json"
    client = OpenAICompatibleClient(
        api_key="offline-test-dummy-key-not-secret",
        base_url="https://api.invalid.local/v1",
        model="test-model",
        cache_path=cache_file,
        max_retries=2,
    )
    post_mock = MagicMock(return_value=_mock_http_response(200, '{"answer":"Beijing"}'))
    client._session.post = post_mock

    raw1, cached1 = client.complete_raw("sys", "user", max_tokens=50)
    assert "Beijing" in raw1 and cached1 is False
    assert post_mock.call_count == 1

    # Second identical call hits disk/memory cache -> no new HTTP post
    raw2, cached2 = client.complete_raw("sys", "user", max_tokens=50)
    assert raw2 == raw1 and cached2 is True
    assert post_mock.call_count == 1
    client._flush_cache()
    assert cache_file.exists()

    post_mock.return_value = _mock_http_response(200, '{"answer":"Paris"}')
    j = client.complete_json("sys", "user_json_unique", max_tokens=50)
    assert j.get("answer") == "Paris"

    capped = OpenAICompatibleClient(
        api_key="k", base_url="https://api.invalid.local/v1", max_calls=0, max_retries=1
    )
    capped._session.post = MagicMock(return_value=_mock_http_response(200))
    with pytest.raises(LLMError):
        capped.complete_raw("s", "u_cap")

    no_key = OpenAICompatibleClient(
        api_key="", base_url="https://api.invalid.local/v1", max_retries=1
    )
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        no_key.complete_raw("s_unique", "u_unique")

    http400 = OpenAICompatibleClient(
        api_key="k",
        base_url="https://api.invalid.local/v1",
        max_retries=2,
        cache_path=tmp_path / "c400.json",
    )
    post400 = MagicMock(return_value=_mock_http_response(400, "bad request"))
    http400._session.post = post400
    with pytest.raises(LLMError):
        http400.complete_raw("s", "u400")
    assert post400.call_count == 1

    # Persistent connection failure triggers retries and raises LLMError
    client2 = OpenAICompatibleClient(
        api_key="offline-test-dummy-key",
        base_url="https://api.invalid.local/v1",
        model="test-model",
        cache_path=tmp_path / "c2.json",
        max_retries=1,
    )
    import requests

    def _raise_conn(*args, **kwargs):
        raise requests.ConnectionError("offline simulated failure")

    client2._session.post = _raise_conn
    with pytest.raises(LLMError):
        client2.complete_raw("sys_unique_retry", "user_unique_retry", max_tokens=10)


def test_real_llm_guidance_uses_guardrails_and_handles_llmerror() -> None:
    cands = [
        GuidanceCandidate("c0", "cites", "P1", "Paper 1", "Paper"),
        GuidanceCandidate("c1", "cites", "P2", "Paper 2", "Paper"),
    ]
    ok_client = MagicMock()
    ok_client.complete_raw.return_value = ('{"scores":{"c0":0.8,"c1":0.2}}', False)
    rg = RealLLMGuidance(ok_client, max_candidates_per_call=5, max_calls_per_query=3)
    scores = rg.score_batch("q1", "test", "Paper", 1, 2, cands)
    assert scores == {"c0": 0.8, "c1": 0.2}

    leak_client = MagicMock()
    leak_client.complete_raw.return_value = (
        '{"answer":"P1","scores":{"c0":0.99}}',
        False,
    )
    rg2 = RealLLMGuidance(leak_client, max_calls_per_query=3)
    assert rg2.score_batch("q2", "test", "Paper", 1, 2, cands) == {"c0": 0.5, "c1": 0.5}
    assert rg2.guard_stats.answer_leaks == 1

    err_client = MagicMock()
    err_client.complete_raw.side_effect = LLMError("http 500")
    rg3 = RealLLMGuidance(err_client, max_calls_per_query=3)
    assert rg3.score_batch("q3", "test", "Paper", 1, 2, cands) == {"c0": 0.5, "c1": 0.5}
    assert rg3.guard_stats.http_failures == 1
    # Empty candidates short-circuit
    assert rg3.score_batch("q4", "test", "Paper", 1, 2, []) == {}


def test_offline_simulated_client_reproducible_and_revision_aware() -> None:
    gen = OfflineSimulatedLLMClient(
        memory_pairs=[
            ("Where is the lab?", "Building 3"),
            ("Who wrote book X?", "Li Ming"),
        ],
        distractor_pool=["Mars Colony", "Unrelated Fact Corp", "42 km"],
        draft_fabrication_prob=1.0,
        closedbook_guess_prob=0.0,
        closedbook_slip_prob=0.0,
        rev_distractor_prob=0.0,
        seed=7,
    )
    sys_rag = "You are a factual question-answering assistant."
    user_rag = (
        "Question: Where is Building 5 located?\n\nEvidence passages:\n"
        "[Passage 1] The laboratory is inside Building 5 on campus.\n"
        "[Passage 2] Building 3 hosts the cafeteria.\n\n"
        'Return JSON {"answer": "..."}'
    )
    r1, _ = gen.complete_raw(sys_rag, user_rag, max_tokens=80)
    r2, _ = gen.complete_raw(sys_rag, user_rag, max_tokens=80)
    assert r1 == r2  # deterministic per question regardless of call sequence
    assert extract_candidate_spans("巴黎是法国的首都，位于塞纳河畔。")

    # Force fabrication then revision with warning prompt mentioning previous draft
    import json as _json

    ans1 = _json.loads(r1).get("answer", "")
    rev_prompt = (
        user_rag
        + f'\n\nHALLUCINATION WARNING: Your previous draft answer "{ans1}" '
        + "failed verification. Use ONLY evidence."
    )
    r3, _ = gen.complete_raw(sys_rag, rev_prompt, max_tokens=80)
    assert isinstance(_json.loads(r3).get("answer"), str)

    native_prompt = "Question: Where is the lab?\nAnswer in JSON"
    rn, _ = gen.complete_raw(
        "You are a factual question-answering assistant. Answer briefly.", native_prompt
    )
    assert "answer" in _json.loads(rn)
