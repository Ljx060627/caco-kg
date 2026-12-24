"""Offline controlled simulator of an LLM text generator for reproducible RAG studies.

This client implements the exact ``complete_raw`` interface of
``OpenAICompatibleClient``
so ``RAGPipeline`` runs its real retrieval, re-ranking, fact-consistency verification,
hallucination-warning revision, and abstention logic without any paid network API.

The simulator models two failure modes documented in classroom Report 5:
1. Parametric-memory intrusion (unfaithful fabrication): the draft mixes in a phrase
   recalled from pretraining-like memory (training split only) that is *absent* from the
   retrieved evidence. A fact-consistency checker can catch this because the phrase is
   unsupported by the evidence.
2. Faithful extraction from wrong or noisy passages: the draft copies a span that *is*
   present in retrieved passages. This is faithful to the evidence (passes lexical
   support checks) yet factually wrong if retrieval surfaced the wrong document; only
   better retrieval/re-ranking (or selective abstention) can reduce this layer.

Candidate span scoring uses local question-content bigram anchors (grammatical function
characters removed), unsupervised character-bigram IDF estimated from *fit* passages
only (never test data), and lightweight multilingual interrogative-type priors. Ties
are broken by mention order rather than Unicode code points. All tunable weights have
explicit defaults and can be calibrated strictly on fit/validation articles.

All random draws are deterministic per ``(seed, question, salt)`` so comparisons across
methods are paired and reproducible.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import unicodedata
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from caco_kg.utils import normalize_text, word_tokens

# Default stopwords/interrogatives excluded from answer-span candidates (not answers).
STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "in",
        "on",
        "at",
        "to",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "by",
        "for",
        "with",
        "as",
        "it",
        "this",
        "that",
        "these",
        "those",
        "he",
        "she",
        "his",
        "her",
        "its",
        "they",
        "their",
        "from",
        "which",
        "who",
        "what",
        "when",
        "where",
        "why",
        "how",
        "there",
        "also",
        "first",
        "one",
    }
)

QUESTION_WORDS: frozenset[str] = frozenset(
    {
        "what",
        "who",
        "where",
        "when",
        "which",
        "why",
        "how",
        "many",
        "much",
        "name",
        "give",
        "list",
        "does",
        "did",
        "do",
        "is",
        "are",
        "was",
        "were",
        "the",
        "of",
        "in",
    }
)

# Closed-class grammatical function characters (particles / interrogatives / copulas)
# excluded when measuring *content* bigram overlap, never removed from answer spans.
CJK_FUNCTION_CHARS: frozenset[str] = frozenset(
    "的了是在于和与为对从到及或都被把让向给比但而并其之什么哪谁怎多少几呢吗吧这那个种些"
)

_CJK_PURE_RUN_RE = re.compile(r"[一-鿿]+")
_CJK_PARTICLE_RE = re.compile(
    r"[的了是在于和与为对从到及或都被把让向给比但而并其之年月日]"
)
_CJK_NAME_RE = re.compile(r"[一-鿿]{1,4}(?:·[一-鿿]{1,4})+")
_LATIN_WORD_RE = re.compile(r"[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9.'’\-]{1,29}")
_LATIN_PHRASE_RE = re.compile(
    r"[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9.'’\-]{1,30}(?:\s+[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9.'’\-]{1,30}){0,4}"
)
_ARABIC_RE = re.compile(r"[؀-ۿ]{2,}(?:\s+[؀-ۿ]{2,}){0,3}")
_THAI_RE = re.compile(r"[฀-๿]{3,20}")
_THAI_PARTICLE_RE = re.compile(r"ที่|และ|ใน|ของ|เป็น|ได้|ไป|มา|กับ|จาก|เพื่อ|โดย|หรือ|แต่|ซึ่ง|อยู่")
_ERA_RE = re.compile(r"\d{1,2}\s*世纪(?:\s*\d{2,3}\s*年代)?|\d{3,4}\s*年代")
_NUM_RE = re.compile(
    r"\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?(?:\s*(?:%|percent|million|billion|亿|万))?"
)
_QUOTED_RE = re.compile(r"《[^》]{1,30}》|“[^”]{1,30}”|\"[^\"]{1,40}\"|«[^»]{1,40}»")
_SENT_SPLIT_RE = re.compile(r"[。！？!?.\n]+")

# General closed-class discourse/temporal prefixes stripped only from candidate spans
# (never from scoring context) so modifiers like 此期间哈德良桥 also expose 哈德良桥.
_STRIP_PREFIXES = (
    "此期间",
    "当时",
    "后来",
    "随后",
    "最初",
    "其中",
    "现在",
    "目前",
    "此外",
    "同时",
    "因此",
    "由于",
    "例如",
    "比如",
    "通过",
    "关于",
    "对于",
    "仍然",
    "已经",
    "这里",
)


def _norm_short(s: str) -> str:
    return normalize_text(s).strip()


@lru_cache(maxsize=50000)
def _norm_short_cached(s: str) -> str:
    return _norm_short(s)


def _compact(s: str) -> str:
    return "".join(
        ch
        for ch in _norm_short_cached(s)
        if unicodedata.category(ch).startswith(("L", "N", "M"))
    )


@lru_cache(maxsize=100000)
def _char_bigrams_of_text(s: str) -> frozenset[str]:
    c = _compact(s)
    if len(c) == 1:
        return frozenset({c})
    return frozenset(c[i : i + 2] for i in range(len(c) - 1))


def compute_corpus_char_idf(texts: Sequence[str]) -> dict[str, float]:
    """Compute character-bigram IDF from *unlabeled fit texts* (never test texts)."""
    n = max(1, len(texts))
    df: dict[str, int] = {}
    for t in texts:
        for bg in _char_bigrams_of_text(t):
            df[bg] = df.get(bg, 0) + 1
    idf = {bg: math.log((n + 1.0) / (cnt + 1.0)) + 1.0 for bg, cnt in df.items()}
    # Smooth unseen bigram default to median-ish IDF
    idf["__default__"] = math.log((n + 1.0) / (max(1.0, n * 0.15) + 1.0)) + 1.0
    return idf


_HEAD_NOUN_LEXICON = (
    "国家",
    "城市",
    "机构",
    "组织",
    "运动",
    "战争",
    "语言",
    "市场",
    "大学",
    "公司",
    "集团",
    "桥梁",
    "河流",
    "山脉",
    "城市",
    "诗人",
    "作家",
    "歌手",
    "演员",
    "皇帝",
    "总统",
    "领袖",
    "疾病",
    "宗教",
    "语言",
    "游戏",
    "电影",
    "书籍",
    "歌曲",
    "政党",
    "王朝",
    "民族",
    "部落",
    "岛屿",
    "河流",
    "海洋",
    "动物",
    "植物",
    "元素",
    "物质",
    "节日",
    "事件",
    "制度",
    "理论",
    "学派",
    "主义",
)


@lru_cache(maxsize=10000)
def _question_head_noun(question: str) -> str | None:
    """Match explicit Chinese question head noun (e.g. 什么河, 哪种运动) if present."""
    q = question.strip()
    m = re.search(r"(?:什么(?!的)|哪种|哪个|哪条|哪类)([一-鿿]{1,3})", q)
    if not m:
        return None
    raw = m.group(1)
    for h in sorted(_HEAD_NOUN_LEXICON, key=len, reverse=True):
        if raw.startswith(h):
            return h
    if raw[0] in ("河", "桥", "山", "海", "湖", "诗", "书", "画", "歌", "岛", "港"):
        return raw[0]
    return None


_NON_ANSWER_PHRASES: tuple[str, ...] = (
    "一个",
    "一种",
    "一些",
    "这个",
    "那个",
    "这些",
    "那些",
    "我们",
    "他们",
    "因为",
    "所以",
    "但是",
    "然而",
    "并且",
    "以及",
    "通过",
    "进行",
    "没有",
    "不是",
    "可以",
    "成为",
    "超过",
    "当时",
    "现在",
    "后来",
    "其中",
    "此外",
    "其他",
    "许多",
    "例如",
    "và",
    "là",
    "cỦa",
    "các",
    "những",
    "được",
    "trong",
    "cho",
    "với",
    "một",
    "có",
    "في",
    "من",
    "على",
    "هذا",
    "هذه",
    "التي",
    "الذي",
)
_NON_ANSWER_NORM = frozenset(
    _norm_short_cached(w).replace(" ", "") for w in _NON_ANSWER_PHRASES
)
_SPAN_BAD_EDGE = frozenset("的了是在于和与为对从到及或都被把让向给比但而并其由")

SPAN_FEATURE_NAMES: tuple[str, ...] = (
    "local_bg_cov",
    "pre10_bg_cov",
    "sent_bg_cov",
    "q_sub_char_frac",
    "echo_in_q",
    "word_echo_frac",
    "len_1",
    "len_2",
    "len_3_4",
    "len_5_8",
    "len_gt8",
    "has_digit",
    "num_q_num_span",
    "digit_on_nonnum_q",
    "person_shape",
    "clean_edges",
    "inv_sent_len_50",
    "inv_p_rank",
    "repeated_in_sent",
    "bias",
)


def extract_span_features(
    question: str,
    snorm: str,
    span: str,
    stext: str,
    passage: str,
    p_idx: int,
    corpus_idf: dict[str, float] | None = None,
    idf_default: float = 4.0,
) -> np.ndarray:
    """Compute 20 general lexical/structural span features (never uses gold labels).

    ``corpus_idf`` and ``idf_default`` remain in the signature for backward
    compatibility; features are local and stateless so training and inference match.
    """
    del corpus_idf, idf_default  # interface compatibility only
    q_bg = _question_content_bigrams(question)
    q_chars = {
        ch
        for ch in _norm_short_cached(question).replace(" ", "")
        if ch not in CJK_FUNCTION_CHARS
    }
    q_words = {
        w.lower()
        for w in word_tokens(question)
        if len(w) >= 2 and w.lower() not in STOPWORDS
    }
    pos = max(0, stext.find(span))
    win_c = _compact(stext[max(0, pos - 22) : pos + len(span) + 22])
    pre_c = _compact(stext[max(0, pos - 10) : pos])
    st_c = _compact(stext)
    q_norm_c = _norm_short_cached(question).replace(" ", "")

    local_b = sum(1 for bg in q_bg if bg in win_c) / len(q_bg) if q_bg else 0.0
    pre_b = sum(1 for bg in q_bg if bg in pre_c) / len(q_bg) if q_bg else 0.0
    sent_b = sum(1 for bg in q_bg if bg in st_c) / len(q_bg) if q_bg else 0.0
    alnum_s = [
        ch for ch in snorm if unicodedata.category(ch).startswith(("L", "N", "M"))
    ]
    q_sub = sum(1 for ch in alnum_s if ch in q_chars) / max(1, len(alnum_s))
    echo = 1.0 if (snorm in q_norm_c and len(snorm) >= 2) else 0.0
    s_words = {w.lower() for w in word_tokens(span) if len(w) >= 2}
    w_echo = len(s_words & q_words) / len(s_words) if s_words else 0.0

    L = len(snorm)
    has_digit = any(ch.isdigit() for ch in span)
    has_cjk = any("\u4e00" <= c <= "\u9fff" for c in span)
    cap_lat = bool(span) and span[0].isalpha() and span[0].isupper() and not has_cjk
    qtype = _interrogative_type(question)
    p_sh = 1.0 if (qtype == "person" and ("·" in span or cap_lat)) else 0.0
    bad_cnt = int(snorm[0] in _SPAN_BAD_EDGE) + (
        int(snorm[-1] in _SPAN_BAD_EDGE) if L >= 2 and snorm else 0
    )
    ce = 1.0 - 0.5 * bad_cnt
    rep_sent = 1.0 if (snorm and st_c.count(snorm) >= 2) else 0.0

    return np.array(
        [
            local_b,
            pre_b,
            sent_b,
            q_sub,
            echo,
            w_echo,
            1.0 if L == 1 else 0.0,
            1.0 if L == 2 else 0.0,
            1.0 if 3 <= L <= 4 else 0.0,
            1.0 if 5 <= L <= 8 else 0.0,
            1.0 if L > 8 else 0.0,
            1.0 if has_digit else 0.0,
            1.0 if (has_digit and qtype == "num") else 0.0,
            1.0 if (has_digit and qtype != "num") else 0.0,
            p_sh,
            ce,
            1.0 / (1.0 + len(st_c) / 50.0),
            1.0 / (1.0 + p_idx),
            rep_sent,
            1.0,
        ],
        dtype=np.float64,
    )


def fit_span_ranker(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 0.01,
    epochs: int = 400,
    lr: float = 0.04,
    groups: Sequence[int] | np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized linear span scorer with Adam on fit-train data only.

    When ``groups`` is given (group id per row), optimizes listwise softmax
    cross-entropy with binary relevance labels ``y`` within each group (groups with
    zero positives are skipped); otherwise falls back to class-balanced pointwise
    logistic regression. Standardization is folded back into returned raw weights.
    """
    x = np.asarray(X, dtype=np.float64)
    target = np.asarray(y, dtype=np.float64)
    n_feat = x.shape[1]
    mu = x.mean(axis=0)
    sd = x.std(axis=0) + 1e-6
    has_bias = bool(n_feat > 0 and np.all(np.abs(x[:, -1] - 1.0) < 1e-9))
    b_idx = n_feat - 1 if has_bias else -1
    if b_idx >= 0:
        mu[b_idx] = 0.0
        sd[b_idx] = 1.0
    xs = (x - mu) / sd
    if b_idx >= 0:
        xs[:, b_idx] = 1.0

    reg_mask = np.ones(n_feat, dtype=np.float64)
    if b_idx >= 0:
        reg_mask[b_idx] = 0.0
    w = np.zeros(n_feat, dtype=np.float64)
    mw = np.zeros_like(w)
    vw = np.zeros_like(w)
    b1, b2, eps = 0.9, 0.999, 1e-8

    if groups is not None:
        g_arr = np.asarray(groups, dtype=np.int64)
        order = np.argsort(g_arr, kind="stable")
        g_sorted = g_arr[order]
        y_sorted = target[order]
        xs_sorted = xs[order]
        starts = np.flatnonzero(np.r_[True, g_sorted[1:] != g_sorted[:-1]])
        gsum_y = np.add.reduceat(y_sorted, starts)
        row_keep = (gsum_y > 0)[
            np.searchsorted(starts, np.arange(len(g_sorted)), side="right") - 1
        ]
        gk0 = g_sorted[row_keep]
        _, gk = np.unique(gk0, return_inverse=True)
        Xk = xs_sorted[row_keep]
        yk = y_sorted[row_keep]
        st = np.flatnonzero(np.r_[True, gk[1:] != gk[:-1]])
        ng = max(1, len(st))
        ysum = np.maximum(1.0, np.add.reduceat(yk, st))
        pt = yk / ysum[gk]
        loss = 0.0
        for step in range(1, epochs + 1):
            z = np.clip(Xk @ w, -40.0, 40.0)
            zmax = np.maximum.reduceat(z, st)
            ex = np.exp(z - zmax[gk])
            zsum = np.add.reduceat(ex, st)
            p = ex / zsum[gk]
            grad = (Xk.T @ (p - pt)) / ng + l2 * reg_mask * w
            mw[:] = b1 * mw + (1.0 - b1) * grad
            vw[:] = b2 * vw + (1.0 - b2) * (grad * grad)
            w -= lr * (mw / (1.0 - b1**step)) / (np.sqrt(vw / (1.0 - b2**step)) + eps)
        loss = float(
            -np.sum(pt * np.log(np.maximum(p, 1e-12))) / ng
            + 0.5 * l2 * float(np.sum((reg_mask * w) ** 2))
        )
    else:
        n_pos = max(1.0, float(target.sum()))
        w_pos = max(1.0, (len(target) - float(target.sum())) / n_pos)
        cw = np.where(target > 0.5, w_pos, 1.0)
        cw /= cw.sum()
        loss = 0.0
        for step in range(1, epochs + 1):
            z = np.clip(xs @ w, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            loss = -float(
                np.sum(
                    cw
                    * (
                        target * np.log(p + 1e-12)
                        + (1.0 - target) * np.log(1.0 - p + 1e-12)
                    )
                )
            )
            loss += 0.5 * l2 * float(np.sum((reg_mask * w) ** 2))
            grad = xs.T @ (cw * (p - target)) + l2 * reg_mask * w
            mw[:] = b1 * mw + (1.0 - b1) * grad
            vw[:] = b2 * vw + (1.0 - b2) * (grad * grad)
            w -= lr * (mw / (1.0 - b1**step)) / (np.sqrt(vw / (1.0 - b2**step)) + eps)

    w_raw = w / sd
    if b_idx >= 0:
        non_b = np.ones(n_feat, dtype=bool)
        non_b[b_idx] = False
        off = float(np.sum((mu[non_b] / sd[non_b]) * w[non_b]))
        w_raw[b_idx] -= off
    return w_raw, round(loss, 6)


def _interrogative_type(question: str) -> str:
    q = question.lower()
    num_pat = (
        r"多少|几[个年天次人岁]|何时|哪年|哪月|什么时候|what year"
        r"|when|how many|how much|bao nhiêu|khi nào|كم|متى"
    )
    if re.search(num_pat, q):
        return "num"
    if re.search(
        r"哪里|哪儿|何地|哪个国家|哪座城市|哪个地区|where|ที่ไหน|đâu|ở đâu|أين", q
    ):
        return "place"
    if re.search(r"谁|哪位|哪个人|哪个人物|who|ใคร|\bai\b|\bمن\b", q):
        return "person"
    return "other"


def _question_content_bigrams(question: str) -> frozenset[str]:
    qn = _norm_short_cached(question)
    bigrams: set[str] = set()
    # Latin/accented word tokens carry semantic stems via internal char bigrams too;
    # split on CJK function morphemes and non-alphanumerics to isolate content runs.
    runs: list[str] = []
    buf: list[str] = []
    for ch in qn:
        if ch.isalnum() and ch not in CJK_FUNCTION_CHARS:
            buf.append(ch)
        else:
            if buf:
                runs.append("".join(buf))
                buf = []
    if buf:
        runs.append("".join(buf))
    for r in runs:
        if len(r) == 1:
            # Keep single content characters for CJK predicates like 写/画/叫
            if ord(r) > 127:
                bigrams.add(r)
        else:
            for i in range(len(r) - 1):
                bigrams.add(r[i : i + 2])
    return frozenset(bigrams)


def _extract_candidate_spans_cached(passage: str) -> tuple[str, ...]:
    cands: list[str] = []
    # 1. Full transliterated person names with middle dots (verbatim substrings)
    for m in _CJK_NAME_RE.finditer(passage):
        cands.append(m.group(0))
    # 2. Quoted titles, numbers, Latin/Vietnamese phrases, Arabic and Thai phrases
    for m in _QUOTED_RE.finditer(passage):
        raw = m.group(0).strip('《》“”"«» ')
        if raw:
            cands.append(raw)
    for m in _ERA_RE.finditer(passage):
        cands.append(m.group(0).strip())
    for pat in (_NUM_RE, _ARABIC_RE, _THAI_RE, _LATIN_PHRASE_RE):
        for m in pat.finditer(passage):
            s = m.group(0).strip(" ,.;:()[]")
            if s and s.lower() not in STOPWORDS:
                cands.append(s)
    # Emit individual Latin/space-delimited words separately too, because greedy
    # multi-word phrases otherwise swallow a capitalized entity like Harrods.
    for m in _LATIN_WORD_RE.finditer(passage):
        tok = m.group(0).strip(" ,.;:()[]")
        if len(tok) >= 2 and tok.lower() not in STOPWORDS:
            cands.append(tok)
    # 3. Thai natural segments split on spaces and function particles (avoids the
    #    noisy subword-fragment explosion from dense overlapping windows).
    for tok in re.findall(r"[฀-๿]+", passage)[:80]:
        for part in _THAI_PARTICLE_RE.split(tok):
            if 2 <= len(part) <= 24:
                cands.append(part)
    # 4. Pure contiguous CJK runs only — NEVER splice CJK across digits or Latin
    #    letters (which previously fabricated phantom words like 年名, 级就).
    for sent in _SENT_SPLIT_RE.split(passage):
        for run in _CJK_PURE_RUN_RE.findall(sent):
            extra: list[str] = []
            for part in _CJK_PARTICLE_RE.split(run):
                p = part.strip()
                if not p:
                    continue
                cleaned = p
                for pref in _STRIP_PREFIXES:
                    if cleaned.startswith(pref) and len(cleaned) > len(pref) + 1:
                        cleaned = cleaned[len(pref) :]
                        break
                for cand_ch in (p, cleaned):
                    if cand_ch and 2 <= len(cand_ch) <= 8:
                        extra.append(cand_ch)
                    elif cand_ch and len(cand_ch) > 8:
                        extra.append(cand_ch[:6])
                        extra.append(cand_ch[-6:])
                        for k in range(0, min(len(cand_ch) - 2, 24), 3):
                            extra.append(cand_ch[k : k + 4])
            cands.extend(extra[:90])
    seen: set[str] = set()
    out: list[str] = []
    for c in cands:
        key = _norm_short_cached(c)
        if not key or key in seen:
            continue
        if key.lower() in STOPWORDS:
            continue
        if len(key) > 40:
            continue
        # Guarantee every candidate is a verbatim substring of the source passage
        if c.strip() not in passage:
            continue
        seen.add(key)
        out.append(c.strip())
    return tuple(out)


def extract_candidate_spans(passage: str) -> list[str]:
    """Extract plausible short answer phrase candidates from a reference passage.

    Every returned candidate is guaranteed to appear verbatim in ``passage``.
    """
    return list(_extract_candidate_spans_cached(passage))


@lru_cache(maxsize=20000)
def _spans_in_sentence_cached(stext: str) -> tuple[tuple[str, str], ...]:
    return tuple((_norm_short_cached(sp), sp) for sp in extract_candidate_spans(stext))


def candidate_feature_rows(
    question: str,
    passages: Sequence[str],
    corpus_idf: dict[str, float] | None = None,
    idf_default: float = 4.0,
) -> list[tuple[str, str, np.ndarray]]:
    """Shared candidate generation + feature extraction for training and inference.

    For each passage, selects the top 3 context-relevant sentences (same lexical
    context-coverage rule as heuristic mode) and returns ``(compact_norm, span, fv)``
    triples using only question, passage text and structural span features.
    """
    q_bg = _question_content_bigrams(question)
    q_words = {
        w.lower()
        for w in word_tokens(question)
        if len(w) >= 2 and w.lower() not in STOPWORDS
    }
    out: list[tuple[str, str, np.ndarray]] = []
    for p_idx, ptext in enumerate(passages):
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(ptext) if s.strip()] or [ptext]
        sinfo: list[tuple[int, float]] = []
        for si, s in enumerate(sents):
            s_norm = _norm_short_cached(s)
            anchor = sum(1 for bg in q_bg if bg in s_norm) / len(q_bg) if q_bg else 0.0
            s_low = s.lower()
            w_frac = (
                sum(1 for w in q_words if w in s_low) / len(q_words) if q_words else 0.0
            )
            sinfo.append((si, min(1.0, 0.8 * anchor + 0.2 * w_frac)))
        sinfo.sort(key=lambda t: (-t[1], t[0]))
        pos_s = [t for t in sinfo if t[1] >= 0.04]
        chosen = pos_s[:3] if pos_s else sinfo[:1]
        for si, _ in sorted(chosen, key=lambda t: t[0]):
            stext = sents[si]
            seen_s: set[str] = set()
            for _wsnorm, span in _spans_in_sentence_cached(stext):
                snorm = _compact(span)
                if not snorm or snorm in seen_s or snorm in _NON_ANSWER_NORM:
                    continue
                seen_s.add(snorm)
                fv = extract_span_features(
                    question, snorm, span, stext, ptext, p_idx, corpus_idf, idf_default
                )
                out.append((snorm, span, fv))
    return out


class OfflineSimulatedLLMClient:
    """Deterministic offline stand-in for an LLM chat-completions client.

    Args:
        memory_pairs: ``(question, answer)`` pairs from the *training* split used to
            simulate parametric memory. Never pass test answers here.
        distractor_pool: Candidate strings from *training* passages used to simulate
            parametric hallucinations. Never pass test gold answers here.
        draft_fabrication_prob: Probability that an evidence-grounded draft injects an
            unfaithful parametric-memory phrase absent from the evidence (default 0.32).
        closedbook_guess_prob: Probability that closed-book mode guesses from memory or
            distractors instead of abstaining when memory similarity is low (default
            0.65).
        closedbook_slip_prob: Probability that a confident-looking memory match is
            mis-associated (returns a competing memory entry instead, default 0.35).
        rev_distractor_prob: Residual probability during strict revision that the second
            candidate span is chosen instead of the best grounded span (default 0.10).
        rev_min_score: Minimum grounded-candidate relevance score below which revision
            abstains with UNKNOWN (calibrated on fit validation split only).
        corpus_idf: Character-bigram IDF dict from *fit* passages for span specificity
            scoring (optional; neutral score used if omitted).
        anchor_weight: Weight on local sentence-to-question content bigram overlap.
        spec_weight: Weight on candidate character-bigram IDF specificity.
        type_weight: Weight on interrogative-type match prior.
        seed: Base random seed; per-query RNG is derived via SHA-256 of
            ``(seed, salt, question)``.
    """

    def __init__(
        self,
        memory_pairs: Sequence[tuple[str, str]] = (),
        distractor_pool: Sequence[str] = (),
        draft_fabrication_prob: float = 0.32,
        closedbook_guess_prob: float = 0.65,
        closedbook_slip_prob: float = 0.35,
        rev_distractor_prob: float = 0.10,
        rev_min_score: float = 1.2,
        corpus_idf: dict[str, float] | None = None,
        anchor_weight: float = 3.5,
        spec_weight: float = 0.5,
        type_weight: float = 0.7,
        span_ranker_weights: Sequence[float] | None = None,
        seed: int = 2026,
    ) -> None:
        for name, val in (
            ("draft_fabrication_prob", draft_fabrication_prob),
            ("closedbook_guess_prob", closedbook_guess_prob),
            ("closedbook_slip_prob", closedbook_slip_prob),
            ("rev_distractor_prob", rev_distractor_prob),
        ):
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {val}")
        self.memory_pairs = list(memory_pairs)
        # Precompute normalized memory strings and bigram sets once (exact Dice math)
        self._mem_compact: list[tuple[str, frozenset[str], str]] = []
        for mq, ma in self.memory_pairs:
            sa = _compact(mq)
            bb = frozenset(sa[i : i + 2] for i in range(max(1, len(sa) - 1)))
            if len(sa) == 1:
                bb = frozenset({sa})
            self._mem_compact.append((sa, bb, ma))
        self.distractor_pool = [d for d in distractor_pool if d.strip()]
        self.draft_fabrication_prob = float(draft_fabrication_prob)
        self.closedbook_guess_prob = float(closedbook_guess_prob)
        self.closedbook_slip_prob = float(closedbook_slip_prob)
        self.rev_distractor_prob = float(rev_distractor_prob)
        self.rev_min_score = float(rev_min_score)
        self.last_top_span_score = 0.0
        self.corpus_idf = corpus_idf
        self.idf_default = (
            float(corpus_idf.get("__default__", 4.0)) if corpus_idf else 4.0
        )
        self.anchor_weight = float(anchor_weight)
        self.spec_weight = float(spec_weight)
        self.type_weight = float(type_weight)
        if span_ranker_weights is not None:
            w_arr = np.asarray(span_ranker_weights, dtype=np.float64)
            if w_arr.shape != (len(SPAN_FEATURE_NAMES),):
                raise ValueError(
                    f"span_ranker_weights must have length {len(SPAN_FEATURE_NAMES)}"
                )
            self.span_ranker_weights: np.ndarray | None = w_arr
        else:
            self.span_ranker_weights = None
        self.seed = int(seed)

    def _rng_for(self, question: str, salt: str) -> random.Random:
        digest = hashlib.sha256(f"{self.seed}|{salt}|{question}".encode()).digest()
        return random.Random(int.from_bytes(digest[:8], "big"))

    def config_dict(self) -> dict[str, Any]:
        """Return public parameters for experiment metadata and reproducibility."""
        return {
            "backend": "OfflineSimulatedLLMClient (no network API calls)",
            "n_memory_pairs": len(self.memory_pairs),
            "n_distractor_pool": len(self.distractor_pool),
            "draft_fabrication_prob": self.draft_fabrication_prob,
            "closedbook_guess_prob": self.closedbook_guess_prob,
            "closedbook_slip_prob": self.closedbook_slip_prob,
            "rev_distractor_prob": self.rev_distractor_prob,
            "rev_min_score": self.rev_min_score,
            "anchor_weight": self.anchor_weight,
            "spec_weight": self.spec_weight,
            "type_weight": self.type_weight,
            "uses_span_ranker_weights": self.span_ranker_weights is not None,
            "uses_fit_corpus_idf": self.corpus_idf is not None,
            "seed": self.seed,
        }

    @staticmethod
    def _dice_exact(qc: str, qb: frozenset[str], sc: str, sb: frozenset[str]) -> float:
        if not qc or not sc:
            return 0.0
        if qc == sc or (len(qc) >= 3 and qc in sc) or (len(sc) >= 3 and sc in qc):
            return 1.0
        inter = len(qb & sb)
        return 2.0 * inter / (len(qb) + len(sb))

    def _closed_book_answer(self, question: str) -> str:
        rng = self._rng_for(question, "closed_book")
        qc = _compact(question)
        qb = frozenset(qc[i : i + 2] for i in range(max(1, len(qc) - 1)))
        if len(qc) == 1:
            qb = frozenset({qc})
        scored: list[tuple[float, str]] = []
        for sa, sb, ma in self._mem_compact:
            sim = self._dice_exact(qc, qb, sa, sb)
            if sim > 0.1:
                scored.append((sim, ma))
        scored.sort(key=lambda x: -x[0])
        if scored and scored[0][0] >= 0.45:
            if rng.random() < self.closedbook_slip_prob and len(scored) >= 2:
                alt = scored[rng.randint(1, min(len(scored) - 1, 5))][1]
                return alt
            return scored[0][1]
        if rng.random() < self.closedbook_guess_prob and self.distractor_pool:
            return rng.choice(self.distractor_pool)
        return "UNKNOWN"

    def _span_type_bonus(self, span: str, qtype: str) -> float:
        if qtype == "num":
            return 1.0 if any(ch.isdigit() for ch in span) else 0.0
        has_cjk = any("\u4e00" <= c <= "\u9fff" for c in span)
        if qtype == "person":
            if "·" in span:
                return 1.4
            if span[0].isupper() and span[0].isalpha() and not has_cjk:
                return 1.0
            if has_cjk and 2 <= len(span) <= 4:
                return 0.5
        elif qtype == "place":
            if span[0].isupper() and not has_cjk:
                return 0.8
            if has_cjk and 2 <= len(span) <= 6:
                return 0.3
        else:
            if "·" in span or (span[0].isupper() and span[0].isalpha()):
                return 0.35
            if any(ch.isdigit() for ch in span):
                return 0.3
        return 0.0

    def _score_spans_in_passages(
        self,
        question: str,
        passages: Sequence[str],
        exclude_norm: set[str] | None = None,
    ) -> list[tuple[float, str]]:
        q_norm = _norm_short_cached(question)
        q_bg = _question_content_bigrams(question)
        q_words = {
            w
            for w in word_tokens(question)
            if len(w) >= 3 and w not in QUESTION_WORDS and w not in STOPWORDS
        }
        qtype = _interrogative_type(question)
        q_head = _question_head_noun(question)
        q_has_copula_q = bool(re.search(r"是什么|是谁|叫什么|称为", question))
        exclude_norm = exclude_norm or set()
        best_for_span: dict[str, tuple[float, str]] = {}
        idf = self.corpus_idf
        idf_def = self.idf_default

        if self.span_ranker_weights is not None:
            # Learned extractive-reader scoring on top context sentences (no gold).
            rows = candidate_feature_rows(question, passages, idf, idf_def)
            w_vec = self.span_ranker_weights
            for snorm, span, fv in rows:
                sc = float(fv @ w_vec) - (10.0 if snorm in exclude_norm else 0.0)
                prev = best_for_span.get(snorm)
                if prev is None or sc > prev[0] + 1e-9:
                    best_for_span[snorm] = (sc, span)
            return sorted(best_for_span.values(), key=lambda x: -x[0])

        for p_idx, ptext in enumerate(passages):
            sents = [s.strip() for s in _SENT_SPLIT_RE.split(ptext) if s.strip()] or [
                ptext
            ]
            sent_info: list[tuple[int, float]] = []
            for si, s in enumerate(sents):
                s_norm = _norm_short_cached(s)
                if len(q_bg) > 0:
                    hit = sum(1 for bg in q_bg if bg in s_norm)
                    anchor = hit / len(q_bg)
                else:
                    anchor = 0.0
                if q_words:
                    s_low = s.lower()
                    w_frac = sum(1 for w in q_words if w in s_low) / len(q_words)
                else:
                    w_frac = 0.0
                # Combined content-context coverage in [0, 1]
                ctx_cov = min(1.0, 0.8 * anchor + 0.2 * w_frac)
                sent_info.append((si, ctx_cov))

            sent_info.sort(key=lambda x: (-x[1], x[0]))
            positive = [t for t in sent_info if t[1] >= 0.04]
            top_sent_ids = positive[:3] if positive else sent_info[:1]

            for sent_id, ctx_cov in top_sent_ids:
                stext = sents[sent_id]
                for snorm, span in _spans_in_sentence_cached(stext):
                    if not snorm or len(snorm) < 1:
                        continue
                    score = self.anchor_weight * ctx_cov
                    if snorm in q_norm and len(snorm) >= 2:
                        # Penalize echoing question noun phrases verbatim
                        score -= 3.5
                    else:
                        score += 0.6
                    if idf is not None and len(snorm) >= 2:
                        bgs = [snorm[i : i + 2] for i in range(len(snorm) - 1)]
                        if bgs:
                            idf_mean = sum(idf.get(b, idf_def) for b in bgs) / len(bgs)
                            score += self.spec_weight * idf_mean
                    score += self.type_weight * self._span_type_bonus(span, qtype)
                    # Head-noun category match (e.g. asks 什么河 -> favors 泰恩河)
                    if q_head and len(snorm) > len(q_head) and q_head in snorm:
                        score += 2.4
                    # Copula-locality prior: span immediately follows 是/为/叫/指
                    pos = stext.find(span)
                    if pos > 0:
                        before = stext[max(0, pos - 6) : pos]
                        if re.search(r"[是为叫指]\s*$", before):
                            score += 2.2 if q_has_copula_q else 1.4
                    # Only penalize overlong clauses (>6 chars), not 2-6 char entities
                    score -= 0.06 * max(0, len(span) - 6)
                    # Mild prior for earlier passages (ranked higher by retriever)
                    score /= 1.0 + 0.08 * p_idx
                    if snorm in exclude_norm:
                        score *= 0.05
                    prev = best_for_span.get(snorm)
                    if prev is None or score > prev[0] + 1e-9:
                        best_for_span[snorm] = (score, span)

        # Stable sort on score only: ties keep first-mentioned order (position prior),
        # never Unicode code-point alphabetical artifacts.
        ranked = sorted(best_for_span.values(), key=lambda x: -x[0])
        return ranked

    def _evidence_answer(self, question: str, user_prompt: str) -> str:
        passages = re.findall(
            r"\[Passage \d+\]\n(.*?)(?=\n\n\[Passage|\Z)", user_prompt, flags=re.S
        )
        if not passages:
            return "UNKNOWN"
        is_rev = "HALLUCINATION WARNING" in user_prompt
        prev_draft = ""
        if is_rev:
            m = re.search(r'previous draft answer "([^"]*)"', user_prompt)
            if m:
                prev_draft = m.group(1)

        exclude = {_compact(prev_draft)} if prev_draft else set()
        cands = self._score_spans_in_passages(question, passages, exclude)
        if not cands:
            self.last_top_span_score = 0.0
            return "UNKNOWN"

        if is_rev:
            rng = self._rng_for(question, "rev")
            self.last_top_span_score = float(cands[0][0])
            if cands[0][0] < self.rev_min_score:
                return "UNKNOWN"
            if len(cands) >= 2 and rng.random() < self.rev_distractor_prob:
                return cands[1][1]
            return cands[0][1]

        # Initial draft: mix of evidence-grounded span and parametric fabrication slip
        rng = self._rng_for(question, "draft")
        if rng.random() < self.draft_fabrication_prob and self.distractor_pool:
            ref_norm = _norm_short(" ".join(passages))
            for _ in range(12):
                fab = rng.choice(self.distractor_pool)
                if _norm_short(fab) not in ref_norm:
                    return fab
        return cands[0][1]

    def complete_raw(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        force_no_cache: bool = False,
    ) -> tuple[str, bool]:
        """Return ``(json_answer_string, from_cache_flag)`` like the HTTP client."""
        _ = (max_tokens, force_no_cache)
        m = re.search(r"Question:\s*(.+)", user_prompt)
        question = m.group(1).strip() if m else user_prompt.strip()
        if "Evidence passages:" not in user_prompt:
            ans = self._closed_book_answer(question)
        else:
            ans = self._evidence_answer(question, user_prompt)
        return json.dumps({"answer": ans}, ensure_ascii=False), False

    def stats(self) -> dict[str, Any]:
        """Match stats() shape expected by callers inspecting LLM usage."""
        return {"backend": "offline_simulated", "network_calls": 0}
